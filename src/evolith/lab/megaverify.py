"""Compositional task-decomposition verifier for persistent GPU megakernels.

Inspired by MLC MegaVerify ("Automated Checking of GPU Megakernels with Task
Decomposition"): an untrusted proposer decomposes a megakernel into discrete
tasks and explicit `give` / `take` permission links backed by reusable link
contracts. This trusted checker executes each task instruction-by-instruction
on CPU over traced buffers and verifies:

1. Intra-task memory safety & temporal boundaries:
   - Immutable inputs are never written or atomically mutated.
   - Every read, write, or commutative `atomic_add` occurs strictly while the
     task holds a valid permission share (`> 0` for reads, full `1` in
     `EXCLUSIVE` mode for writes, `> 0` in `ATOMIC_ADD` mode for `atomic_add`),
     strictly after the granting `take` and strictly before the releasing `give`.
2. Inter-task permission conservation & exclusivity:
   - Permissions are never created out of thin air (`sum(out) <= sum(in)`).
   - Exclusive write (`1`), shared read (`sum <= 1`), and commutative
     `atomic_add` (`sum <= 1`) modes never overlap illegally on the same element.
3. Deadlock freedom:
   - Wait-for dependencies across task segments and links form a DAG, and every
     link contract receives its required signal quorum (e.g. all `num_ctas`
     participants in a persistent grid barrier).
4. Numerical equivalence:
   - Task and whole-kernel outputs are finite, preserve immutable inputs
     bytewise, and match an independent FP64 reference within tolerance.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
import math
from typing import Callable

import numpy as np

from evolith.lab.contracts import StrictModel


class PermMode(str, Enum):
    READ = "read"
    WRITE = "write"
    ATOMIC_ADD = "atomic_add"


@dataclass(frozen=True)
class PermGrant:
    """Permission grant over `buffer[start:end]` with rational share in `(0, 1]`."""

    buffer: str
    start: int
    end: int
    share: Fraction = Fraction(1, 1)
    mode: PermMode = PermMode.WRITE

    def __post_init__(self) -> None:
        if self.end < self.start or self.start < 0:
            raise ValueError(f"Invalid slice [{self.start}:{self.end}) on {self.buffer!r}.")
        if not (Fraction(0, 1) < self.share <= Fraction(1, 1)):
            raise ValueError(f"Permission share must be in (0, 1], got {self.share}.")
        if self.mode == PermMode.WRITE and self.share != Fraction(1, 1):
            raise ValueError(
                f"Exclusive WRITE on {self.buffer}[{self.start}:{self.end}) requires full share 1, got {self.share}."
            )


class LinkContractKind(str, Enum):
    POINT_TO_POINT = "point_to_point"
    GRID_BARRIER = "grid_barrier"
    SPLIT_JOIN = "split_join"


@dataclass(frozen=True)
class LinkSpec:
    """Synchronization & permission-transfer contract between producer and consumer tasks."""

    name: str
    kind: LinkContractKind
    expected_givers: int
    expected_takers: int
    epoch_monotonic: bool = True

    def __post_init__(self) -> None:
        if self.expected_givers <= 0 or self.expected_takers <= 0:
            raise ValueError(f"Link {self.name!r} requires positive giver/taker counts.")
        if self.kind == LinkContractKind.POINT_TO_POINT and (
            self.expected_givers != 1 or self.expected_takers != 1
        ):
            raise ValueError(f"POINT_TO_POINT link {self.name!r} must be 1-to-1.")
        if self.kind == LinkContractKind.GRID_BARRIER and (
            self.expected_givers != self.expected_takers or not self.epoch_monotonic
        ):
            raise ValueError(
                f"GRID_BARRIER link {self.name!r} requires equal givers/takers and monotonic/safe epoch reset."
            )
        if self.kind == LinkContractKind.SPLIT_JOIN and not self.epoch_monotonic:
            raise ValueError(
                f"SPLIT_JOIN link {self.name!r} requires monotonic/safe epoch reset under CUDA Graph replay."
            )


@dataclass(frozen=True)
class BufferSpec:
    name: str
    size: int
    immutable: bool = False
    dtype: str = "float64"

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError(f"Buffer {self.name!r} size must be positive.")


@dataclass
class _ElemPermState:
    share: Fraction = Fraction(0, 1)
    mode: PermMode | None = None

    def add(self, share: Fraction, mode: PermMode, where: str) -> None:
        if self.share == 0:
            self.share = share
            self.mode = mode
        else:
            if self.mode != mode:
                raise PermissionError(
                    f"{where}: conflicting modes {self.mode} vs {mode} held simultaneously."
                )
            if mode == PermMode.WRITE:
                raise PermissionError(f"{where}: duplicate WRITE permission.")
            if self.share + share > Fraction(1, 1):
                raise PermissionError(
                    f"{where}: permission share overflow ({self.share} + {share} > 1)."
                )
            self.share += share

    def remove(self, share: Fraction, mode: PermMode, where: str) -> None:
        if self.share < share or self.mode != mode:
            raise PermissionError(
                f"{where}: cannot release ({share}, {mode}); currently holding ({self.share}, {self.mode})."
            )
        self.share -= share
        if self.share == 0:
            self.mode = None


class TaskExecutionContext:
    """CPU instruction-level traced execution context for a single megakernel task."""

    def __init__(
        self,
        task_id: str,
        buffers: dict[str, np.ndarray],
        specs: dict[str, BufferSpec],
        initial_grants: list[PermGrant],
        allowed_takes: dict[str, list[PermGrant]],
        allowed_gives: dict[str, list[PermGrant]],
    ) -> None:
        self.task_id = task_id
        self._buffers = buffers
        self._specs = specs
        self._allowed_takes = allowed_takes
        self._allowed_gives = allowed_gives
        self.taken_links: list[str] = []
        self.given_links: list[str] = []
        self.phase_edges: list[tuple[str, str]] = []
        self._last_sync_node = f"task_start:{task_id}"
        self.access_count = 0

        self._held: dict[str, list[_ElemPermState]] = {
            name: [_ElemPermState() for _ in range(spec.size)]
            for name, spec in specs.items()
        }
        for name, spec in specs.items():
            if spec.immutable:
                for idx in range(spec.size):
                    self._held[name][idx] = _ElemPermState(Fraction(1, 1), PermMode.READ)

        for grant in initial_grants:
            self._apply_grant(grant, add=True, where=f"task {task_id} initial")

    def _apply_grant(self, grant: PermGrant, *, add: bool, where: str) -> None:
        if grant.buffer not in self._specs:
            raise KeyError(f"{where}: unknown buffer {grant.buffer!r}.")
        spec = self._specs[grant.buffer]
        if spec.immutable:
            raise PermissionError(
                f"{where}: immutable buffer {grant.buffer!r} cannot participate in mutable permission transfers."
            )
        if grant.end > spec.size:
            raise IndexError(
                f"{where}: grant [{grant.start}:{grant.end}) exceeds buffer {grant.buffer!r} size {spec.size}."
            )
        states = self._held[grant.buffer]
        for idx in range(grant.start, grant.end):
            if add:
                states[idx].add(grant.share, grant.mode, f"{where} {grant.buffer}[{idx}]")
            else:
                states[idx].remove(grant.share, grant.mode, f"{where} {grant.buffer}[{idx}]")

    def take(self, link_name: str) -> None:
        if link_name not in self._allowed_takes:
            raise PermissionError(f"Task {self.task_id}: undeclared take({link_name!r}).")
        if link_name in self.taken_links:
            raise PermissionError(f"Task {self.task_id}: duplicate take({link_name!r}).")
        for grant in self._allowed_takes[link_name]:
            self._apply_grant(grant, add=True, where=f"task {self.task_id} take({link_name})")
        self.taken_links.append(link_name)
        sync_node = f"link:{link_name}"
        self.phase_edges.append((sync_node, f"after_take:{self.task_id}:{link_name}"))
        self.phase_edges.append((self._last_sync_node, f"after_take:{self.task_id}:{link_name}"))
        self._last_sync_node = f"after_take:{self.task_id}:{link_name}"

    def give(self, link_name: str) -> None:
        if link_name not in self._allowed_gives:
            raise PermissionError(f"Task {self.task_id}: undeclared give({link_name!r}).")
        if link_name in self.given_links:
            raise PermissionError(f"Task {self.task_id}: duplicate give({link_name!r}).")
        for grant in self._allowed_gives[link_name]:
            self._apply_grant(grant, add=False, where=f"task {self.task_id} give({link_name})")
        self.given_links.append(link_name)
        sync_node = f"link:{link_name}"
        after_node = f"after_give:{self.task_id}:{link_name}"
        self.phase_edges.append((self._last_sync_node, sync_node))
        self.phase_edges.append((self._last_sync_node, after_node))
        self._last_sync_node = after_node

    def read(self, buffer: str, index: int) -> float:
        self.access_count += 1
        spec = self._check_bounds(buffer, index, "read")
        if not spec.immutable:
            st = self._held[buffer][index]
            if st.share <= 0 or st.mode not in (PermMode.READ, PermMode.WRITE):
                raise PermissionError(
                    f"Task {self.task_id}: unauthorized read on {buffer}[{index}] "
                    f"(holding share={st.share}, mode={st.mode})."
                )
        return float(self._buffers[buffer][index])

    def write(self, buffer: str, index: int, value: float) -> None:
        self.access_count += 1
        spec = self._check_bounds(buffer, index, "write")
        if spec.immutable:
            raise PermissionError(
                f"Task {self.task_id}: illegal write to immutable input {buffer}[{index}]."
            )
        st = self._held[buffer][index]
        if st.share != Fraction(1, 1) or st.mode != PermMode.WRITE:
            raise PermissionError(
                f"Task {self.task_id}: unauthorized write on {buffer}[{index}] "
                f"(requires full WRITE share 1, holding share={st.share}, mode={st.mode})."
            )
        self._buffers[buffer][index] = value

    def atomic_add(self, buffer: str, index: int, delta: float) -> None:
        self.access_count += 1
        spec = self._check_bounds(buffer, index, "atomic_add")
        if spec.immutable:
            raise PermissionError(
                f"Task {self.task_id}: illegal atomic_add to immutable input {buffer}[{index}]."
            )
        st = self._held[buffer][index]
        if st.share <= 0 or st.mode not in (PermMode.ATOMIC_ADD, PermMode.WRITE):
            raise PermissionError(
                f"Task {self.task_id}: unauthorized atomic_add on {buffer}[{index}] "
                f"(holding share={st.share}, mode={st.mode})."
            )
        self._buffers[buffer][index] += delta

    def _check_bounds(self, buffer: str, index: int, op: str) -> BufferSpec:
        if buffer not in self._specs:
            raise KeyError(f"Task {self.task_id}: {op} on unknown buffer {buffer!r}.")
        spec = self._specs[buffer]
        if not 0 <= index < spec.size:
            raise IndexError(
                f"Task {self.task_id}: out-of-bounds {op} on {buffer}[{index}] (size {spec.size})."
            )
        return spec


@dataclass
class TaskSpec:
    """Single task in a decomposed megakernel."""

    task_id: str
    fn: Callable[[TaskExecutionContext], None]
    initial_grants: list[PermGrant] = field(default_factory=list)
    takes: dict[str, list[PermGrant]] = field(default_factory=dict)
    gives: dict[str, list[PermGrant]] = field(default_factory=dict)


class VerificationReport(StrictModel):
    kernel_name: str
    verified: bool
    num_tasks: int
    num_links: int
    traced_accesses: int
    max_abs_error: float
    max_rel_error: float
    reasons: list[str]


def _compatible_Link_modes(in_modes: set[PermMode], out_modes: set[PermMode]) -> bool:
    allowed = {PermMode.READ, PermMode.WRITE, PermMode.ATOMIC_ADD}
    return in_modes.issubset(allowed) and out_modes.issubset(allowed)


def verify_megakernel(
    *,
    kernel_name: str,
    buffers: list[BufferSpec],
    initial_data: dict[str, np.ndarray],
    links: list[LinkSpec],
    tasks: list[TaskSpec],
    output_buffers: list[str],
    reference_fn: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]],
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> VerificationReport:
    """Trusted compositional verification of a decomposed megakernel on a test input."""
    reasons: list[str] = []
    spec_map = {b.name: b for b in buffers}
    if len(spec_map) != len(buffers):
        return VerificationReport(
            kernel_name=kernel_name,
            verified=False,
            num_tasks=len(tasks),
            num_links=len(links),
            traced_accesses=0,
            max_abs_error=0.0,
            max_rel_error=0.0,
            reasons=["Duplicate buffer specification."],
        )

    link_map = {lnk.name: lnk for lnk in links}
    if len(link_map) != len(links):
        return VerificationReport(
            kernel_name=kernel_name,
            verified=False,
            num_tasks=len(tasks),
            num_links=len(links),
            traced_accesses=0,
            max_abs_error=0.0,
            max_rel_error=0.0,
            reasons=["Duplicate link specification."],
        )

    if not output_buffers or len(set(output_buffers)) != len(output_buffers):
        return VerificationReport(
            kernel_name=kernel_name,
            verified=False,
            num_tasks=len(tasks),
            num_links=len(links),
            traced_accesses=0,
            max_abs_error=0.0,
            max_rel_error=0.0,
            reasons=["output_buffers must be non-empty with unique buffer names."],
        )

    task_ids = [t.task_id for t in tasks]
    if not tasks or len(set(task_ids)) != len(tasks):
        return VerificationReport(
            kernel_name=kernel_name,
            verified=False,
            num_tasks=len(tasks),
            num_links=len(links),
            traced_accesses=0,
            max_abs_error=0.0,
            max_rel_error=0.0,
            reasons=["Tasks must be non-empty with unique task_ids."],
        )

    # Snapshot immutable inputs for bytewise preservation check.
    working: dict[str, np.ndarray] = {}
    immutable_snapshots: dict[str, bytes] = {}
    for name, spec in spec_map.items():
        if name not in initial_data:
            return VerificationReport(
                kernel_name=kernel_name,
                verified=False,
                num_tasks=len(tasks),
                num_links=len(links),
                traced_accesses=0,
                max_abs_error=0.0,
                max_rel_error=0.0,
                reasons=[f"Missing initial_data for buffer {name!r}."],
            )
        arr = np.asarray(initial_data[name], dtype=np.float64).reshape(-1).copy()
        if arr.size != spec.size:
            return VerificationReport(
                kernel_name=kernel_name,
                verified=False,
                num_tasks=len(tasks),
                num_links=len(links),
                traced_accesses=0,
                max_abs_error=0.0,
                max_rel_error=0.0,
                reasons=[f"Buffer {name!r} data size {arr.size} != declared {spec.size}."],
            )
        working[name] = arr
        if spec.immutable:
            immutable_snapshots[name] = arr.tobytes()

    # 1. Check initial entry permission pool: no two tasks can start with overlapping
    # conflicting permissions exceeding total share 1 on any mutable element.
    entry_pool: dict[str, list[_ElemPermState]] = {
        name: [_ElemPermState() for _ in range(spec.size)]
        for name, spec in spec_map.items()
        if not spec.immutable
    }
    try:
        for task in tasks:
            for grant in task.initial_grants:
                if grant.buffer not in spec_map:
                    raise KeyError(f"Unknown buffer {grant.buffer!r} in task {task.task_id}.")
                if spec_map[grant.buffer].immutable:
                    raise PermissionError(
                        f"Task {task.task_id}: immutable buffer {grant.buffer!r} needs no mutable grant."
                    )
                if grant.end > spec_map[grant.buffer].size:
                    raise IndexError(
                        f"Task {task.task_id}: initial grant [{grant.start}:{grant.end}) out of bounds."
                    )
                for idx in range(grant.start, grant.end):
                    entry_pool[grant.buffer][idx].add(
                        grant.share,
                        grant.mode,
                        f"initial entry pool {grant.buffer}[{idx}] (task {task.task_id})",
                    )
    except (PermissionError, KeyError, IndexError) as exc:
        return VerificationReport(
            kernel_name=kernel_name,
            verified=False,
            num_tasks=len(tasks),
            num_links=len(links),
            traced_accesses=0,
            max_abs_error=0.0,
            max_rel_error=0.0,
            reasons=[f"Initial permission conflict: {exc}"],
        )

    # 2. Check Inter-Task Link Contracts: quorum counts, permission conservation,
    # mode transition validity, and wait-for DAG deadlock freedom.
    link_givers: dict[str, list[tuple[str, list[PermGrant]]]] = defaultdict(list)
    link_takers: dict[str, list[tuple[str, list[PermGrant]]]] = defaultdict(list)
    static_edges: list[tuple[str, str]] = []

    for task in tasks:
        for lname, grants in task.gives.items():
            if lname not in link_map:
                reasons.append(f"Task {task.task_id} gives to undeclared link {lname!r}.")
            link_givers[lname].append((task.task_id, grants))
        for lname, grants in task.takes.items():
            if lname not in link_map:
                reasons.append(f"Task {task.task_id} takes from undeclared link {lname!r}.")
            link_takers[lname].append((task.task_id, grants))

    if reasons:
        return VerificationReport(
            kernel_name=kernel_name,
            verified=False,
            num_tasks=len(tasks),
            num_links=len(links),
            traced_accesses=0,
            max_abs_error=0.0,
            max_rel_error=0.0,
            reasons=reasons,
        )

    for lname, lspec in link_map.items():
        givers = link_givers[lname]
        takers = link_takers[lname]
        if len(givers) != lspec.expected_givers:
            reasons.append(
                f"Link {lname!r} expected {lspec.expected_givers} givers, got {len(givers)}."
            )
        if len(takers) != lspec.expected_takers:
            reasons.append(
                f"Link {lname!r} expected {lspec.expected_takers} takers, got {len(takers)}."
            )

        in_shares: dict[tuple[str, int], Fraction] = defaultdict(lambda: Fraction(0, 1))
        in_modes: dict[tuple[str, int], set[PermMode]] = defaultdict(set)
        for tid, grants in givers:
            for g in grants:
                if g.buffer not in spec_map or spec_map[g.buffer].immutable:
                    reasons.append(f"Link {lname!r} giver {tid} references invalid/immutable buffer {g.buffer!r}.")
                    continue
                if g.end > spec_map[g.buffer].size:
                    reasons.append(f"Link {lname!r} giver {tid} slice out of bounds.")
                    continue
                for idx in range(g.start, g.end):
                    in_shares[(g.buffer, idx)] += g.share
                    in_modes[(g.buffer, idx)].add(g.mode)

        out_states: dict[tuple[str, int], _ElemPermState] = defaultdict(_ElemPermState)
        out_modes: dict[tuple[str, int], set[PermMode]] = defaultdict(set)
        for tid, grants in takers:
            for g in grants:
                if g.buffer not in spec_map or spec_map[g.buffer].immutable:
                    reasons.append(f"Link {lname!r} taker {tid} references invalid/immutable buffer {g.buffer!r}.")
                    continue
                if g.end > spec_map[g.buffer].size:
                    reasons.append(f"Link {lname!r} taker {tid} slice out of bounds.")
                    continue
                for idx in range(g.start, g.end):
                    try:
                        out_states[(g.buffer, idx)].add(
                            g.share, g.mode, f"link {lname} takers {g.buffer}[{idx}]"
                        )
                    except PermissionError as exc:
                        reasons.append(str(exc))
                    out_modes[(g.buffer, idx)].add(g.mode)

        # Permission conservation: takers cannot extract more share than givers deposited,
        # and transitioning TO exclusive WRITE or converting FROM ATOMIC_ADD to READ/WRITE
        # requires full share 1 to be collected at the link barrier (no lingering writers/atomics!).
        for key, st in out_states.items():
            deposited = in_shares[key]
            if st.share > deposited:
                reasons.append(
                    f"Link {lname!r} fabricates permission on {key[0]}[{key[1]}]: "
                    f"taken {st.share} > given {deposited}."
                )
                continue
            im = in_modes[key]
            om = out_modes[key]
            if not _compatible_Link_modes(im, om):
                reasons.append(f"Link {lname!r} has incompatible modes on {key[0]}[{key[1]}].")
            if om != im and deposited != Fraction(1, 1):
                reasons.append(
                    f"Link {lname!r} changes access mode ({im} -> {om}) on {key[0]}[{key[1]}] "
                    f"without collecting full share 1 (collected {deposited}); lingering race possible."
                )

    if reasons:
        return VerificationReport(
            kernel_name=kernel_name,
            verified=False,
            num_tasks=len(tasks),
            num_links=len(links),
            traced_accesses=0,
            max_abs_error=0.0,
            max_rel_error=0.0,
            reasons=reasons,
        )

    # 3. Order tasks topologically by link dependencies to check for inter-task deadlocks
    # before running the single CPU instruction trace, then also verify intra-task sync order!
    task_map = {t.task_id: t for t in tasks}
    adj: dict[str, set[str]] = defaultdict(set)
    indeg: dict[str, int] = {t.task_id: 0 for t in tasks}
    for lname in link_map:
        g_ids = [tid for tid, _ in link_givers[lname]]
        t_ids = [tid for tid, _ in link_takers[lname]]
        for gid in g_ids:
            for tid in t_ids:
                if gid == tid:
                    # Intra-task take-after-give or give-after-take is checked by phase_edges below.
                    continue
                if tid not in adj[gid]:
                    adj[gid].add(tid)
                    indeg[tid] += 1

    # Note: In persistent megakernels, two CTAs (tasks) can participate in multiple barriers
    # together if represented as per-stage tasks, OR if a persistent CTA loops across barriers.
    # If CTAs have symmetric edges (CTA0 <-> CTA1 across a grid barrier), task-level edges cycle
    # even when phase-level edges (`stage0 -> barrier0 -> stage1`) are a strict DAG!
    # Therefore we execute tasks in coroutine/phase-lockstep or topological order and check the
    # exact phase-level wait-for graph for cycles!
    queue = deque([tid for tid, d in indeg.items() if d == 0])
    topo_order: list[str] = []
    while queue:
        u = queue.popleft()
        topo_order.append(u)
        for v in sorted(adj[u]):
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    if len(topo_order) != len(tasks):
        reasons.append(
            "Deadlock / cyclic inter-task dependency detected: tasks wait on links in a cycle "
            "(decompose persistent CTAs into per-stage tasks separated by barrier links)."
        )
        return VerificationReport(
            kernel_name=kernel_name,
            verified=False,
            num_tasks=len(tasks),
            num_links=len(links),
            traced_accesses=0,
            max_abs_error=0.0,
            max_rel_error=0.0,
            reasons=reasons,
        )

    # 4. Execute single CPU instruction-by-instruction trace in valid topological schedule.
    total_accesses = 0
    for tid in topo_order:
        task = task_map[tid]
        ctx = TaskExecutionContext(
            task_id=task.task_id,
            buffers=working,
            specs=spec_map,
            initial_grants=task.initial_grants,
            allowed_takes=task.takes,
            allowed_gives=task.gives,
        )
        try:
            task.fn(ctx)
        except (PermissionError, IndexError, KeyError) as exc:
            return VerificationReport(
                kernel_name=kernel_name,
                verified=False,
                num_tasks=len(tasks),
                num_links=len(links),
                traced_accesses=total_accesses + ctx.access_count,
                max_abs_error=0.0,
                max_rel_error=0.0,
                reasons=[str(exc)],
            )
        total_accesses += ctx.access_count

        # Verify every declared take and give actually executed (no skipped give causing deadlock!).
        missing_gives = set(task.gives) - set(ctx.given_links)
        missing_takes = set(task.takes) - set(ctx.taken_links)
        if missing_gives:
            reasons.append(
                f"Deadlock risk: task {task.task_id} did not execute declared give(s) {sorted(missing_gives)}."
            )
        if missing_takes:
            reasons.append(
                f"Protocol violation: task {task.task_id} did not execute declared take(s) {sorted(missing_takes)}."
            )
        static_edges.extend(ctx.phase_edges)

    if reasons:
        return VerificationReport(
            kernel_name=kernel_name,
            verified=False,
            num_tasks=len(tasks),
            num_links=len(links),
            traced_accesses=total_accesses,
            max_abs_error=0.0,
            max_rel_error=0.0,
            reasons=reasons,
        )

    # Check phase-level wait-for graph for cycles (handles intra-task take(L) -> give(L) self-deadlock!).
    nodes: set[str] = set()
    padj: dict[str, set[str]] = defaultdict(set)
    pindeg: dict[str, int] = defaultdict(int)
    for u, v in static_edges:
        nodes.add(u)
        nodes.add(v)
        if v not in padj[u]:
            padj[u].add(v)
            pindeg[v] += 1
    pq = deque([n for n in nodes if pindeg[n] == 0])
    visited = 0
    while pq:
        u = pq.popleft()
        visited += 1
        for v in padj[u]:
            pindeg[v] -= 1
            if pindeg[v] == 0:
                pq.append(v)
    if visited != len(nodes):
        return VerificationReport(
            kernel_name=kernel_name,
            verified=False,
            num_tasks=len(tasks),
            num_links=len(links),
            traced_accesses=total_accesses,
            max_abs_error=0.0,
            max_rel_error=0.0,
            reasons=["Deadlock detected in phase wait-for graph (cyclic take/give ordering)."],
        )

    # 5. Bytewise immutable-input preservation & numerical reference check.
    for name, snap in immutable_snapshots.items():
        if working[name].tobytes() != snap:
            reasons.append(f"Immutable input buffer {name!r} was mutated.")

    ref_inputs = {
        name: np.asarray(initial_data[name], dtype=np.float64).reshape(-1).copy()
        for name in spec_map
    }
    ref_outputs = reference_fn(ref_inputs)

    max_abs = 0.0
    max_rel = 0.0
    for out_name in output_buffers:
        if out_name not in working or out_name not in ref_outputs:
            reasons.append(f"Missing output buffer {out_name!r} in kernel or reference.")
            continue
        actual = working[out_name]
        expected = np.asarray(ref_outputs[out_name], dtype=np.float64).reshape(-1)
        if actual.shape != expected.shape:
            reasons.append(
                f"Output {out_name!r} shape mismatch: {actual.shape} vs {expected.shape}."
            )
            continue
        if not np.all(np.isfinite(actual)):
            reasons.append(f"Output {out_name!r} contains NaN or Inf.")
            continue
        if not np.all(np.isfinite(expected)):
            reasons.append(f"Reference output {out_name!r} contains NaN or Inf.")
            continue
        diff = np.abs(actual - expected)
        abs_err = float(np.max(diff)) if diff.size else 0.0
        denom = np.maximum(np.abs(expected), 1e-12)
        rel_err = float(np.max(diff / denom)) if diff.size else 0.0
        max_abs = max(max_abs, abs_err)
        max_rel = max(max_rel, rel_err)
        if not np.allclose(actual, expected, atol=atol, rtol=rtol):
            reasons.append(
                f"Output {out_name!r} failed reference check (max_abs={abs_err:.3e}, max_rel={rel_err:.3e})."
            )

    return VerificationReport(
        kernel_name=kernel_name,
        verified=not reasons,
        num_tasks=len(tasks),
        num_links=len(links),
        traced_accesses=total_accesses,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        reasons=reasons,
    )


def _silu_scalar(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def _sigmoid_scalar(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def verify_sm120_hc_fused_decomposition(
    *, num_ctas: int = 8, hc: int = 4, hs: int = 16, lowrank: int = 16, seed: int = 2026
) -> VerificationReport:
    """Verify the exact 3-stage persistent task/link structure of `sm120_hc_combine_norm_mix_kernel`."""
    if num_ctas < hc or lowrank % num_ctas != 0 or hs % num_ctas != 0:
        raise ValueError("Scaled verification dimensions must divide cleanly across num_ctas >= hc.")
    k_dim = hc * hs
    eps = 1e-6
    rng = np.random.default_rng(seed)
    initial_data = {
        "block_out": rng.standard_normal(hs) * 0.3,
        "residual": rng.standard_normal(k_dim) * 0.3,
        "normed_res": rng.standard_normal(k_dim) * 0.3,
        "w_inject": (rng.standard_normal((hc, k_dim)) * 0.1).reshape(-1),
        "w_next_norm": rng.standard_normal(k_dim) * 0.1,
        "w_down": (rng.standard_normal((lowrank, k_dim)) * 0.1).reshape(-1),
        "w_up": (rng.standard_normal((k_dim, lowrank)) * 0.1).reshape(-1),
        "combined_out": np.zeros(k_dim),
        "next_normed_out": np.zeros(k_dim),
        "ws_act": np.zeros(lowrank),
        "next_mixed_out": np.zeros(hs),
    }
    buffers = [
        BufferSpec("block_out", hs, immutable=True),
        BufferSpec("residual", k_dim, immutable=True),
        BufferSpec("normed_res", k_dim, immutable=True),
        BufferSpec("w_inject", hc * k_dim, immutable=True),
        BufferSpec("w_next_norm", k_dim, immutable=True),
        BufferSpec("w_down", lowrank * k_dim, immutable=True),
        BufferSpec("w_up", k_dim * lowrank, immutable=True),
        BufferSpec("combined_out", k_dim, immutable=False),
        BufferSpec("next_normed_out", k_dim, immutable=False),
        BufferSpec("ws_act", lowrank, immutable=False),
        BufferSpec("next_mixed_out", hs, immutable=False),
    ]
    links = [
        LinkSpec("hc_barrier_0", LinkContractKind.GRID_BARRIER, num_ctas, num_ctas, epoch_monotonic=True),
        LinkSpec("hc_barrier_1", LinkContractKind.GRID_BARRIER, num_ctas, num_ctas, epoch_monotonic=True),
    ]
    tasks: list[TaskSpec] = []

    # Stage 1: CTAs 0..hc-1 compute per-branch combine + grouped GemmaRMSNorm; all CTAs enter barrier_0.
    for pid in range(num_ctas):
        init_g: list[PermGrant] = []
        give_g: list[PermGrant] = []
        if pid < hc:
            bs, be = pid * hs, (pid + 1) * hs
            init_g.extend(
                [
                    PermGrant("combined_out", bs, be, Fraction(1, 1), PermMode.WRITE),
                    PermGrant("next_normed_out", bs, be, Fraction(1, 1), PermMode.WRITE),
                ]
            )
            give_g.append(PermGrant("next_normed_out", bs, be, Fraction(1, 1), PermMode.WRITE))

        def make_stg1(c=pid):
            def fn(ctx: TaskExecutionContext) -> None:
                if c < hc:
                    dot = 0.0
                    for idx in range(k_dim):
                        dot += ctx.read("normed_res", idx) * ctx.read("w_inject", c * k_dim + idx)
                    gate = 2.0 * _sigmoid_scalar(dot / hc)
                    sq = 0.0
                    comb_vals = []
                    for i in range(hs):
                        val = ctx.read("residual", c * hs + i) + gate * ctx.read("block_out", i)
                        ctx.write("combined_out", c * hs + i, val)
                        comb_vals.append(val)
                        sq += val * val
                    inv_rms = 1.0 / math.sqrt(sq / hs + eps)
                    for i in range(hs):
                        wn = ctx.read("w_next_norm", c * hs + i)
                        ctx.write("next_normed_out", c * hs + i, comb_vals[i] * inv_rms * (1.0 + wn))
                ctx.give("hc_barrier_0")

            return fn

        tasks.append(
            TaskSpec(
                task_id=f"hc_stg1_cta{pid}",
                fn=make_stg1(),
                initial_grants=init_g,
                gives={"hc_barrier_0": give_g},
            )
        )

    # Stage 2: Deterministic W_down GEMV + SiLU(x/hc) across all CTAs (disjoint rows, zero atomics!).
    lr_chunk = lowrank // num_ctas
    for pid in range(num_ctas):
        ls, le = pid * lr_chunk, (pid + 1) * lr_chunk

        def make_stg2(r_start=ls, r_end=le):
            def fn(ctx: TaskExecutionContext) -> None:
                ctx.take("hc_barrier_0")
                for r in range(r_start, r_end):
                    acc = 0.0
                    for idx in range(k_dim):
                        acc += ctx.read("next_normed_out", idx) * ctx.read("w_down", r * k_dim + idx)
                    ctx.write("ws_act", r, _silu_scalar(acc / hc))
                ctx.give("hc_barrier_1")

            return fn

        tasks.append(
            TaskSpec(
                task_id=f"hc_stg2_cta{pid}",
                fn=make_stg2(),
                initial_grants=[PermGrant("ws_act", ls, le, Fraction(1, 1), PermMode.WRITE)],
                takes={
                    "hc_barrier_0": [
                        PermGrant("next_normed_out", 0, k_dim, Fraction(1, num_ctas), PermMode.READ)
                    ]
                },
                gives={
                    "hc_barrier_1": [
                        PermGrant("ws_act", ls, le, Fraction(1, 1), PermMode.WRITE),
                        PermGrant("next_normed_out", 0, k_dim, Fraction(1, num_ctas), PermMode.READ),
                    ]
                },
            )
        )

    # Stage 3: W_up GEMV + Sigmoid + 4-branch mean -> next_mixed_out.
    hs_chunk = hs // num_ctas
    for pid in range(num_ctas):
        js, je = pid * hs_chunk, (pid + 1) * hs_chunk

        def make_stg3(j_start=js, j_end=je):
            def fn(ctx: TaskExecutionContext) -> None:
                ctx.take("hc_barrier_1")
                for j in range(j_start, j_end):
                    bsum = 0.0
                    for c in range(hc):
                        urow = c * hs + j
                        udot = 0.0
                        for r in range(lowrank):
                            udot += ctx.read("ws_act", r) * ctx.read("w_up", urow * lowrank + r)
                        bsum += _sigmoid_scalar(udot) * ctx.read("next_normed_out", urow)
                    ctx.write("next_mixed_out", j, bsum / hc)

            return fn

        tasks.append(
            TaskSpec(
                task_id=f"hc_stg3_cta{pid}",
                fn=make_stg3(),
                initial_grants=[PermGrant("next_mixed_out", js, je, Fraction(1, 1), PermMode.WRITE)],
                takes={
                    "hc_barrier_1": [
                        PermGrant("ws_act", 0, lowrank, Fraction(1, num_ctas), PermMode.READ),
                        PermGrant("next_normed_out", 0, k_dim, Fraction(1, num_ctas), PermMode.READ),
                    ]
                },
            )
        )

    def ref_fn(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        wi = d["w_inject"].reshape(hc, k_dim)
        gates = 2.0 / (1.0 + np.exp(-(wi @ d["normed_res"]) / hc))
        comb = d["residual"].reshape(hc, hs) + gates[:, None] * d["block_out"][None, :]
        var = np.mean(comb * comb, axis=-1, keepdims=True)
        normed = (comb / np.sqrt(var + eps)).reshape(-1) * (1.0 + d["w_next_norm"])
        wd = d["w_down"].reshape(lowrank, k_dim)
        wu = d["w_up"].reshape(k_dim, lowrank)
        h = wd @ normed / hc
        act = h / (1.0 + np.exp(-h))
        ug = 1.0 / (1.0 + np.exp(-(wu @ act))).reshape(hc, hs)
        mixed = np.mean(ug * normed.reshape(hc, hs), axis=0)
        return {
            "combined_out": comb.reshape(-1),
            "next_normed_out": normed,
            "next_mixed_out": mixed,
        }

    return verify_megakernel(
        kernel_name="sm120_hc_combine_norm_mix_kernel",
        buffers=buffers,
        initial_data=initial_data,
        links=links,
        tasks=tasks,
        output_buffers=["combined_out", "next_normed_out", "next_mixed_out"],
        reference_fn=ref_fn,
    )


def verify_sm120_qwen4_megamoe_decomposition(
    *,
    num_ctas: int = 8,
    num_experts: int = 16,
    topk: int = 4,
    hidden: int = 16,
    inter: int = 8,
    seed: int = 2026,
) -> VerificationReport:
    """Verify the exact 3-stage persistent task/link structure of `sm120_qwen4_megamoe_kernel`."""
    if (
        num_ctas < 4
        or inter % num_ctas != 0
        or num_experts % (num_ctas // 2) != 0
        or (topk * inter) % num_ctas != 0
        or hidden % num_ctas != 0
    ):
        raise ValueError("Scaled MegaMoE verification dimensions must partition cleanly across num_ctas.")
    rng = np.random.default_rng(seed)
    initial_data = {
        "x": rng.standard_normal(hidden) * 0.4,
        "w_router": (rng.standard_normal((num_experts, hidden)) * 0.1).reshape(-1),
        "w_sh_gate_up": (rng.standard_normal((2 * inter, hidden)) * 0.1).reshape(-1),
        "w_sh_down": (rng.standard_normal((hidden, inter)) * 0.1).reshape(-1),
        "w_sh_scalar": rng.standard_normal(hidden) * 0.1,
        "w13": (rng.standard_normal((num_experts, 2 * inter, hidden)) * 0.1).reshape(-1),
        "w2": (rng.standard_normal((num_experts, hidden, inter)) * 0.1).reshape(-1),
        "ws_router_logits": np.zeros(num_experts),
        "ws_sh_inter": np.zeros(inter),
        "ws_sh_scale": np.zeros(1),
        "ws_xq": np.zeros(hidden),
        "ws_z": np.zeros(topk * inter),
        "out": np.zeros(hidden),
    }
    buffers = [
        BufferSpec("x", hidden, immutable=True),
        BufferSpec("w_router", num_experts * hidden, immutable=True),
        BufferSpec("w_sh_gate_up", 2 * inter * hidden, immutable=True),
        BufferSpec("w_sh_down", hidden * inter, immutable=True),
        BufferSpec("w_sh_scalar", hidden, immutable=True),
        BufferSpec("w13", num_experts * 2 * inter * hidden, immutable=True),
        BufferSpec("w2", num_experts * hidden * inter, immutable=True),
        BufferSpec("ws_router_logits", num_experts, immutable=False),
        BufferSpec("ws_sh_inter", inter, immutable=False),
        BufferSpec("ws_sh_scale", 1, immutable=False),
        BufferSpec("ws_xq", hidden, immutable=False),
        BufferSpec("ws_z", topk * inter, immutable=False),
        BufferSpec("out", hidden, immutable=False),
    ]
    links = [
        LinkSpec("moe_barrier_0", LinkContractKind.GRID_BARRIER, num_ctas, num_ctas, epoch_monotonic=True),
        LinkSpec("moe_barrier_1", LinkContractKind.GRID_BARRIER, num_ctas, num_ctas, epoch_monotonic=True),
    ]
    tasks: list[TaskSpec] = []
    router_ctas = num_ctas // 2
    exp_per_rcta = num_experts // router_ctas
    sh_chunk = inter // num_ctas

    # Stage 1: All CTAs compute shared gate_up+SwiGLU; CTAs 0..router_ctas-1 compute router_logits;
    # CTA router_ctas computes shared scalar gate; CTA router_ctas+1 quantizes/prepares ws_xq.
    for pid in range(num_ctas):
        sh_s, sh_e = pid * sh_chunk, (pid + 1) * sh_chunk
        init_g = [PermGrant("ws_sh_inter", sh_s, sh_e, Fraction(1, 1), PermMode.WRITE)]
        give_g = [PermGrant("ws_sh_inter", sh_s, sh_e, Fraction(1, 1), PermMode.WRITE)]
        if pid < router_ctas:
            rs, re = pid * exp_per_rcta, (pid + 1) * exp_per_rcta
            init_g.append(PermGrant("ws_router_logits", rs, re, Fraction(1, 1), PermMode.WRITE))
            give_g.append(PermGrant("ws_router_logits", rs, re, Fraction(1, 1), PermMode.WRITE))
        elif pid == router_ctas:
            init_g.append(PermGrant("ws_sh_scale", 0, 1, Fraction(1, 1), PermMode.WRITE))
            give_g.append(PermGrant("ws_sh_scale", 0, 1, Fraction(1, 1), PermMode.WRITE))
        elif pid == router_ctas + 1:
            init_g.append(PermGrant("ws_xq", 0, hidden, Fraction(1, 1), PermMode.WRITE))
            give_g.append(PermGrant("ws_xq", 0, hidden, Fraction(1, 1), PermMode.WRITE))

        def make_moe_stg1(p=pid, ss=sh_s, se=sh_e):
            def fn(ctx: TaskExecutionContext) -> None:
                for i in range(ss, se):
                    g_acc = sum(ctx.read("x", k) * ctx.read("w_sh_gate_up", i * hidden + k) for k in range(hidden))
                    u_acc = sum(
                        ctx.read("x", k) * ctx.read("w_sh_gate_up", (inter + i) * hidden + k)
                        for k in range(hidden)
                    )
                    ctx.write("ws_sh_inter", i, _silu_scalar(g_acc) * u_acc)
                if p < router_ctas:
                    for e in range(p * exp_per_rcta, (p + 1) * exp_per_rcta):
                        r_acc = sum(ctx.read("x", k) * ctx.read("w_router", e * hidden + k) for k in range(hidden))
                        ctx.write("ws_router_logits", e, r_acc)
                elif p == router_ctas:
                    s_acc = sum(ctx.read("x", k) * ctx.read("w_sh_scalar", k) for k in range(hidden))
                    ctx.write("ws_sh_scale", 0, _sigmoid_scalar(s_acc))
                elif p == router_ctas + 1:
                    for k in range(hidden):
                        ctx.write("ws_xq", k, ctx.read("x", k))
                ctx.give("moe_barrier_0")

            return fn

        tasks.append(
            TaskSpec(
                task_id=f"moe_stg1_cta{pid}",
                fn=make_moe_stg1(),
                initial_grants=init_g,
                gives={"moe_barrier_0": give_g},
            )
        )

    # Stage 2: In-CTA top-k routing + routed W13 ([Up, Gate]) + SwiGLU -> ws_z.
    z_chunk = (topk * inter) // num_ctas
    for pid in range(num_ctas):
        zs, ze = pid * z_chunk, (pid + 1) * z_chunk

        def make_moe_stg2(z_start=zs, z_end=ze):
            def fn(ctx: TaskExecutionContext) -> None:
                ctx.take("moe_barrier_0")
                logits = [ctx.read("ws_router_logits", e) for e in range(num_experts)]
                mval = max(logits)
                probs = [math.exp(v - mval) for v in logits]
                psum = sum(probs)
                probs = [v / psum for v in probs]
                order = sorted(range(num_experts), key=lambda idx: (-probs[idx], idx))[:topk]
                for flat_idx in range(z_start, z_end):
                    slot = flat_idx // inter
                    row = flat_idx % inter
                    exp = order[slot]
                    base = exp * (2 * inter * hidden)
                    u_acc = sum(ctx.read("ws_xq", k) * ctx.read("w13", base + row * hidden + k) for k in range(hidden))
                    g_acc = sum(
                        ctx.read("ws_xq", k) * ctx.read("w13", base + (inter + row) * hidden + k)
                        for k in range(hidden)
                    )
                    ctx.write("ws_z", flat_idx, _silu_scalar(g_acc) * u_acc)
                ctx.give("moe_barrier_1")

            return fn

        tasks.append(
            TaskSpec(
                task_id=f"moe_stg2_cta{pid}",
                fn=make_moe_stg2(),
                initial_grants=[PermGrant("ws_z", zs, ze, Fraction(1, 1), PermMode.WRITE)],
                takes={
                    "moe_barrier_0": [
                        PermGrant("ws_router_logits", 0, num_experts, Fraction(1, num_ctas), PermMode.READ),
                        PermGrant("ws_xq", 0, hidden, Fraction(1, num_ctas), PermMode.READ),
                        PermGrant("ws_sh_inter", 0, inter, Fraction(1, num_ctas), PermMode.READ),
                        PermGrant("ws_sh_scale", 0, 1, Fraction(1, num_ctas), PermMode.READ),
                    ]
                },
                gives={
                    "moe_barrier_1": [
                        PermGrant("ws_z", zs, ze, Fraction(1, 1), PermMode.WRITE),
                        PermGrant("ws_router_logits", 0, num_experts, Fraction(1, num_ctas), PermMode.READ),
                        PermGrant("ws_sh_inter", 0, inter, Fraction(1, num_ctas), PermMode.READ),
                        PermGrant("ws_sh_scale", 0, 1, Fraction(1, num_ctas), PermMode.READ),
                    ]
                },
            )
        )

    # Stage 3: Routed W2 + Shared Down + Deterministic Weighted Sum -> out.
    out_chunk = hidden // num_ctas
    for pid in range(num_ctas):
        os_i, oe_i = pid * out_chunk, (pid + 1) * out_chunk

        def make_moe_stg3(o_start=os_i, o_end=oe_i):
            def fn(ctx: TaskExecutionContext) -> None:
                ctx.take("moe_barrier_1")
                logits = [ctx.read("ws_router_logits", e) for e in range(num_experts)]
                mval = max(logits)
                probs = [math.exp(v - mval) for v in logits]
                psum = sum(probs)
                probs = [v / psum for v in probs]
                order = sorted(range(num_experts), key=lambda idx: (-probs[idx], idx))[:topk]
                tw = [probs[idx] for idx in order]
                tw_sum = sum(tw)
                tw = [w / tw_sum for w in tw]
                sh_scale = ctx.read("ws_sh_scale", 0)
                for col in range(o_start, o_end):
                    routed_val = 0.0
                    for slot, exp in enumerate(order):
                        w2_base = exp * (hidden * inter) + col * inter
                        fc2 = sum(
                            ctx.read("ws_z", slot * inter + r) * ctx.read("w2", w2_base + r)
                            for r in range(inter)
                        )
                        routed_val += tw[slot] * fc2
                    sh_down = sum(
                        ctx.read("ws_sh_inter", r) * ctx.read("w_sh_down", col * inter + r)
                        for r in range(inter)
                    )
                    ctx.write("out", col, routed_val + sh_scale * sh_down)

            return fn

        tasks.append(
            TaskSpec(
                task_id=f"moe_stg3_cta{pid}",
                fn=make_moe_stg3(),
                initial_grants=[PermGrant("out", os_i, oe_i, Fraction(1, 1), PermMode.WRITE)],
                takes={
                    "moe_barrier_1": [
                        PermGrant("ws_z", 0, topk * inter, Fraction(1, num_ctas), PermMode.READ),
                        PermGrant("ws_router_logits", 0, num_experts, Fraction(1, num_ctas), PermMode.READ),
                        PermGrant("ws_sh_inter", 0, inter, Fraction(1, num_ctas), PermMode.READ),
                        PermGrant("ws_sh_scale", 0, 1, Fraction(1, num_ctas), PermMode.READ),
                    ]
                },
            )
        )

    def ref_fn(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        xv = d["x"]
        wr = d["w_router"].reshape(num_experts, hidden)
        logits = wr @ xv
        probs = np.exp(logits - np.max(logits))
        probs = probs / np.sum(probs)
        order = sorted(range(num_experts), key=lambda idx: (-probs[idx], idx))[:topk]
        tw = np.array([probs[idx] for idx in order])
        tw = tw / np.sum(tw)
        w13 = d["w13"].reshape(num_experts, 2 * inter, hidden)
        w2 = d["w2"].reshape(num_experts, hidden, inter)
        routed = np.zeros(hidden, dtype=np.float64)
        for slot, exp in enumerate(order):
            u = w13[exp, :inter] @ xv
            g = w13[exp, inter:] @ xv
            sw = (g / (1.0 + np.exp(-g))) * u
            routed += tw[slot] * (w2[exp] @ sw)
        w_sh_gu = d["w_sh_gate_up"].reshape(2 * inter, hidden)
        sh_g = w_sh_gu[:inter] @ xv
        sh_u = w_sh_gu[inter:] @ xv
        sh_inter = (sh_g / (1.0 + np.exp(-sh_g))) * sh_u
        sh_out = d["w_sh_down"].reshape(hidden, inter) @ sh_inter
        sh_gate = 1.0 / (1.0 + np.exp(-float(d["w_sh_scalar"] @ xv)))
        return {"out": routed + sh_gate * sh_out}

    return verify_megakernel(
        kernel_name="sm120_qwen4_megamoe_kernel",
        buffers=buffers,
        initial_data=initial_data,
        links=links,
        tasks=tasks,
        output_buffers=["out"],
        reference_fn=ref_fn,
    )


def verify_sm120_hc_overlap_decomposition(
    *, num_ctas: int = 8, hc: int = 4, hs: int = 16, lowrank: int = 16, seed: int = 2027
) -> VerificationReport:
    """Verify `sm120_hc_combine_norm_mix_overlap_kernel`, where all CTAs prefetch immutable
    `w_down` tiles prior to `hc_barrier_0` and `w_up` tiles prior to `hc_barrier_1` while
    strictly respecting `take`/`give` boundaries on mutable `next_normed_out` and `ws_act`."""
    if num_ctas < hc or lowrank % num_ctas != 0 or hs % num_ctas != 0:
        raise ValueError("Scaled HC overlap dimensions must divide cleanly across num_ctas >= hc.")
    k_dim = hc * hs
    eps = 1e-6
    rng = np.random.default_rng(seed)
    initial_data = {
        "block_out": rng.standard_normal(hs) * 0.3,
        "residual": rng.standard_normal(k_dim) * 0.3,
        "normed_res": rng.standard_normal(k_dim) * 0.3,
        "w_inject": (rng.standard_normal((hc, k_dim)) * 0.1).reshape(-1),
        "w_next_norm": rng.standard_normal(k_dim) * 0.1,
        "w_down": (rng.standard_normal((lowrank, k_dim)) * 0.1).reshape(-1),
        "w_up": (rng.standard_normal((k_dim, lowrank)) * 0.1).reshape(-1),
        "combined_out": np.zeros(k_dim),
        "next_normed_out": np.zeros(k_dim),
        "ws_act": np.zeros(lowrank),
        "next_mixed_out": np.zeros(hs),
    }
    buffers = [
        BufferSpec("block_out", hs, immutable=True),
        BufferSpec("residual", k_dim, immutable=True),
        BufferSpec("normed_res", k_dim, immutable=True),
        BufferSpec("w_inject", hc * k_dim, immutable=True),
        BufferSpec("w_next_norm", k_dim, immutable=True),
        BufferSpec("w_down", lowrank * k_dim, immutable=True),
        BufferSpec("w_up", k_dim * lowrank, immutable=True),
        BufferSpec("combined_out", k_dim, immutable=False),
        BufferSpec("next_normed_out", k_dim, immutable=False),
        BufferSpec("ws_act", lowrank, immutable=False),
        BufferSpec("next_mixed_out", hs, immutable=False),
    ]
    links = [
        LinkSpec("hc_ov_barrier_0", LinkContractKind.GRID_BARRIER, num_ctas, num_ctas, epoch_monotonic=True),
        LinkSpec("hc_ov_barrier_1", LinkContractKind.GRID_BARRIER, num_ctas, num_ctas, epoch_monotonic=True),
    ]
    tasks: list[TaskSpec] = []
    lr_chunk = lowrank // num_ctas
    hs_chunk = hs // num_ctas

    for pid in range(num_ctas):
        ls, le = pid * lr_chunk, (pid + 1) * lr_chunk
        init_g: list[PermGrant] = []
        give_g: list[PermGrant] = []
        if pid < hc:
            bs, be = pid * hs, (pid + 1) * hs
            init_g.extend(
                [
                    PermGrant("combined_out", bs, be, Fraction(1, 1), PermMode.WRITE),
                    PermGrant("next_normed_out", bs, be, Fraction(1, 1), PermMode.WRITE),
                ]
            )
            give_g.append(PermGrant("next_normed_out", bs, be, Fraction(1, 1), PermMode.WRITE))

        def make_stg1(c=pid, r_start=ls, r_end=le):
            def fn(ctx: TaskExecutionContext) -> None:
                # Pre-barrier immutable weight prefetch of w_down (safe before take!)
                for r in range(r_start, r_end):
                    for idx in range(k_dim):
                        _ = ctx.read("w_down", r * k_dim + idx)
                if c < hc:
                    dot = sum(ctx.read("normed_res", idx) * ctx.read("w_inject", c * k_dim + idx) for idx in range(k_dim))
                    gate = 2.0 * _sigmoid_scalar(dot / hc)
                    comb_vals = []
                    sq = 0.0
                    for i in range(hs):
                        val = ctx.read("residual", c * hs + i) + gate * ctx.read("block_out", i)
                        ctx.write("combined_out", c * hs + i, val)
                        comb_vals.append(val)
                        sq += val * val
                    inv_rms = 1.0 / math.sqrt(sq / hs + eps)
                    for i in range(hs):
                        wn = ctx.read("w_next_norm", c * hs + i)
                        ctx.write("next_normed_out", c * hs + i, comb_vals[i] * inv_rms * (1.0 + wn))
                ctx.give("hc_ov_barrier_0")

            return fn

        tasks.append(
            TaskSpec(f"hc_ov_stg1_cta{pid}", make_stg1(), initial_grants=init_g, gives={"hc_ov_barrier_0": give_g})
        )

    for pid in range(num_ctas):
        ls, le = pid * lr_chunk, (pid + 1) * lr_chunk
        js, je = pid * hs_chunk, (pid + 1) * hs_chunk

        def make_stg2(r_start=ls, r_end=le, j_start=js, j_end=je):
            def fn(ctx: TaskExecutionContext) -> None:
                ctx.take("hc_ov_barrier_0")
                for r in range(r_start, r_end):
                    acc = sum(ctx.read("next_normed_out", idx) * ctx.read("w_down", r * k_dim + idx) for idx in range(k_dim))
                    ctx.write("ws_act", r, _silu_scalar(acc / hc))
                # Pre-barrier immutable weight prefetch of w_up prior to hc_ov_barrier_1
                for j in range(j_start, j_end):
                    for c in range(hc):
                        urow = c * hs + j
                        for r in range(lowrank):
                            _ = ctx.read("w_up", urow * lowrank + r)
                ctx.give("hc_ov_barrier_1")

            return fn

        tasks.append(
            TaskSpec(
                f"hc_ov_stg2_cta{pid}",
                make_stg2(),
                initial_grants=[PermGrant("ws_act", ls, le, Fraction(1, 1), PermMode.WRITE)],
                takes={"hc_ov_barrier_0": [PermGrant("next_normed_out", 0, k_dim, Fraction(1, num_ctas), PermMode.READ)]},
                gives={
                    "hc_ov_barrier_1": [
                        PermGrant("ws_act", ls, le, Fraction(1, 1), PermMode.WRITE),
                        PermGrant("next_normed_out", 0, k_dim, Fraction(1, num_ctas), PermMode.READ),
                    ]
                },
            )
        )

    for pid in range(num_ctas):
        js, je = pid * hs_chunk, (pid + 1) * hs_chunk

        def make_stg3(j_start=js, j_end=je):
            def fn(ctx: TaskExecutionContext) -> None:
                ctx.take("hc_ov_barrier_1")
                for j in range(j_start, j_end):
                    bsum = 0.0
                    for c in range(hc):
                        urow = c * hs + j
                        udot = sum(ctx.read("ws_act", r) * ctx.read("w_up", urow * lowrank + r) for r in range(lowrank))
                        bsum += _sigmoid_scalar(udot) * ctx.read("next_normed_out", urow)
                    ctx.write("next_mixed_out", j, bsum / hc)

            return fn

        tasks.append(
            TaskSpec(
                f"hc_ov_stg3_cta{pid}",
                make_stg3(),
                initial_grants=[PermGrant("next_mixed_out", js, je, Fraction(1, 1), PermMode.WRITE)],
                takes={
                    "hc_ov_barrier_1": [
                        PermGrant("ws_act", 0, lowrank, Fraction(1, num_ctas), PermMode.READ),
                        PermGrant("next_normed_out", 0, k_dim, Fraction(1, num_ctas), PermMode.READ),
                    ]
                },
            )
        )

    def ref_fn(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        wi = d["w_inject"].reshape(hc, k_dim)
        gates = 2.0 / (1.0 + np.exp(-(wi @ d["normed_res"]) / hc))
        comb = d["residual"].reshape(hc, hs) + gates[:, None] * d["block_out"][None, :]
        var = np.mean(comb * comb, axis=-1, keepdims=True)
        normed = (comb / np.sqrt(var + eps)).reshape(-1) * (1.0 + d["w_next_norm"])
        wd = d["w_down"].reshape(lowrank, k_dim)
        wu = d["w_up"].reshape(k_dim, lowrank)
        h = wd @ normed / hc
        act = h / (1.0 + np.exp(-h))
        ug = 1.0 / (1.0 + np.exp(-(wu @ act))).reshape(hc, hs)
        mixed = np.mean(ug * normed.reshape(hc, hs), axis=0)
        return {"combined_out": comb.reshape(-1), "next_normed_out": normed, "next_mixed_out": mixed}

    return verify_megakernel(
        kernel_name="sm120_hc_combine_norm_mix_overlap_kernel",
        buffers=buffers,
        initial_data=initial_data,
        links=links,
        tasks=tasks,
        output_buffers=["combined_out", "next_normed_out", "next_mixed_out"],
        reference_fn=ref_fn,
    )


def verify_sm120_qwen4_megamoe_asymmetric_decomposition(
    *,
    route_ctas: int = 8,
    shared_ctas: int = 2,
    num_experts: int = 16,
    topk: int = 4,
    hidden: int = 16,
    inter: int = 16,
    seed: int = 2027,
) -> VerificationReport:
    """Verify the 152-CTA (128 route + 24 dedicated shared-expert) asymmetric producer-consumer
    `sm120_qwen4_megamoe_asymmetric_kernel` using a sub-grid `GRID_BARRIER` (quorum `route_ctas`)
    and an asymmetric `SPLIT_JOIN` barrier (`route_ctas + shared_ctas` givers -> `route_ctas` takers)."""
    if (
        route_ctas < 4
        or shared_ctas < 1
        or num_experts % (route_ctas // 2) != 0
        or (topk * inter) % route_ctas != 0
        or hidden % route_ctas != 0
        or inter % 4 != 0
    ):
        raise ValueError("Invalid scaled dimensions for asymmetric MegaMoE verification.")
    total_ctas = route_ctas + shared_ctas
    sh_split = inter // 4  # First 25% of shared_inter computed by route_ctas[half:]; 75% by dedicated shared_ctas!
    if sh_split % (route_ctas // 2) != 0 or (inter - sh_split) % shared_ctas != 0:
        raise ValueError("Shared intermediate split must partition cleanly across route_ctas/2 and shared_ctas.")

    rng = np.random.default_rng(seed)
    initial_data = {
        "x": rng.standard_normal(hidden) * 0.4,
        "w_router": (rng.standard_normal((num_experts, hidden)) * 0.1).reshape(-1),
        "w_sh_gate_up": (rng.standard_normal((2 * inter, hidden)) * 0.1).reshape(-1),
        "w_sh_down": (rng.standard_normal((hidden, inter)) * 0.1).reshape(-1),
        "w_sh_scalar": rng.standard_normal(hidden) * 0.1,
        "w13": (rng.standard_normal((num_experts, 2 * inter, hidden)) * 0.1).reshape(-1),
        "w2": (rng.standard_normal((num_experts, hidden, inter)) * 0.1).reshape(-1),
        "ws_router_logits": np.zeros(num_experts),
        "ws_sh_inter": np.zeros(inter),
        "ws_sh_scale": np.zeros(1),
        "ws_xq": np.zeros(hidden),
        "ws_z": np.zeros(topk * inter),
        "out": np.zeros(hidden),
    }
    buffers = [
        BufferSpec("x", hidden, immutable=True),
        BufferSpec("w_router", num_experts * hidden, immutable=True),
        BufferSpec("w_sh_gate_up", 2 * inter * hidden, immutable=True),
        BufferSpec("w_sh_down", hidden * inter, immutable=True),
        BufferSpec("w_sh_scalar", hidden, immutable=True),
        BufferSpec("w13", num_experts * 2 * inter * hidden, immutable=True),
        BufferSpec("w2", num_experts * hidden * inter, immutable=True),
        BufferSpec("ws_router_logits", num_experts, immutable=False),
        BufferSpec("ws_sh_inter", inter, immutable=False),
        BufferSpec("ws_sh_scale", 1, immutable=False),
        BufferSpec("ws_xq", hidden, immutable=False),
        BufferSpec("ws_z", topk * inter, immutable=False),
        BufferSpec("out", hidden, immutable=False),
    ]
    links = [
        LinkSpec("moe_asym_route_bar0", LinkContractKind.GRID_BARRIER, route_ctas, route_ctas, epoch_monotonic=True),
        LinkSpec("moe_asym_join_bar1", LinkContractKind.SPLIT_JOIN, total_ctas, route_ctas, epoch_monotonic=True),
    ]
    tasks: list[TaskSpec] = []
    half_r = route_ctas // 2
    exp_per_rcta = num_experts // half_r
    early_sh_chunk = sh_split // half_r
    ded_sh_chunk = (inter - sh_split) // shared_ctas

    # Task Group B (Dedicated Shared-Expert CTAs): bypass `moe_asym_route_bar0`, produce
    # `ws_sh_inter[sh_split:inter]` + `ws_sh_scale[0]` concurrently with FC1, give to `moe_asym_join_bar1` and exit!
    for s_idx in range(shared_ctas):
        ss = sh_split + s_idx * ded_sh_chunk
        se = ss + ded_sh_chunk
        init_g = [PermGrant("ws_sh_inter", ss, se, Fraction(1, 1), PermMode.WRITE)]
        give_g = [PermGrant("ws_sh_inter", ss, se, Fraction(1, 1), PermMode.WRITE)]
        if s_idx == shared_ctas - 1:
            init_g.append(PermGrant("ws_sh_scale", 0, 1, Fraction(1, 1), PermMode.WRITE))
            give_g.append(PermGrant("ws_sh_scale", 0, 1, Fraction(1, 1), PermMode.WRITE))

        def make_ded_sh(r_s=ss, r_e=se, is_last=(s_idx == shared_ctas - 1)):
            def fn(ctx: TaskExecutionContext) -> None:
                for row in range(r_s, r_e):
                    g_acc = sum(ctx.read("x", k) * ctx.read("w_sh_gate_up", row * hidden + k) for k in range(hidden))
                    u_acc = sum(
                        ctx.read("x", k) * ctx.read("w_sh_gate_up", (inter + row) * hidden + k)
                        for k in range(hidden)
                    )
                    ctx.write("ws_sh_inter", row, _silu_scalar(g_acc) * u_acc)
                if is_last:
                    s_acc = sum(ctx.read("x", k) * ctx.read("w_sh_scalar", k) for k in range(hidden))
                    ctx.write("ws_sh_scale", 0, _sigmoid_scalar(s_acc))
                ctx.give("moe_asym_join_bar1")

            return fn

        tasks.append(
            TaskSpec(f"moe_asym_ded_sh_cta{route_ctas + s_idx}", make_ded_sh(), initial_grants=init_g, gives={"moe_asym_join_bar1": give_g})
        )

    # Task Group A Stage 1 (`0..route_ctas-1`): half compute router_logits, half compute `ws_sh_inter[0:sh_split]` + `ws_xq`.
    for pid in range(route_ctas):
        init_g = []
        give_g = []
        if pid < half_r:
            rs, re = pid * exp_per_rcta, (pid + 1) * exp_per_rcta
            init_g.append(PermGrant("ws_router_logits", rs, re, Fraction(1, 1), PermMode.WRITE))
            give_g.append(PermGrant("ws_router_logits", rs, re, Fraction(1, 1), PermMode.WRITE))
        else:
            lcta = pid - half_r
            ss, se = lcta * early_sh_chunk, (lcta + 1) * early_sh_chunk
            init_g.append(PermGrant("ws_sh_inter", ss, se, Fraction(1, 1), PermMode.WRITE))
            give_g.append(PermGrant("ws_sh_inter", ss, se, Fraction(1, 1), PermMode.WRITE))
            if pid == half_r:
                init_g.append(PermGrant("ws_xq", 0, hidden, Fraction(1, 1), PermMode.WRITE))
                give_g.append(PermGrant("ws_xq", 0, hidden, Fraction(1, 1), PermMode.WRITE))

        def make_r_stg1(p=pid):
            def fn(ctx: TaskExecutionContext) -> None:
                if p < half_r:
                    for e in range(p * exp_per_rcta, (p + 1) * exp_per_rcta):
                        r_acc = sum(ctx.read("x", k) * ctx.read("w_router", e * hidden + k) for k in range(hidden))
                        ctx.write("ws_router_logits", e, r_acc)
                else:
                    lc = p - half_r
                    for row in range(lc * early_sh_chunk, (lc + 1) * early_sh_chunk):
                        g_acc = sum(ctx.read("x", k) * ctx.read("w_sh_gate_up", row * hidden + k) for k in range(hidden))
                        u_acc = sum(
                            ctx.read("x", k) * ctx.read("w_sh_gate_up", (inter + row) * hidden + k)
                            for k in range(hidden)
                        )
                        ctx.write("ws_sh_inter", row, _silu_scalar(g_acc) * u_acc)
                    if p == half_r:
                        for k in range(hidden):
                            ctx.write("ws_xq", k, ctx.read("x", k))
                ctx.give("moe_asym_route_bar0")

            return fn

        tasks.append(TaskSpec(f"moe_asym_stg1_cta{pid}", make_r_stg1(), initial_grants=init_g, gives={"moe_asym_route_bar0": give_g}))

    # Task Group A Stage 2 (`0..route_ctas-1`): Top-K + FC1 -> give to `moe_asym_join_bar1`.
    z_chunk = (topk * inter) // route_ctas
    for pid in range(route_ctas):
        zs, ze = pid * z_chunk, (pid + 1) * z_chunk

        def make_r_stg2(z_start=zs, z_end=ze):
            def fn(ctx: TaskExecutionContext) -> None:
                ctx.take("moe_asym_route_bar0")
                logits = [ctx.read("ws_router_logits", e) for e in range(num_experts)]
                order = sorted(range(num_experts), key=lambda idx: (-logits[idx], idx))[:topk]
                for flat_idx in range(z_start, z_end):
                    slot, row = flat_idx // inter, flat_idx % inter
                    exp = order[slot]
                    base = exp * (2 * inter * hidden)
                    u_acc = sum(ctx.read("ws_xq", k) * ctx.read("w13", base + row * hidden + k) for k in range(hidden))
                    g_acc = sum(ctx.read("ws_xq", k) * ctx.read("w13", base + (inter + row) * hidden + k) for k in range(hidden))
                    ctx.write("ws_z", flat_idx, _silu_scalar(g_acc) * u_acc)
                ctx.give("moe_asym_join_bar1")

            return fn

        tasks.append(
            TaskSpec(
                f"moe_asym_stg2_cta{pid}",
                make_r_stg2(),
                initial_grants=[PermGrant("ws_z", zs, ze, Fraction(1, 1), PermMode.WRITE)],
                takes={
                    "moe_asym_route_bar0": [
                        PermGrant("ws_router_logits", 0, num_experts, Fraction(1, route_ctas), PermMode.READ),
                        PermGrant("ws_xq", 0, hidden, Fraction(1, route_ctas), PermMode.READ),
                        PermGrant("ws_sh_inter", 0, sh_split, Fraction(1, route_ctas), PermMode.READ),
                    ]
                },
                gives={
                    "moe_asym_join_bar1": [
                        PermGrant("ws_z", zs, ze, Fraction(1, 1), PermMode.WRITE),
                        PermGrant("ws_router_logits", 0, num_experts, Fraction(1, route_ctas), PermMode.READ),
                        PermGrant("ws_sh_inter", 0, sh_split, Fraction(1, route_ctas), PermMode.READ),
                    ]
                },
            )
        )

    # Task Group A Stage 3 (`0..route_ctas-1`): take joined permissions from `moe_asym_join_bar1`, prefetch w_sh_down, FC2 + shared add!
    out_chunk = hidden // route_ctas
    for pid in range(route_ctas):
        os_i, oe_i = pid * out_chunk, (pid + 1) * out_chunk

        def make_r_stg3(o_start=os_i, o_end=oe_i):
            def fn(ctx: TaskExecutionContext) -> None:
                ctx.take("moe_asym_join_bar1")
                logits = [ctx.read("ws_router_logits", e) for e in range(num_experts)]
                mval = max(logits)
                probs = [math.exp(v - mval) for v in logits]
                psum = sum(probs)
                probs = [v / psum for v in probs]
                order = sorted(range(num_experts), key=lambda idx: (-logits[idx], idx))[:topk]
                tw = [probs[idx] for idx in order]
                tw_sum = sum(tw)
                tw = [w / tw_sum for w in tw]
                sh_scale = ctx.read("ws_sh_scale", 0)
                for col in range(o_start, o_end):
                    # Prefetched w_sh_down + FC2 + sequential k_idx=0..topk-1 reduction
                    sh_down = sum(ctx.read("ws_sh_inter", r) * ctx.read("w_sh_down", col * inter + r) for r in range(inter))
                    routed_val = 0.0
                    for slot, exp in enumerate(order):
                        w2_base = exp * (hidden * inter) + col * inter
                        fc2 = sum(ctx.read("ws_z", slot * inter + r) * ctx.read("w2", w2_base + r) for r in range(inter))
                        routed_val += tw[slot] * fc2
                    ctx.write("out", col, routed_val + sh_scale * sh_down)

            return fn

        tasks.append(
            TaskSpec(
                f"moe_asym_stg3_cta{pid}",
                make_r_stg3(),
                initial_grants=[PermGrant("out", os_i, oe_i, Fraction(1, 1), PermMode.WRITE)],
                takes={
                    "moe_asym_join_bar1": [
                        PermGrant("ws_z", 0, topk * inter, Fraction(1, route_ctas), PermMode.READ),
                        PermGrant("ws_router_logits", 0, num_experts, Fraction(1, route_ctas), PermMode.READ),
                        PermGrant("ws_sh_inter", 0, inter, Fraction(1, route_ctas), PermMode.READ),
                        PermGrant("ws_sh_scale", 0, 1, Fraction(1, route_ctas), PermMode.READ),
                    ]
                },
            )
        )

    def ref_fn(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        xv = d["x"]
        wr = d["w_router"].reshape(num_experts, hidden)
        logits = wr @ xv
        probs = np.exp(logits - np.max(logits))
        probs = probs / np.sum(probs)
        order = sorted(range(num_experts), key=lambda idx: (-logits[idx], idx))[:topk]
        tw = np.array([probs[idx] for idx in order])
        tw = tw / np.sum(tw)
        w13 = d["w13"].reshape(num_experts, 2 * inter, hidden)
        w2 = d["w2"].reshape(num_experts, hidden, inter)
        routed = np.zeros(hidden, dtype=np.float64)
        for slot, exp in enumerate(order):
            u = w13[exp, :inter] @ xv
            g = w13[exp, inter:] @ xv
            sw = (g / (1.0 + np.exp(-g))) * u
            routed += tw[slot] * (w2[exp] @ sw)
        w_sh_gu = d["w_sh_gate_up"].reshape(2 * inter, hidden)
        sh_g = w_sh_gu[:inter] @ xv
        sh_u = w_sh_gu[inter:] @ xv
        sh_inter = (sh_g / (1.0 + np.exp(-sh_g))) * sh_u
        sh_out = d["w_sh_down"].reshape(hidden, inter) @ sh_inter
        sh_gate = 1.0 / (1.0 + np.exp(-float(d["w_sh_scalar"] @ xv)))
        return {"out": routed + sh_gate * sh_out}

    return verify_megakernel(
        kernel_name="sm120_qwen4_megamoe_asymmetric_kernel",
        buffers=buffers,
        initial_data=initial_data,
        links=links,
        tasks=tasks,
        output_buffers=["out"],
        reference_fn=ref_fn,
    )


def verify_sm120_gated_outproj_decomposition(
    *, num_warps: int = 8, num_heads: int = 4, head_dim: int = 8, out_dim: int = 16, seed: int = 2027
) -> VerificationReport:
    """Verify intra-CTA shared-memory `RMSNormGated` -> `SPLIT_JOIN` barrier -> coalesced
    `out_proj` GEMV decomposition of `sm120_gated_outproj_k4096_kernel`."""
    k_dim = num_heads * head_dim
    if num_warps < num_heads or out_dim % num_warps != 0:
        raise ValueError("Scaled GatedOutProj dimensions must divide cleanly across num_warps.")
    eps = 1e-6
    rng = np.random.default_rng(seed)
    initial_data = {
        "x": rng.standard_normal(k_dim) * 0.4,
        "gate": rng.standard_normal(k_dim) * 0.4,
        "norm_w": rng.standard_normal(head_dim) * 0.2 + 1.0,
        "w_out": (rng.standard_normal((out_dim, k_dim)) * 0.1).reshape(-1),
        "smem_y": np.zeros(k_dim),
        "out": np.zeros(out_dim),
    }
    buffers = [
        BufferSpec("x", k_dim, immutable=True),
        BufferSpec("gate", k_dim, immutable=True),
        BufferSpec("norm_w", head_dim, immutable=True),
        BufferSpec("w_out", out_dim * k_dim, immutable=True),
        BufferSpec("smem_y", k_dim, immutable=False),
        BufferSpec("out", out_dim, immutable=False),
    ]
    links = [LinkSpec("cta_smem_sync", LinkContractKind.SPLIT_JOIN, num_heads, num_warps, epoch_monotonic=True)]
    tasks: list[TaskSpec] = []

    for h in range(num_heads):
        hs_i, he_i = h * head_dim, (h + 1) * head_dim

        def make_norm(h_idx=h, s_i=hs_i, e_i=he_i):
            def fn(ctx: TaskExecutionContext) -> None:
                sq = sum(ctx.read("x", i) ** 2 for i in range(s_i, e_i))
                rstd = 1.0 / math.sqrt(sq / head_dim + eps)
                for col in range(head_dim):
                    idx = s_i + col
                    val = ctx.read("x", idx) * rstd * ctx.read("norm_w", col) * _sigmoid_scalar(ctx.read("gate", idx))
                    ctx.write("smem_y", idx, val)
                ctx.give("cta_smem_sync")

            return fn

        tasks.append(
            TaskSpec(
                f"gdn_norm_head{h}",
                make_norm(),
                initial_grants=[PermGrant("smem_y", hs_i, he_i, Fraction(1, 1), PermMode.WRITE)],
                gives={"cta_smem_sync": [PermGrant("smem_y", hs_i, he_i, Fraction(1, 1), PermMode.WRITE)]},
            )
        )

    rows_per_warp = out_dim // num_warps
    for w_idx in range(num_warps):
        rs, re = w_idx * rows_per_warp, (w_idx + 1) * rows_per_warp

        def make_proj(r_s=rs, r_e=re):
            def fn(ctx: TaskExecutionContext) -> None:
                ctx.take("cta_smem_sync")
                for row in range(r_s, r_e):
                    acc = sum(ctx.read("smem_y", k) * ctx.read("w_out", row * k_dim + k) for k in range(k_dim))
                    ctx.write("out", row, acc)

            return fn

        tasks.append(
            TaskSpec(
                f"outproj_warp{w_idx}",
                make_proj(),
                initial_grants=[PermGrant("out", rs, re, Fraction(1, 1), PermMode.WRITE)],
                takes={"cta_smem_sync": [PermGrant("smem_y", 0, k_dim, Fraction(1, num_warps), PermMode.READ)]},
            )
        )

    def ref_fn(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        xh = d["x"].reshape(num_heads, head_dim)
        gh = d["gate"].reshape(num_heads, head_dim)
        rstd = 1.0 / np.sqrt(np.mean(xh * xh, axis=-1, keepdims=True) + eps)
        yh = (xh * rstd * d["norm_w"][None, :]) * (1.0 / (1.0 + np.exp(-gh)))
        return {"out": d["w_out"].reshape(out_dim, k_dim) @ yh.reshape(-1)}

    return verify_megakernel(
        kernel_name="sm120_gated_outproj_k4096_kernel",
        buffers=buffers,
        initial_data=initial_data,
        links=links,
        tasks=tasks,
        output_buffers=["out"],
        reference_fn=ref_fn,
    )


def verify_sm120_hc_2bar_decomposition(
    *, num_ctas: int = 8, hc: int = 4, hs: int = 16, lowrank: int = 16, seed: int = 2027
) -> VerificationReport:
    """Verify 2-barrier `sm120_hc_2bar_kernel` where CTAs `0..hc-1` compute Stage 1
    (`w_inject` MLP=4 + `combine` + `grouped_gemma_rmsnorm`) in a single barrier-free pass
    without `ws_gate_partials`, transferring `next_normed_out` across `SPLIT_JOIN` `hc_2bar_0`
    (`hc` producers -> `num_ctas` consumers), followed by `GRID_BARRIER` `hc_2bar_1`."""
    if num_ctas < hc or lowrank % num_ctas != 0 or hs % num_ctas != 0:
        raise ValueError("Scaled HC 2-barrier dimensions must divide cleanly across num_ctas >= hc.")
    k_dim = hc * hs
    eps = 1e-6
    rng = np.random.default_rng(seed)
    initial_data = {
        "block_out": rng.standard_normal(hs) * 0.3,
        "residual": rng.standard_normal(k_dim) * 0.3,
        "normed_res": rng.standard_normal(k_dim) * 0.3,
        "w_inject": (rng.standard_normal((hc, k_dim)) * 0.1).reshape(-1),
        "w_next_norm": rng.standard_normal(k_dim) * 0.1,
        "w_down": (rng.standard_normal((lowrank, k_dim)) * 0.1).reshape(-1),
        "w_up": (rng.standard_normal((k_dim, lowrank)) * 0.1).reshape(-1),
        "combined_out": np.zeros(k_dim),
        "next_normed_out": np.zeros(k_dim),
        "ws_act": np.zeros(lowrank),
        "next_mixed_out": np.zeros(hs),
    }
    buffers = [
        BufferSpec("block_out", hs, immutable=True),
        BufferSpec("residual", k_dim, immutable=True),
        BufferSpec("normed_res", k_dim, immutable=True),
        BufferSpec("w_inject", hc * k_dim, immutable=True),
        BufferSpec("w_next_norm", k_dim, immutable=True),
        BufferSpec("w_down", lowrank * k_dim, immutable=True),
        BufferSpec("w_up", k_dim * lowrank, immutable=True),
        BufferSpec("combined_out", k_dim, immutable=False),
        BufferSpec("next_normed_out", k_dim, immutable=False),
        BufferSpec("ws_act", lowrank, immutable=False),
        BufferSpec("next_mixed_out", hs, immutable=False),
    ]
    links = [
        LinkSpec("hc_2bar_0", LinkContractKind.SPLIT_JOIN, hc, num_ctas, epoch_monotonic=True),
        LinkSpec("hc_2bar_1", LinkContractKind.GRID_BARRIER, num_ctas, num_ctas, epoch_monotonic=True),
    ]
    tasks: list[TaskSpec] = []
    lr_chunk = lowrank // num_ctas
    hs_chunk = hs // num_ctas

    for c in range(hc):
        bs, be = c * hs, (c + 1) * hs

        def make_stg1(branch=c):
            def fn(ctx: TaskExecutionContext) -> None:
                dot = sum(
                    ctx.read("normed_res", idx) * ctx.read("w_inject", branch * k_dim + idx)
                    for idx in range(k_dim)
                )
                gate = 2.0 * _sigmoid_scalar(dot / hc)
                comb_vals = []
                sq = 0.0
                for i in range(hs):
                    val = ctx.read("residual", branch * hs + i) + gate * ctx.read("block_out", i)
                    ctx.write("combined_out", branch * hs + i, val)
                    comb_vals.append(val)
                    sq += val * val
                inv_rms = 1.0 / math.sqrt(sq / hs + eps)
                for i in range(hs):
                    wn = ctx.read("w_next_norm", branch * hs + i)
                    ctx.write("next_normed_out", branch * hs + i, comb_vals[i] * inv_rms * (1.0 + wn))
                ctx.give("hc_2bar_0")

            return fn

        tasks.append(
            TaskSpec(
                f"hc_2bar_stg1_cta{c}",
                make_stg1(),
                initial_grants=[
                    PermGrant("combined_out", bs, be, Fraction(1, 1), PermMode.WRITE),
                    PermGrant("next_normed_out", bs, be, Fraction(1, 1), PermMode.WRITE),
                ],
                gives={"hc_2bar_0": [PermGrant("next_normed_out", bs, be, Fraction(1, 1), PermMode.WRITE)]},
            )
        )

    for pid in range(num_ctas):
        ls, le = pid * lr_chunk, (pid + 1) * lr_chunk

        def make_stg2(r_s=ls, r_e=le):
            def fn(ctx: TaskExecutionContext) -> None:
                ctx.take("hc_2bar_0")
                for r in range(r_s, r_e):
                    acc = sum(ctx.read("next_normed_out", idx) * ctx.read("w_down", r * k_dim + idx) for idx in range(k_dim))
                    ctx.write("ws_act", r, _silu_scalar(acc / hc))
                ctx.give("hc_2bar_1")

            return fn

        tasks.append(
            TaskSpec(
                f"hc_2bar_stg2_cta{pid}",
                make_stg2(),
                initial_grants=[PermGrant("ws_act", ls, le, Fraction(1, 1), PermMode.WRITE)],
                takes={"hc_2bar_0": [PermGrant("next_normed_out", 0, k_dim, Fraction(1, num_ctas), PermMode.READ)]},
                gives={
                    "hc_2bar_1": [
                        PermGrant("ws_act", ls, le, Fraction(1, 1), PermMode.WRITE),
                        PermGrant("next_normed_out", 0, k_dim, Fraction(1, num_ctas), PermMode.READ),
                    ]
                },
            )
        )

    for pid in range(num_ctas):
        js, je = pid * hs_chunk, (pid + 1) * hs_chunk

        def make_stg3(j_s=js, j_e=je):
            def fn(ctx: TaskExecutionContext) -> None:
                ctx.take("hc_2bar_1")
                for j in range(j_s, j_e):
                    bsum = 0.0
                    for c in range(hc):
                        urow = c * hs + j
                        udot = sum(ctx.read("ws_act", r) * ctx.read("w_up", urow * lowrank + r) for r in range(lowrank))
                        bsum += _sigmoid_scalar(udot) * ctx.read("next_normed_out", urow)
                    ctx.write("next_mixed_out", j, bsum / hc)

            return fn

        tasks.append(
            TaskSpec(
                f"hc_2bar_stg3_cta{pid}",
                make_stg3(),
                initial_grants=[PermGrant("next_mixed_out", js, je, Fraction(1, 1), PermMode.WRITE)],
                takes={
                    "hc_2bar_1": [
                        PermGrant("ws_act", 0, lowrank, Fraction(1, num_ctas), PermMode.READ),
                        PermGrant("next_normed_out", 0, k_dim, Fraction(1, num_ctas), PermMode.READ),
                    ]
                },
            )
        )

    def ref_fn(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        wi = d["w_inject"].reshape(hc, k_dim)
        gates = 2.0 / (1.0 + np.exp(-(wi @ d["normed_res"]) / hc))
        comb = d["residual"].reshape(hc, hs) + gates[:, None] * d["block_out"][None, :]
        var = np.mean(comb * comb, axis=-1, keepdims=True)
        normed = (comb / np.sqrt(var + eps)).reshape(-1) * (1.0 + d["w_next_norm"])
        wd = d["w_down"].reshape(lowrank, k_dim)
        wu = d["w_up"].reshape(k_dim, lowrank)
        h = wd @ normed / hc
        act = h / (1.0 + np.exp(-h))
        ug = 1.0 / (1.0 + np.exp(-(wu @ act))).reshape(hc, hs)
        mixed = np.mean(ug * normed.reshape(hc, hs), axis=0)
        return {"combined_out": comb.reshape(-1), "next_normed_out": normed, "next_mixed_out": mixed}

    return verify_megakernel(
        kernel_name="sm120_hc_2bar_kernel",
        buffers=buffers,
        initial_data=initial_data,
        links=links,
        tasks=tasks,
        output_buffers=["combined_out", "next_normed_out", "next_mixed_out"],
        reference_fn=ref_fn,
    )

