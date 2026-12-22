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
from typing import Callable

import numpy as np
from pydantic import BaseModel, ConfigDict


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


class VerificationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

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


__all__ = [
    "BufferSpec",
    "LinkContractKind",
    "LinkSpec",
    "PermGrant",
    "PermMode",
    "TaskExecutionContext",
    "TaskSpec",
    "VerificationReport",
    "verify_megakernel",
]
