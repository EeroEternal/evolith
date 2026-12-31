"""Static architecture boundary tests for Evolith (Issue #60 AN-1a / AN-2a / AN-2b).

Enforces deterministic package-level dependency invariants across `src/evolith/`:
1. `[Evolith-Arch-01]` Zero package-level import cycles across `src/evolith/`.
2. `[Evolith-Arch-02]` Real-measurement / production packages (`core`, `hardware`,
   `model_families`, `lab`, `targets`, `workbench`, `xengine`) MUST NOT import
   synthetic-demo packages (`demo`, `cli_demo`).
3. `[Evolith-Arch-03]` `evolith.lab` MUST NOT import `evolith.targets`
   (unidirectional layering: `core -> {hardware, model_families} -> lab -> targets -> cli`).
4. `[Evolith-Arch-04]` Legacy top-level synthetic demo directories (`controller`,
   `planes`, `verifiers`) MUST remain consolidated under `src/evolith/demo/`.
5. `[Evolith-Arch-05]` `evolith.workbench` MUST NOT import `evolith.xengine`
   (shared patch-boundary & RPC contracts belong in `evolith.core` / `evolith.formal`).
"""

from __future__ import annotations

import ast
import re
import tokenize
from io import StringIO
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "evolith"

SYNTHETIC_DEMO_MODULES: frozenset[str] = frozenset({"demo", "cli_demo"})
FORBIDDEN_TOP_LEVEL_DEMO_DIRS: frozenset[str] = frozenset(
    {"controller", "planes", "verifiers"}
)
PRODUCTION_PACKAGES: frozenset[str] = frozenset(
    {"core", "formal", "hardware", "model_families", "lab", "targets", "workbench", "xengine"}
)


def _extract_evolith_imports(source: str, rel_path: str) -> list[tuple[int, str]]:
    tree = ast.parse(source, filename=rel_path)
    targets: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("evolith."):
            targets.append((node.lineno, node.module.split(".")[1]))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("evolith."):
                    targets.append((node.lineno, alias.name.split(".")[1]))
    return targets


def _package_name(rel_path: str) -> str:
    parts = Path(rel_path).parts
    if len(parts) > 1:
        return parts[0]
    return Path(rel_path).stem


def scan_package_boundaries(
    files: dict[str, str],
) -> list[str]:
    """Scan `{rel_path: source}` for architecture boundary violations."""
    violations: list[str] = []
    edges: set[tuple[str, str]] = set()

    for rel_path, source in sorted(files.items()):
        src_pkg = _package_name(rel_path)
        for lineno, dst_pkg in _extract_evolith_imports(source, rel_path):
            if dst_pkg == src_pkg:
                continue
            edges.add((src_pkg, dst_pkg))
            if src_pkg in PRODUCTION_PACKAGES and dst_pkg in SYNTHETIC_DEMO_MODULES:
                violations.append(
                    f"[Evolith-Arch-02] {rel_path}:{lineno}: production package `{src_pkg}` "
                    f"imports synthetic-demo module `evolith.{dst_pkg}` "
                    "| violates AGENTS.md separation of synthetic demos from real measurements "
                    "| Fix: move shared pure logic into `evolith.core` and import from `evolith.core`."
                )
            if src_pkg == "lab" and dst_pkg == "targets":
                violations.append(
                    f"[Evolith-Arch-03] {rel_path}:{lineno}: `evolith.lab` imports `evolith.targets` "
                    "| creates a bidirectional cycle with `evolith.targets -> evolith.lab` "
                    "| Fix: route target-level CLI commands through `evolith.cli_targets` or move shared types into `evolith.core`."
                )
            if src_pkg == "workbench" and dst_pkg == "xengine":
                violations.append(
                    f"[Evolith-Arch-05] {rel_path}:{lineno}: `evolith.workbench` imports `evolith.xengine` "
                    "| couples resident execution substrate back to outer-loop `xengine` coordinator "
                    "| Fix: move shared patch-safety or RPC contracts into `evolith.core` or `evolith.formal`."
                )

    # Detect any directed cycles among top-level packages/modules via DFS.
    adj: dict[str, list[str]] = {}
    for src, dst in sorted(edges):
        adj.setdefault(src, []).append(dst)

    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    reported_cycles: set[tuple[str, ...]] = set()

    def _dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in adj.get(node, ()):
            nxt_state = state.get(nxt, 0)
            if nxt_state == 1:
                idx = stack.index(nxt)
                cycle = tuple(stack[idx:])
                canonical = min(cycle[i:] + cycle[:i] for i in range(len(cycle)))
                if canonical not in reported_cycles:
                    reported_cycles.add(canonical)
                    cycle_str = " -> ".join([*cycle, nxt])
                    violations.append(
                        f"[Evolith-Arch-01] Package import cycle detected: {cycle_str} "
                        "| breaks unidirectional dependency topology and confuses agent edits "
                        "| Fix: extract shared contracts into `evolith.core` to restore a strict DAG."
                    )
            elif nxt_state == 0:
                _dfs(nxt)
        stack.pop()
        state[node] = 2

    for node in sorted(adj):
        if state.get(node, 0) == 0:
            _dfs(node)

    return violations


def test_evolith_package_boundaries_are_acyclic_and_isolated() -> None:
    stray_top_level = sorted(
        name for name in FORBIDDEN_TOP_LEVEL_DEMO_DIRS if (SRC_ROOT / name).exists()
    )
    if stray_top_level:
        pycache_only = [
            name
            for name in stray_top_level
            if not list((SRC_ROOT / name).rglob("*.py"))
        ]
        fix_hint = (
            f"remove stale `__pycache__`-only directories via `rm -rf "
            f"{' '.join(f'src/evolith/{n}' for n in pycache_only)}`"
            if pycache_only == stray_top_level
            else "move synthetic demo modules under `src/evolith/demo/`."
        )
        raise AssertionError(
            f"[Evolith-Arch-04] Top-level synthetic demo directories {stray_top_level} exist under {SRC_ROOT} "
            "| blurs boundary between real GPU measurement packages and pedagogical demos "
            f"| Fix: {fix_hint}"
        )
    files = {
        path.relative_to(SRC_ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(SRC_ROOT.rglob("*.py"))
    }
    assert files, f"No Python modules found under {SRC_ROOT}"
    violations = scan_package_boundaries(files)
    assert not violations, "Evolith architecture boundary violations:\n" + "\n".join(violations)


def test_architecture_boundary_scanner_catches_synthetic_violations() -> None:
    demo_leak = {
        "xengine/gates.py": "from evolith.demo.controller.engine import EvolithRSIEngine\n",
    }
    hits = scan_package_boundaries(demo_leak)
    assert any("[Evolith-Arch-02]" in h for h in hits)

    lab_cycle = {
        "lab/cli.py": "from evolith.targets import load_profile\n",
        "targets/export_nebula.py": "from evolith.lab.measurement import decide\n",
    }
    hits_cycle = scan_package_boundaries(lab_cycle)
    assert any("[Evolith-Arch-03]" in h for h in hits_cycle)
    assert any("[Evolith-Arch-01]" in h for h in hits_cycle)

    wb_reverse = {
        "workbench/worker_pool.py": "from evolith.xengine.redteam import scan_patch_boundaries\n",
    }
    hits_wb = scan_package_boundaries(wb_reverse)
    assert any("[Evolith-Arch-05]" in h for h in hits_wb)

    clean = {
        "core/occam.py": "def occams_razor_gate(): pass\n",
        "xengine/gates.py": "from evolith.core.occam import occams_razor_gate\n",
    }
    assert scan_package_boundaries(clean) == []


_APOLOGETIC_COMMENT_RE = re.compile(
    r"#\s*(?:hack|workaround|kludge|quick\s*fix|temporary\s+fix|band-?aid)\b",
    re.IGNORECASE,
)


def scan_apologetic_comments(source: str, rel_path: str) -> list[str]:
    """Reject apologetic workaround/hack comments that normalize technical debt for agents."""
    violations: list[str] = []
    for tok in tokenize.generate_tokens(StringIO(source).readline):
        if tok.type == tokenize.COMMENT and _APOLOGETIC_COMMENT_RE.search(tok.string):
            violations.append(
                f"[Evolith-Slop-01] {rel_path}:{tok.start[0]}: apologetic workaround comment `{tok.string.strip()}` "
                "| teaches future coding agents to imitate and multiply shortcuts "
                "| Fix: resolve the underlying design/API constraint or encode the invariant in a static check."
            )
    return violations


def test_evolith_has_zero_apologetic_workaround_comments() -> None:
    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT).as_posix()
        violations.extend(scan_apologetic_comments(path.read_text(encoding="utf-8"), rel))
    assert not violations, "Apologetic workaround comments found:\n" + "\n".join(violations)


def test_apologetic_comment_guard_catches_synthetic_slop() -> None:
    bad = "x = 1  # HACK: temporary workaround for broken shape\n"
    hits = scan_apologetic_comments(bad, "core/bad.py")
    assert len(hits) == 1 and "[Evolith-Slop-01]" in hits[0]

    good = 'msg = "# HACK inside string literal is data, not a comment"\n# Hardware invariant: 64B cacheline aligned\n'
    assert scan_apologetic_comments(good, "core/good.py") == []


_ESCAPE_HATCH_COMMENT_RE = re.compile(
    r"#\s*(?:noqa\b|type:\s*ignore\b|pylint:\s*disable\b)",
    re.IGNORECASE,
)

# Zero-budget ratchet for inline lint/type suppression directives (`noqa`, `type: ignore`, `pylint: disable`) in `src/evolith/`.
# All legacy escape hatches have been eliminated; any new escape hatch fails immediately.
LEGACY_ESCAPE_HATCH_BUDGET: dict[str, int] = {}


def scan_escape_hatch_budget(
    files: dict[str, str],
    budget: dict[str, int] | None = None,
) -> list[str]:
    allowed = LEGACY_ESCAPE_HATCH_BUDGET if budget is None else budget
    violations: list[str] = []
    observed: dict[str, list[int]] = {}
    for rel_path, source in sorted(files.items()):
        for tok in tokenize.generate_tokens(StringIO(source).readline):
            if tok.type == tokenize.COMMENT and _ESCAPE_HATCH_COMMENT_RE.search(tok.string):
                observed.setdefault(rel_path, []).append(tok.start[0])

    for rel_path, lines in sorted(observed.items()):
        cap = allowed.get(rel_path, 0)
        if len(lines) > cap:
            violations.append(
                f"[Evolith-Esc-01] {rel_path} has {len(lines)} `# noqa`/`# type: ignore` escape hatches "
                f"(lines {lines}, budget {cap}) | silences static/type checks instead of fixing types "
                "| Fix: use a typed Protocol/helper and remove the escape hatch."
            )
    for rel_path, cap in sorted(allowed.items()):
        actual = len(observed.get(rel_path, ()))
        if actual < cap:
            violations.append(
                f"[Evolith-Esc-01] {rel_path} has {actual} escape hatches, below legacy budget {cap} "
                "| ratchet must tighten monotonically "
                "| Fix: lower or remove the entry in LEGACY_ESCAPE_HATCH_BUDGET."
            )
    return violations


def test_evolith_escape_hatch_ratchet_is_monotonically_enforced() -> None:
    files = {
        path.relative_to(SRC_ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(SRC_ROOT.rglob("*.py"))
    }
    violations = scan_escape_hatch_budget(files)
    assert not violations, "Escape-hatch ratchet violations:\n" + "\n".join(violations)

    # Synthetic negative controls: new escape hatch blocked; stale budget flagged.
    assert any(
        "[Evolith-Esc-01]" in h
        for h in scan_escape_hatch_budget({"core/new.py": "x = 1  # type: ignore\n"}, budget={})
    )
    assert any(
        "below legacy budget" in h
        for h in scan_escape_hatch_budget({"core/clean.py": "x = 1\n"}, budget={"core/clean.py": 1})
    )


def test_repository_knowledge_packs_are_valid_sorted_and_privacy_clean() -> None:
    from evolith.core.knowledge import scan_privacy_leaks
    from evolith.core.knowledge_packs import (
        load_knowledge_pack_facts,
        load_knowledge_pack_guards,
        verify_repository_knowledge_packs,
    )

    repo_root = SRC_ROOT.parents[1]
    violations = verify_repository_knowledge_packs(repo_root)
    assert not violations, "Knowledge pack boundary/privacy violations:\n" + "\n".join(violations)

    sm120_facts = load_knowledge_pack_facts(repo_root, hardware_arch="sm120")
    sail_facts = load_knowledge_pack_facts(repo_root, hardware_arch="sail_ppu")
    ascend_facts = load_knowledge_pack_facts(repo_root, hardware_arch="ascend_910c")
    sm120_guards = load_knowledge_pack_guards(repo_root, hardware_arch="sm120")
    ascend_guards = load_knowledge_pack_guards(repo_root, hardware_arch="ascend_910c")
    assert len(sm120_facts) >= 18
    assert len(sail_facts) >= 3
    assert len(ascend_facts) >= 8
    assert len(sm120_guards) >= 4
    assert len(ascend_guards) >= 5

    # Synthetic negative controls for `[Evolith-Priv-01]`:
    ip_addr = ".".join(["10", "23", "51", "105"])
    assert any("[Evolith-Priv-01]" in v for v in scan_privacy_leaks(f"ssh {ip_addr}", "test"))
    assert any(
        "[Evolith-Priv-01]" in v
        for v in scan_privacy_leaks("error in /fast2/secret/run.py", "test")
    )
    assert scan_privacy_leaks("keep scan strictly inside `~/.cache/flashinfer`", "test") == []


def scan_dual_track_aliases(files: dict[str, str]) -> list[str]:
    """Reject top-level public symbol alias re-bindings (`Legacy = Canonical`) in `src/evolith/`."""
    violations: list[str] = []
    for rel_path, source in sorted(files.items()):
        tree = ast.parse(source, filename=rel_path)
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Name)
            ):
                lhs = node.targets[0].id
                rhs = node.value.id
                if not lhs.startswith("_") and not rhs.startswith("_"):
                    violations.append(
                        f"[Evolith-Garden-01] {rel_path}:{node.lineno}: dual-track symbol alias "
                        f"`{lhs} = {rhs}` | leaves superseded APIs for agents to imitate "
                        f"| Fix: migrate callers directly to `{rhs}` and remove `{lhs}`."
                    )
    return violations


def test_evolith_has_zero_dual_track_symbol_aliases() -> None:
    files = {
        path.relative_to(SRC_ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(SRC_ROOT.rglob("*.py"))
    }
    violations = scan_dual_track_aliases(files)
    assert not violations, "Dual-track symbol alias violations:\n" + "\n".join(violations)

    # Synthetic negative controls: public alias caught; private/value bindings allowed.
    bad = "class AcceleratorSpec: pass\nHardwareProfile = AcceleratorSpec\n"
    assert any("[Evolith-Garden-01]" in h for h in scan_dual_track_aliases({"hardware/reg.py": bad}))
    good = "class AcceleratorSpec: pass\n_local = AcceleratorSpec\nLIMIT = 10\n"
    assert scan_dual_track_aliases({"hardware/reg.py": good}) == []


_STALE_MEMORY_CODE_REF_RE = re.compile(
    r"(?:src/evolith/zstep/|cli_zstep\.py|\bZStepRSILoop\b|\bevolith\s+zstep-[a-z0-9-]+|\bzstep-(?:evolve|probe|memory|distill|init-hw|debug-parity)\b)"
)


def scan_memory_stale_paths(files: dict[str, str]) -> list[str]:
    """Reject stale `zstep` Evolith code/CLI paths in `memory/*.md` that mislead `memory_ring.py`."""
    violations: list[str] = []
    for rel_path, content in sorted(files.items()):
        for lineno, line in enumerate(content.splitlines(), start=1):
            match = _STALE_MEMORY_CODE_REF_RE.search(line)
            if match is not None:
                violations.append(
                    f"[Evolith-Doc-01] {rel_path}:{lineno}: stale code/CLI reference `{match.group(0)}` "
                    "| `memory/` is injected into proposer prompts and stale paths misdirect agents "
                    "| Fix: update the reference to the canonical `evolith.xengine` / `xengine-*` path."
                )
    return violations


def test_memory_docs_have_no_stale_zstep_code_paths() -> None:
    memory_root = SRC_ROOT.parents[1] / "memory"
    files = {
        path.relative_to(memory_root.parent).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(memory_root.glob("*.md"))
    }
    assert files, f"No markdown files found under {memory_root}"
    violations = scan_memory_stale_paths(files)
    assert not violations, "Stale memory/ code path violations:\n" + "\n".join(violations)

    # Synthetic negative controls: stale code/CLI refs caught; historical repo mentions allowed.
    assert any(
        "[Evolith-Doc-01]" in h
        for h in scan_memory_stale_paths({"memory/x.md": "see src/evolith/zstep/loop.py"})
    )
    assert any(
        "[Evolith-Doc-01]" in h
        for h in scan_memory_stale_paths({"memory/x.md": "run evolith zstep-evolve"})
    )
    assert scan_memory_stale_paths({"memory/x.md": "historical PR #32 vs zstep@2bea5a1"}) == []


# Production modules loaded dynamically via subprocess, container copy, or vLLM extension string path.
DYNAMIC_ENTRYPOINT_MODULES: frozenset[str] = frozenset(
    {
        "evolith.lab.adapter",
        "evolith.lab.autonomy_worker",
        "evolith.lab.qwen4_megakernel_worker",
        "evolith.targets.xengine.sail_bench.common",
        "evolith.targets.xengine.sail_bench.micro_runner",
        "evolith.targets.xengine.sail_bench.model_runner",
        "evolith.targets.xengine.xengine_sail_bench",
    }
)


def scan_unwired_production_modules(
    files: dict[str, str],
    *,
    dynamic_entrypoints: frozenset[str] = DYNAMIC_ENTRYPOINT_MODULES,
) -> list[str]:
    """Ensure every production module under `src/evolith/` is wired into at least one caller."""
    all_mods: dict[str, str] = {}
    for rel_path in sorted(files):
        parts = Path(rel_path).with_suffix("").parts
        if parts[-1] == "__init__":
            continue
        mod = ".".join(("evolith", *parts))
        all_mods[mod] = rel_path

    imported_targets: set[str] = set()
    for rel_path, source in sorted(files.items()):
        tree = ast.parse(source, filename=rel_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("evolith"):
                imported_targets.add(node.module)
                for alias in node.names:
                    imported_targets.add(f"{node.module}.{alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("evolith"):
                        imported_targets.add(alias.name)

    violations: list[str] = []
    for mod, rel_path in sorted(all_mods.items()):
        pkg = _package_name(rel_path)
        if pkg not in PRODUCTION_PACKAGES:
            continue
        is_imported = any(t == mod or t.startswith(f"{mod}.") for t in imported_targets)
        if is_imported and mod in dynamic_entrypoints:
            violations.append(
                f"[Evolith-Wire-01] {rel_path}: `{mod}` is statically imported but still listed in DYNAMIC_ENTRYPOINT_MODULES "
                "| ratchet allowlist must stay minimal "
                "| Fix: remove it from DYNAMIC_ENTRYPOINT_MODULES."
            )
        if not is_imported and mod not in dynamic_entrypoints:
            violations.append(
                f"[Evolith-Wire-01] {rel_path}: production module `{mod}` is never imported by any `src/evolith/` module "
                "| creates test-only orphan code disconnected from CLI/loop execution "
                "| Fix: wire it into `cli_*` / loop / package exports or explicitly delete it."
            )
    return violations


def test_evolith_has_zero_unwired_production_modules() -> None:
    files = {
        path.relative_to(SRC_ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(SRC_ROOT.rglob("*.py"))
    }
    violations = scan_unwired_production_modules(files)
    assert not violations, "Unwired production module violations:\n" + "\n".join(violations)

    # Synthetic negative controls: orphan caught; wired module and dynamic entrypoint allowed.
    orphan = {"xengine/orphan.py": "def helper(): return 1\n", "cli.py": "x = 1\n"}
    assert any("[Evolith-Wire-01]" in h for h in scan_unwired_production_modules(orphan, dynamic_entrypoints=frozenset()))
    wired = {
        "xengine/live.py": "def helper(): return 1\n",
        "cli_xengine.py": "from evolith.xengine.live import helper\n",
    }
    assert scan_unwired_production_modules(wired, dynamic_entrypoints=frozenset()) == []
    assert any(
        "DYNAMIC_ENTRYPOINT_MODULES" in h
        for h in scan_unwired_production_modules(wired, dynamic_entrypoints=frozenset({"evolith.xengine.live"}))
    )


_FORBIDDEN_SELF_HOSTED_LABELS: frozenset[str] = frozenset({"openai", "local_openai"})


def scan_self_hosting_allowlist_hygiene(source: str, rel_path: str) -> list[str]:
    """Ensure self-hosting metrics never classify bare `openai` transport strings as self-hosted."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        target_names: list[str] = []
        value_node: ast.AST | None = None
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    target_names.append(t.id)
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_names.append(node.target.id)
            value_node = node.value
        if value_node is None or not any("SELF_HOSTED" in name.upper() for name in target_names):
            continue
        for sub in ast.walk(value_node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                if sub.value.strip().lower() in _FORBIDDEN_SELF_HOSTED_LABELS:
                    violations.append(
                        f"[Evolith-INF4-03] {rel_path}:{sub.lineno}: self-hosted allowlist `{target_names}` "
                        f"includes transport label `{sub.value}` | "
                        "misclassifies external OpenAI-compatible APIs as self-hosted XEngine/Nebula | "
                        "Fix: require attested `ProposerSessionAttestation` with verified `xengine`/`nebula` engine identity."
                    )
    return violations


def test_self_hosting_allowlist_forbids_bare_openai_transport_label() -> None:
    rel_path = "xengine/shadow_calibration.py"
    source = (SRC_ROOT / rel_path).read_text(encoding="utf-8")
    violations = scan_self_hosting_allowlist_hygiene(source, rel_path)
    assert not violations, "\n".join(violations)

    # Synthetic negative control.
    bad = '_SELF_HOSTED_PROPOSERS = frozenset({"openai", "xengine"})\n'
    assert any("[Evolith-INF4-03]" in v for v in scan_self_hosting_allowlist_hygiene(bad, rel_path))


def test_only_ops_can_promote_into_xengine_checkout() -> None:
    for path in SRC_ROOT.rglob("*.py"):
        if path.relative_to(SRC_ROOT).as_posix() in {
            "xengine/promotion.py", "xengine/ops_workflow.py"
        }:
            continue
        source = path.read_text()
        if "promote_patch" not in source and "_materialize_branch" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            name = None
            if isinstance(node, ast.alias):
                name = node.name
            elif isinstance(node, ast.Attribute):
                name = node.attr
            assert name not in {"promote_patch", "_materialize_branch"}, (
                f"[Evolith-Arch-XEngine] {path.name}:{node.lineno} imports or uses source promotion "
                "| routine RSI must leave the XEngine checkout and refs unchanged "
                "| Fix: use archive_accepted_patch and reserve promote_patch for ops-promote."
            )
