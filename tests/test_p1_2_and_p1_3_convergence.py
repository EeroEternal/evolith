"""Deterministic Unit & Integration Tests for `P1-2` & `P1-3` Convergence.

Covers:
1. `P1-2`: `AcceleratorSpec` + `TopologySpec` + `XEngineDeploymentProfile` composition
   across all builtin hardware deployments, parallel-product & disaggregated island
   validation, and `targets/xengine/sail` + `xengine-sail-evolve` CLI routing.
2. `P1-3`: Engine-agnostic `evolith.formal` (`TargetFormalManifest`, `XENGINE_FORMAL_MANIFEST`,
   `explore_explicit_state_bfs`, `eval_python_int_ast`, `shrink_failing_input`),
   modularized `evolith.workbench` (`wire_shm`, `worker_pool`, `rpc_server`),
   and `[Evolith-Wire-01]` fail-closed `xe-wire` source layout parity guard.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evolith.cli import app
from evolith.core import IslandTopologySpec, TopologySpec
from evolith.formal import (
    TargetFormalManifest,
    eval_python_int_ast,
    explore_explicit_state_bfs,
    shrink_failing_input,
)
from evolith.hardware import AcceleratorSpec, list_accelerators, resolve_accelerator_by_arch
from evolith.targets.xengine.sail import SAIL_DSV41_TARGET, SailPolicy, XEngineSailEvolution
from evolith.workbench import (
    WireLayoutParityError,
    WorkbenchDaemonConfig,
    WorkbenchGpuDaemon,
    verify_wire_shm_source_parity,
)
from evolith.workbench.wire_shm import (
    SEQ_STEP_OUTPUT_BYTES,
    STEP_RESULT_HEADER_BYTES,
    XENGINE_PROTOCOL_VERSION,
    XENGINE_SHM_MAGIC,
)
from evolith.xengine.formal_verifier import XENGINE_FORMAL_MANIFEST
from evolith.xengine.hardware import BUILTIN_HARDWARE_PROFILES, XEngineDeploymentProfile


def test_p1_2_accelerator_and_topology_composition_across_all_profiles() -> None:
    specs = list_accelerators()
    assert len(specs) >= 6
    assert all(isinstance(s, AcceleratorSpec) for s in specs)
    assert resolve_accelerator_by_arch("sm_120a").name == "nvidia_sm120"
    assert resolve_accelerator_by_arch("zw810e").name == "thead_ppu_zw810e"
    assert resolve_accelerator_by_arch("ascend_910c").name == "huawei_ascend_910c"
    for pid, ws in (
        ("sm120-1x6000d-tp1", 1),
        ("sm120-2x6000d-tp2", 2),
        ("sm120-4x6000d-tp4", 4),
        ("sm120-8x6000d-tp8", 8),
    ):
        assert pid in BUILTIN_HARDWARE_PROFILES
        assert BUILTIN_HARDWARE_PROFILES[pid].world_size == ws
        assert BUILTIN_HARDWARE_PROFILES[pid].tp_size == ws

    for prof_id, deploy in BUILTIN_HARDWARE_PROFILES.items():
        assert isinstance(deploy, XEngineDeploymentProfile)
        accel = deploy.canonical_accelerator_spec()
        topo = deploy.topology_spec()
        assert isinstance(accel, AcceleratorSpec)
        assert isinstance(topo, TopologySpec)
        assert topo.world_size == deploy.world_size, prof_id
        assert not topo.is_disaggregated

    with pytest.raises(ValueError, match="must equal dp_size\\*tp_size\\*pp_size"):
        XEngineDeploymentProfile(world_size=8, dp_size=2, tp_size=8, pp_size=1)

    disagg = TopologySpec(
        prefill_island=IslandTopologySpec(island_id="p0", role="prefill", dp_size=2, tp_size=4),
        decode_island=IslandTopologySpec(island_id="d0", role="decode", dp_size=1, tp_size=8),
        kv_transfer_transport="rdma_rc",
        kv_transfer_gbps=400.0,
    )
    assert disagg.is_disaggregated is True
    assert disagg.total_devices == 16
    assert "disagg[P:dp2tp4pp1+D:dp1tp8pp1@rdma_rc]" == disagg.summary_tag()

    with pytest.raises(ValueError, match="non-'colocated'"):
        TopologySpec(
            prefill_island=IslandTopologySpec(island_id="p0", role="prefill", tp_size=4),
            decode_island=IslandTopologySpec(island_id="d0", role="decode", tp_size=4),
            kv_transfer_transport="colocated",
        )


def test_p1_2_sail_stack_consolidated_under_targets_xengine() -> None:
    assert SAIL_DSV41_TARGET.entrypoint == "evolith.targets.xengine.sail:XEngineSailEvolution"
    assert XEngineSailEvolution.__module__ == "evolith.targets.xengine.sail_evolution"
    policy = SailPolicy(ar_blocks=16, ar_algo="ring4_icn")
    assert policy.to_worker_policy_dict()["ar_algo"] == "ring4_icn"

    runner = CliRunner()
    res = runner.invoke(app, ["xengine-sail-evolve", "--help"])
    assert res.exit_code == 0
    assert "--local-xengine-repo" in res.stdout


def test_p1_3_evolith_formal_manifest_and_bfs_witness() -> None:
    assert isinstance(XENGINE_FORMAL_MANIFEST, TargetFormalManifest)
    assert len(XENGINE_FORMAL_MANIFEST.enforced_clause_ids()) == 14
    assert {
        "PTX_64BIT_GLOBAL_OFFSET_SAFETY",
        "PTX_MBARRIER_ELECT_SYNC_DISCIPLINE",
    }.issubset(XENGINE_FORMAL_MANIFEST.enforced_clause_ids())
    assert set(XENGINE_FORMAL_MANIFEST.model_only_clause_ids()) == {
        "SM_DOUBLE_BUFFER_RING_MODEL",
        "SM_KV_PREFIX_SPEC_MODEL",
    }
    watched = XENGINE_FORMAL_MANIFEST.watched_paths(shm_rel_dir="worker/xengine_worker/kernels_sm120")
    assert "worker/xengine_worker/kernels_sm120/shm_allreduce.py" in watched

    node = ast.parse("_align_up(rows * 16 + 7, 64)", mode="eval").body
    assert eval_python_int_ast(node, {"rows": 5}) == 128

    shrunk = shrink_failing_input(
        (64, 512),
        lambda s: s[0] >= 8 and s[1] >= 32,
        min_vals=(1, 1),
    )
    assert shrunk == (8, 32)

    # Explicit-state BFS catches illegal state in minimal 2 steps
    bfs_bad = explore_explicit_state_bfs(
        initial_states=[0],
        step_fn=lambda x: [("inc1", x + 1), ("inc2", x + 2)],
        invariant_fn=lambda x: "exceeded_cap_3" if x > 3 else None,
    )
    assert bfs_bad.passed is False
    assert bfs_bad.counterexample_trace == ("inc2", "inc2")
    assert bfs_bad.violation_detail == "exceeded_cap_3"


def test_p1_3_workbench_wire_shm_parity_guard_passes_and_catches_drift(
    tmp_path: Path,
) -> None:
    fake_xengine = tmp_path / "xengine"
    py_bridge = fake_xengine / "worker/xengine_worker/shm_bridge.py"
    rs_wire = fake_xengine / "crates/xe-wire/src/lib.rs"
    py_bridge.parent.mkdir(parents=True)
    rs_wire.parent.mkdir(parents=True)

    py_bridge.write_text(
        f"XENGINE_SHM_MAGIC = 0x{XENGINE_SHM_MAGIC:X}\n"
        f"XENGINE_PROTOCOL_VERSION = {XENGINE_PROTOCOL_VERSION}\n"
        f"STEP_RESULT_HEADER_BYTES = {STEP_RESULT_HEADER_BYTES}\n"
        f"SEQ_STEP_OUTPUT_BYTES = {SEQ_STEP_OUTPUT_BYTES}\n"
        "STEP_FLAG_DEVICE_TOKENS = 1 << 1\n",
        encoding="utf-8",
    )
    rs_wire.write_text(
        f"pub const XENGINE_SHM_MAGIC: u64 = 0x{XENGINE_SHM_MAGIC:X};\n"
        f"pub const XENGINE_PROTOCOL_VERSION: u32 = {XENGINE_PROTOCOL_VERSION};\n"
        f"pub const SEQ_STEP_OUTPUT_BYTES: usize = {SEQ_STEP_OUTPUT_BYTES};\n"
        "pub const STEP_FLAG_SAMPLING: u32 = 1 << 3;\n",
        encoding="utf-8",
    )

    ok_report = verify_wire_shm_source_parity(fake_xengine, strict=True)
    assert ok_report.passed is True
    assert ok_report.checked_constants == 9
    assert set(ok_report.checked_files) == {
        "worker/xengine_worker/shm_bridge.py",
        "crates/xe-wire/src/lib.rs",
    }

    # Introduce protocol version bump in Rust `xe-wire` -> must fail closed with [Evolith-Wire-01]!
    rs_wire.write_text(
        f"pub const XENGINE_PROTOCOL_VERSION: u32 = {XENGINE_PROTOCOL_VERSION + 1};\n",
        encoding="utf-8",
    )
    bad_report = verify_wire_shm_source_parity(fake_xengine, strict=False)
    assert bad_report.passed is False
    assert any("[Evolith-Wire-01]" in m for m in bad_report.mismatches)

    with pytest.raises(WireLayoutParityError, match=r"\[Evolith-Wire-01\]"):
        WorkbenchGpuDaemon(
            WorkbenchDaemonConfig(
                runner_kind="mock",
                world_size=2,
                worker_root=str(fake_xengine),
            ),
            shm_dir=tmp_path,
        )
