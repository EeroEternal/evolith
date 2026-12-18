from fractions import Fraction

import numpy as np
import pytest

from evolith.lab.megaverify import (
    BufferSpec,
    LinkContractKind,
    LinkSpec,
    PermGrant,
    PermMode,
    TaskSpec,
    verify_megakernel,
    verify_sm120_gated_outproj_decomposition,
    verify_sm120_hc_2bar_decomposition,
    verify_sm120_hc_fused_decomposition,
    verify_sm120_hc_overlap_decomposition,
    verify_sm120_qwen4_megamoe_asymmetric_decomposition,
    verify_sm120_qwen4_megamoe_decomposition,
)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _build_valid_hc_mix_megakernel(num_ctas: int = 4, hc: int = 4, hs: int = 8, lowrank: int = 4):
    """Decompose a persistent 3-stage Split-K HyperConnection Mix megakernel into Tasks + Links."""
    k_dim = hc * hs
    rng = np.random.default_rng(2026)
    x = rng.standard_normal(k_dim).astype(np.float64)
    w_down = rng.standard_normal((lowrank, k_dim)).astype(np.float64) * 0.2
    w_up = rng.standard_normal((k_dim, lowrank)).astype(np.float64) * 0.2

    buffers = [
        BufferSpec("x", k_dim, immutable=True),
        BufferSpec("w_down", lowrank * k_dim, immutable=True),
        BufferSpec("w_up", k_dim * lowrank, immutable=True),
        BufferSpec("t_raw", lowrank, immutable=False),
        BufferSpec("out", hs, immutable=False),
    ]
    initial_data = {
        "x": x,
        "w_down": w_down.reshape(-1),
        "w_up": w_up.reshape(-1),
        "t_raw": np.full(lowrank, 999.0, dtype=np.float64),
        "out": np.zeros(hs, dtype=np.float64),
    }

    links = [
        LinkSpec("barrier_zero_to_splitk", LinkContractKind.GRID_BARRIER, num_ctas, num_ctas),
        LinkSpec("barrier_splitk_to_epilogue", LinkContractKind.GRID_BARRIER, num_ctas, num_ctas),
    ]

    tasks: list[TaskSpec] = []
    # Stage 0: Each CTA zeros its assigned slice of t_raw, then gives full WRITE to barrier 0.
    chunk_lr = lowrank // num_ctas
    for pid in range(num_ctas):
        s0, e0 = pid * chunk_lr, (pid + 1) * chunk_lr

        def make_zero_fn(s=s0, e=e0):
            def fn(ctx):
                for idx in range(s, e):
                    ctx.write("t_raw", idx, 0.0)
                ctx.give("barrier_zero_to_splitk")

            return fn

        tasks.append(
            TaskSpec(
                task_id=f"stage0_zero_cta{pid}",
                fn=make_zero_fn(),
                initial_grants=[PermGrant("t_raw", s0, e0, Fraction(1, 1), PermMode.WRITE)],
                gives={
                    "barrier_zero_to_splitk": [
                        PermGrant("t_raw", s0, e0, Fraction(1, 1), PermMode.WRITE)
                    ]
                },
            )
        )

    # Stage 1: Split-K down-projection: each CTA takes 1/num_ctas ATOMIC_ADD share on all t_raw.
    chunk_k = k_dim // num_ctas
    for pid in range(num_ctas):
        ks, ke = pid * chunk_k, (pid + 1) * chunk_k

        def make_splitk_fn(k_start=ks, k_end=ke):
            def fn(ctx):
                ctx.take("barrier_zero_to_splitk")
                for n in range(lowrank):
                    acc = 0.0
                    for k in range(k_start, k_end):
                        acc += ctx.read("x", k) * ctx.read("w_down", n * k_dim + k)
                    ctx.atomic_add("t_raw", n, acc)
                ctx.give("barrier_splitk_to_epilogue")

            return fn

        tasks.append(
            TaskSpec(
                task_id=f"stage1_splitk_cta{pid}",
                fn=make_splitk_fn(),
                takes={
                    "barrier_zero_to_splitk": [
                        PermGrant("t_raw", 0, lowrank, Fraction(1, num_ctas), PermMode.ATOMIC_ADD)
                    ]
                },
                gives={
                    "barrier_splitk_to_epilogue": [
                        PermGrant("t_raw", 0, lowrank, Fraction(1, num_ctas), PermMode.ATOMIC_ADD)
                    ]
                },
            )
        )

    # Stage 2: Epilogue SiLU(t_raw / hc) -> w_up -> sigmoid -> branch mean -> out[hs_slice].
    chunk_hs = hs // num_ctas
    for pid in range(num_ctas):
        hs_s, hs_e = pid * chunk_hs, (pid + 1) * chunk_hs

        def make_epi_fn(j_start=hs_s, j_end=hs_e):
            def fn(ctx):
                ctx.take("barrier_splitk_to_epilogue")
                act = [
                    float(_silu(np.array(ctx.read("t_raw", r) / hc)))
                    for r in range(lowrank)
                ]
                for j in range(j_start, j_end):
                    branch_sum = 0.0
                    for c in range(hc):
                        row = c * hs + j
                        dot = 0.0
                        for r in range(lowrank):
                            dot += act[r] * ctx.read("w_up", row * lowrank + r)
                        gate = float(_sigmoid(np.array(dot)))
                        branch_sum += gate * ctx.read("x", row)
                    ctx.write("out", j, branch_sum / hc)

            return fn

        tasks.append(
            TaskSpec(
                task_id=f"stage2_epilogue_cta{pid}",
                fn=make_epi_fn(),
                initial_grants=[PermGrant("out", hs_s, hs_e, Fraction(1, 1), PermMode.WRITE)],
                takes={
                    "barrier_splitk_to_epilogue": [
                        PermGrant("t_raw", 0, lowrank, Fraction(1, num_ctas), PermMode.READ)
                    ]
                },
            )
        )

    def ref_fn(inp: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        xv = inp["x"]
        wd = inp["w_down"].reshape(lowrank, k_dim)
        wu = inp["w_up"].reshape(k_dim, lowrank)
        h = _silu((wd @ xv) / hc)
        gates = _sigmoid(wu @ h).reshape(hc, hs)
        out = (gates * xv.reshape(hc, hs)).mean(axis=0)
        return {"out": out}

    return buffers, initial_data, links, tasks, ref_fn


def test_megaverify_accepts_valid_splitk_hc_mix_megakernel():
    buffers, initial_data, links, tasks, ref_fn = _build_valid_hc_mix_megakernel()
    report = verify_megakernel(
        kernel_name="sm120_hc_mix_splitk_persistent",
        buffers=buffers,
        initial_data=initial_data,
        links=links,
        tasks=tasks,
        output_buffers=["out"],
        reference_fn=ref_fn,
    )
    assert report.verified is True, report.reasons
    assert report.num_tasks == 12
    assert report.num_links == 2
    assert report.traced_accesses > 0
    assert report.max_abs_error < 1e-12


def test_megaverify_catches_read_before_take_race():
    buffers = [
        BufferSpec("buf", 4, immutable=False),
    ]
    links = [LinkSpec("p2p", LinkContractKind.POINT_TO_POINT, 1, 1)]

    def prod(ctx):
        for i in range(4):
            ctx.write("buf", i, float(i + 1))
        ctx.give("p2p")

    def buggy_cons(ctx):
        # BUG: reads buf[0] BEFORE waiting on `take("p2p")`!
        _ = ctx.read("buf", 0)
        ctx.take("p2p")

    tasks = [
        TaskSpec(
            "producer",
            prod,
            initial_grants=[PermGrant("buf", 0, 4, Fraction(1, 1), PermMode.WRITE)],
            gives={"p2p": [PermGrant("buf", 0, 4, Fraction(1, 1), PermMode.WRITE)]},
        ),
        TaskSpec(
            "consumer",
            buggy_cons,
            takes={"p2p": [PermGrant("buf", 0, 4, Fraction(1, 1), PermMode.READ)]},
        ),
    ]
    report = verify_megakernel(
        kernel_name="buggy_read_before_take",
        buffers=buffers,
        initial_data={"buf": np.zeros(4)},
        links=links,
        tasks=tasks,
        output_buffers=["buf"],
        reference_fn=lambda d: {"buf": np.array([1.0, 2.0, 3.0, 4.0])},
    )
    assert report.verified is False
    assert any("unauthorized read" in r for r in report.reasons)


def test_megaverify_catches_write_after_give_race():
    buffers = [BufferSpec("buf", 2, immutable=False)]
    links = [LinkSpec("p2p", LinkContractKind.POINT_TO_POINT, 1, 1)]

    def buggy_prod(ctx):
        ctx.write("buf", 0, 1.0)
        ctx.give("p2p")
        # BUG: writes buf[1] AFTER signaling `give("p2p")`!
        ctx.write("buf", 1, 2.0)

    def cons(ctx):
        ctx.take("p2p")
        _ = ctx.read("buf", 0) + ctx.read("buf", 1)

    tasks = [
        TaskSpec(
            "producer",
            buggy_prod,
            initial_grants=[PermGrant("buf", 0, 2, Fraction(1, 1), PermMode.WRITE)],
            gives={"p2p": [PermGrant("buf", 0, 2, Fraction(1, 1), PermMode.WRITE)]},
        ),
        TaskSpec(
            "consumer",
            cons,
            takes={"p2p": [PermGrant("buf", 0, 2, Fraction(1, 1), PermMode.READ)]},
        ),
    ]
    report = verify_megakernel(
        kernel_name="buggy_write_after_give",
        buffers=buffers,
        initial_data={"buf": np.zeros(2)},
        links=links,
        tasks=tasks,
        output_buffers=["buf"],
        reference_fn=lambda d: {"buf": np.array([1.0, 2.0])},
    )
    assert report.verified is False
    assert any("unauthorized write" in r for r in report.reasons)


def test_megaverify_catches_lingering_atomic_share_mode_transition():
    """Cannot transition from ATOMIC_ADD to READ unless ALL atomic writers arrive at barrier."""
    buffers = [BufferSpec("acc", 2, immutable=False)]
    links = [LinkSpec("partial_barrier", LinkContractKind.POINT_TO_POINT, 1, 1)]

    tasks = [
        TaskSpec(
            "writer_a",
            lambda ctx: (ctx.atomic_add("acc", 0, 1.0), ctx.give("partial_barrier")),
            initial_grants=[PermGrant("acc", 0, 2, Fraction(1, 2), PermMode.ATOMIC_ADD)],
            gives={"partial_barrier": [PermGrant("acc", 0, 2, Fraction(1, 2), PermMode.ATOMIC_ADD)]},
        ),
        TaskSpec(
            "writer_b_unjoined",
            lambda ctx: ctx.atomic_add("acc", 0, 2.0),
            initial_grants=[PermGrant("acc", 0, 2, Fraction(1, 2), PermMode.ATOMIC_ADD)],
        ),
        TaskSpec(
            "premature_reader",
            lambda ctx: (ctx.take("partial_barrier"), ctx.read("acc", 0)),
            takes={"partial_barrier": [PermGrant("acc", 0, 2, Fraction(1, 2), PermMode.READ)]},
        ),
    ]
    report = verify_megakernel(
        kernel_name="buggy_lingering_atomic",
        buffers=buffers,
        initial_data={"acc": np.zeros(2)},
        links=links,
        tasks=tasks,
        output_buffers=["acc"],
        reference_fn=lambda d: {"acc": np.array([3.0, 0.0])},
    )
    assert report.verified is False
    assert any("without collecting full share 1" in r for r in report.reasons)


def test_megaverify_catches_cyclic_deadlock_and_skipped_give():
    buffers = [BufferSpec("a", 1), BufferSpec("b", 1)]
    links = [
        LinkSpec("l1", LinkContractKind.POINT_TO_POINT, 1, 1),
        LinkSpec("l2", LinkContractKind.POINT_TO_POINT, 1, 1),
    ]
    tasks = [
        TaskSpec(
            "t1",
            lambda ctx: (ctx.take("l2"), ctx.give("l1")),
            initial_grants=[PermGrant("a", 0, 1, Fraction(1, 1), PermMode.WRITE)],
            takes={"l2": [PermGrant("b", 0, 1, Fraction(1, 1), PermMode.READ)]},
            gives={"l1": [PermGrant("a", 0, 1, Fraction(1, 1), PermMode.WRITE)]},
        ),
        TaskSpec(
            "t2",
            lambda ctx: (ctx.take("l1"), ctx.give("l2")),
            initial_grants=[PermGrant("b", 0, 1, Fraction(1, 1), PermMode.WRITE)],
            takes={"l1": [PermGrant("a", 0, 1, Fraction(1, 1), PermMode.READ)]},
            gives={"l2": [PermGrant("b", 0, 1, Fraction(1, 1), PermMode.WRITE)]},
        ),
    ]
    report = verify_megakernel(
        kernel_name="deadlock_cycle",
        buffers=buffers,
        initial_data={"a": np.zeros(1), "b": np.zeros(1)},
        links=links,
        tasks=tasks,
        output_buffers=["a"],
        reference_fn=lambda d: {"a": np.zeros(1)},
    )
    assert report.verified is False
    assert any("Deadlock" in r for r in report.reasons)


def test_megaverify_rejects_non_monotonic_grid_barrier_and_immutable_write():
    with pytest.raises(ValueError, match="epoch reset"):
        LinkSpec("unsafe_grid_barrier", LinkContractKind.GRID_BARRIER, 4, 4, epoch_monotonic=False)

    buffers = [BufferSpec("inp", 2, immutable=True), BufferSpec("out", 2, immutable=False)]
    tasks = [
        TaskSpec(
            "mutator",
            lambda ctx: ctx.write("inp", 0, 42.0),
            initial_grants=[PermGrant("out", 0, 2, Fraction(1, 1), PermMode.WRITE)],
        )
    ]
    report = verify_megakernel(
        kernel_name="immutable_violation",
        buffers=buffers,
        initial_data={"inp": np.ones(2), "out": np.zeros(2)},
        links=[],
        tasks=tasks,
        output_buffers=["out"],
        reference_fn=lambda d: {"out": np.zeros(2)},
    )
    assert report.verified is False
    assert any("immutable input" in r for r in report.reasons)


def test_verify_sm120_hc_fused_and_qwen4_megamoe_decompositions():
    hc_rep = verify_sm120_hc_fused_decomposition()
    assert hc_rep.verified is True, hc_rep.reasons
    assert hc_rep.num_tasks == 24
    assert hc_rep.num_links == 2
    assert hc_rep.max_abs_error < 1e-12

    moe_rep = verify_sm120_qwen4_megamoe_decomposition()
    assert moe_rep.verified is True, moe_rep.reasons
    assert moe_rep.num_tasks == 24
    assert moe_rep.num_links == 2
    assert moe_rep.max_abs_error < 1e-12


def test_verify_gen2_sm120_overlap_asymmetric_and_gated_outproj_decompositions():
    hc_ov = verify_sm120_hc_overlap_decomposition()
    assert hc_ov.verified is True, hc_ov.reasons
    assert hc_ov.kernel_name == "sm120_hc_combine_norm_mix_overlap_kernel"
    assert hc_ov.num_tasks == 24
    assert hc_ov.num_links == 2
    assert hc_ov.max_abs_error < 1e-12

    moe_asym = verify_sm120_qwen4_megamoe_asymmetric_decomposition()
    assert moe_asym.verified is True, moe_asym.reasons
    assert moe_asym.kernel_name == "sm120_qwen4_megamoe_asymmetric_kernel"
    assert moe_asym.num_tasks == 26  # 2 dedicated shared CTAs + 3 * 8 route CTAs
    assert moe_asym.num_links == 2
    assert moe_asym.max_abs_error < 1e-12

    gop = verify_sm120_gated_outproj_decomposition()
    assert gop.verified is True, gop.reasons
    assert gop.kernel_name == "sm120_gated_outproj_k4096_kernel"
    assert gop.num_tasks == 12
    assert gop.num_links == 1
    assert gop.max_abs_error < 1e-12

    hc_2b = verify_sm120_hc_2bar_decomposition()
    assert hc_2b.verified is True, hc_2b.reasons
    assert hc_2b.kernel_name == "sm120_hc_2bar_kernel"
    assert hc_2b.num_tasks == 20  # 4 branch producers + 8 stage2 + 8 stage3
    assert hc_2b.num_links == 2
    assert hc_2b.max_abs_error < 1e-12


def test_megaverify_catches_asymmetric_split_join_missing_dedicated_cta_share():
    """If route CTAs take ws_sh_inter without waiting for dedicated shared CTAs, SPLIT_JOIN rejects."""
    buffers = [
        BufferSpec("ws_sh_inter", 4, immutable=False),
        BufferSpec("out", 2, immutable=False),
    ]
    # Buggy barrier only waits for 2 route CTAs instead of 2 route + 1 dedicated shared CTA!
    links = [LinkSpec("premature_join", LinkContractKind.SPLIT_JOIN, 2, 2, epoch_monotonic=True)]
    tasks = [
        TaskSpec(
            "route0_stg1",
            lambda ctx: (ctx.write("ws_sh_inter", 0, 1.0), ctx.give("premature_join")),
            initial_grants=[PermGrant("ws_sh_inter", 0, 1, Fraction(1, 1), PermMode.WRITE)],
            gives={"premature_join": [PermGrant("ws_sh_inter", 0, 1, Fraction(1, 1), PermMode.WRITE)]},
        ),
        TaskSpec(
            "route1_stg1",
            lambda ctx: (ctx.write("ws_sh_inter", 1, 2.0), ctx.give("premature_join")),
            initial_grants=[PermGrant("ws_sh_inter", 1, 2, Fraction(1, 1), PermMode.WRITE)],
            gives={"premature_join": [PermGrant("ws_sh_inter", 1, 2, Fraction(1, 1), PermMode.WRITE)]},
        ),
        TaskSpec(
            "unjoined_dedicated_shared_cta",
            lambda ctx: (ctx.write("ws_sh_inter", 2, 3.0), ctx.write("ws_sh_inter", 3, 4.0)),
            initial_grants=[PermGrant("ws_sh_inter", 2, 4, Fraction(1, 1), PermMode.WRITE)],
        ),
        TaskSpec(
            "route0_stg2",
            lambda ctx: (ctx.take("premature_join"), ctx.write("out", 0, ctx.read("ws_sh_inter", 2))),
            initial_grants=[PermGrant("out", 0, 1, Fraction(1, 1), PermMode.WRITE)],
            takes={"premature_join": [PermGrant("ws_sh_inter", 0, 4, Fraction(1, 2), PermMode.READ)]},
        ),
        TaskSpec(
            "route1_stg2",
            lambda ctx: (ctx.take("premature_join"), ctx.write("out", 1, ctx.read("ws_sh_inter", 3))),
            initial_grants=[PermGrant("out", 1, 2, Fraction(1, 1), PermMode.WRITE)],
            takes={"premature_join": [PermGrant("ws_sh_inter", 0, 4, Fraction(1, 2), PermMode.READ)]},
        ),
    ]
    report = verify_megakernel(
        kernel_name="buggy_asymmetric_join",
        buffers=buffers,
        initial_data={"ws_sh_inter": np.zeros(4), "out": np.zeros(2)},
        links=links,
        tasks=tasks,
        output_buffers=["out"],
        reference_fn=lambda d: {"out": np.array([3.0, 4.0])},
    )
    assert report.verified is False
    assert any("ws_sh_inter" in r for r in report.reasons)


def test_megaverify_catches_self_deadlock_across_intermediate_give_and_non_monotonic_split_join():
    """Regression coverage for post-#159 hardening: intra-task `after_give` chain, monotonic SPLIT_JOIN, and non-empty output_buffers."""
    with pytest.raises(ValueError, match="epoch reset"):
        LinkSpec("unsafe_split_join", LinkContractKind.SPLIT_JOIN, 4, 8, epoch_monotonic=False)

    buffers = [
        BufferSpec("a", 1, immutable=False),
        BufferSpec("b", 1, immutable=False),
    ]
    links = [
        LinkSpec("l_self", LinkContractKind.POINT_TO_POINT, 1, 1),
        LinkSpec("l_dummy", LinkContractKind.POINT_TO_POINT, 1, 1),
    ]
    tasks = [
        TaskSpec(
            "self_deadlock_task",
            lambda ctx: (ctx.take("l_self"), ctx.give("l_dummy"), ctx.give("l_self")),
            initial_grants=[
                PermGrant("a", 0, 1, Fraction(1, 2), PermMode.READ),
                PermGrant("b", 0, 1, Fraction(1, 1), PermMode.WRITE),
            ],
            takes={"l_self": [PermGrant("a", 0, 1, Fraction(1, 2), PermMode.READ)]},
            gives={
                "l_dummy": [PermGrant("b", 0, 1, Fraction(1, 1), PermMode.WRITE)],
                "l_self": [PermGrant("a", 0, 1, Fraction(1, 2), PermMode.READ)],
            },
        ),
        TaskSpec(
            "dummy_sink",
            lambda ctx: ctx.take("l_dummy"),
            takes={"l_dummy": [PermGrant("b", 0, 1, Fraction(1, 1), PermMode.READ)]},
        ),
    ]
    rep_deadlock = verify_megakernel(
        kernel_name="self_deadlock_with_intermediate_give",
        buffers=buffers,
        initial_data={"a": np.zeros(1), "b": np.zeros(1)},
        links=links,
        tasks=tasks,
        output_buffers=["a"],
        reference_fn=lambda d: {"a": np.zeros(1)},
    )
    assert rep_deadlock.verified is False
    assert any("Deadlock" in r for r in rep_deadlock.reasons)

    rep_empty_out = verify_megakernel(
        kernel_name="empty_outputs",
        buffers=[BufferSpec("a", 1, immutable=False)],
        initial_data={"a": np.zeros(1)},
        links=[],
        tasks=[
            TaskSpec(
                "noop_writer",
                lambda ctx: ctx.write("a", 0, 1.0),
                initial_grants=[PermGrant("a", 0, 1, Fraction(1, 1), PermMode.WRITE)],
            )
        ],
        output_buffers=[],
        reference_fn=lambda d: {},
    )
    assert rep_empty_out.verified is False
    assert any("output_buffers" in r for r in rep_empty_out.reasons)


