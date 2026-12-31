import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from evolith.cli import app
from evolith.lab.measurement import decide
from evolith.lab.megaverify import VerificationReport
from evolith.lab.qwen4_megakernel import (
    Qwen4MegakernelConfig,
    Qwen4MegakernelEvolution,
    Qwen4MegakernelPolicy,
    compose_qwen4_proposals,
    evaluate_full_model_abba,
    evaluate_micro_correctness,
    evaluate_micro_result,
    ordered_qwen4_targets,
    qwen4_family_candidates,
    verify_policy_dispatch_counters,
    verify_policy_megakernels,
)
from evolith.lab.qwen4_megakernel_worker import (
    GATED_OUTPROJ_MODES,
    GDN_GEMV_MODES,
    GEMV_MODES,
    QSA_GEMV_MODES,
    SHM_STRUCT,
    IsolatedWorkerIPC,
    classify_kernel_family,
    compute_micro_accuracy_metrics,
    init_control_shm,
    kernel_successors,
    read_control_counters,
    write_control_arm,
)
from evolith.lab.store import RunStore


def make_qwen4_cfg(tmp_path: Path, **updates) -> Qwen4MegakernelConfig:
    defaults = {
        "cycles": 2,
        "evaluations": 12,
        "model_evaluations": 3,
        "families_per_cycle": 3,
        "rounds": 9,
        "iterations": 10,
        "model_pairs": 5,
    } | updates
    return Qwen4MegakernelConfig(
        remote="p3",
        output=tmp_path / "results",
        **defaults,
    )


class FakeQwen4Evolution(Qwen4MegakernelEvolution):
    def __init__(
        self,
        config: Qwen4MegakernelConfig,
        *,
        confirm_seed73: bool = True,
        tokens_match: bool = True,
        dispatch_nonzero: bool = True,
        model_faster: bool = True,
        combined_fails_tokens: bool = False,
    ) -> None:
        super().__init__(config)
        self.confirm_seed73 = confirm_seed73
        self.tokens_match = tokens_match
        self.dispatch_nonzero = dispatch_nonzero
        self.model_faster = model_faster
        self.combined_fails_tokens = combined_fails_tokens
        self.observed_policies: list[str] = []
        self.micro_calls: list[tuple[str, str, str, int]] = []
        self.model_calls: list[tuple[str, str]] = []

    def prepare(self) -> dict:
        return {
            "controller": "fake_controller_sha256",
            "remote_dir": "/tmp/evolith-qwen4-sm120/fake",
            "remote_cache": "/tmp/evolith-qwen4-sm120/jit_cache",
            "environment": {
                "gpu": "NVIDIA RTX 6000D",
                "capability": [12, 0],
                "multi_processor_count": 156,
                "total_memory_mib": 85651,
            },
        }

    def observe(
        self, policy: Qwen4MegakernelPolicy, cycle: int, meta: dict
    ) -> dict:
        self.observed_policies.append(policy.key)
        moe_us = (
            17_500.0
            if policy.moe_backend in ("sm120_megamoe_asymmetric", "sm120_megamoe_packed")
            else (19_000.0 if policy.moe_backend == "sm120_megamoe_persistent" else 95_000.0)
        )
        hc_us = (
            27_000.0
            if policy.hc_backend == "sm120_hc_2bar_persistent"
            else (29_000.0 if policy.hc_backend == "sm120_hc_fused_persistent" else 43_000.0)
        )
        gemv_us = 39_000.0
        outp_us = 13_500.0 if policy.gated_outproj_backend == "sm120_gated_outproj_v2" else 16_500.0
        qidx_us = 900.0 if policy.qsa_index_backend == "sm120_qsa_index_gemv" else 1_000.0
        gdn_rec_us = 18_000.0
        qsa_us = 14_000.0
        tot = moe_us + hc_us + gemv_us + outp_us + qidx_us + gdn_rec_us + qsa_us
        return {
            "scope": "fake single-GPU TP=1 pure-decode profile",
            "policy": policy.model_dump(),
            "total_kernel_us": tot,
            "families": [
                {
                    "name": "moe_sublayer",
                    "supported": True,
                    "calls": 960,
                    "total_us": moe_us,
                    "share": round(moe_us / tot, 6),
                    "reason": None,
                },
                {
                    "name": "hyperconnection",
                    "supported": True,
                    "calls": 1920,
                    "total_us": hc_us,
                    "share": round(hc_us / tot, 6),
                    "reason": None,
                },
                {
                    "name": "gdn_wide_inproj",
                    "supported": True,
                    "calls": 720,
                    "total_us": gemv_us,
                    "share": round(gemv_us / tot, 6),
                    "reason": None,
                },
                {
                    "name": "attn_gated_outproj",
                    "supported": True,
                    "calls": 960,
                    "total_us": outp_us,
                    "share": round(outp_us / tot, 6),
                    "reason": None,
                },
                {
                    "name": "qsa_index_proj",
                    "supported": True,
                    "calls": 240,
                    "total_us": qidx_us,
                    "share": round(qidx_us / tot, 6),
                    "reason": None,
                },
                {
                    "name": "gdn_recurrence_conv",
                    "supported": False,
                    "calls": 1440,
                    "total_us": gdn_rec_us,
                    "share": round(gdn_rec_us / tot, 6),
                    "reason": "Triton GDN recurrence/Conv1D has no candidate megakernel family yet",
                },
                {
                    "name": "qsa_sparse_attn_indexer",
                    "supported": False,
                    "calls": 480,
                    "total_us": qsa_us,
                    "share": round(qsa_us / tot, 6),
                    "reason": "TileLang/FlashInfer QSA sparse attention & indexer outside current action space",
                },
            ],
        }

    def microbenchmark(
        self,
        incumbent: Qwen4MegakernelPolicy,
        candidate: Qwen4MegakernelPolicy,
        family: str,
        *,
        seed: int,
        stage_dir: Path,
        meta: dict,
    ) -> dict:
        self.micro_calls.append((family, incumbent.key, candidate.key, seed))
        moe_cost = {
            "stock_cutlass": 98.80,
            "sm120_megamoe_persistent": 26.40,
            "sm120_megamoe_asymmetric": 24.53,
            "sm120_megamoe_packed": 23.00,
        }
        hc_cost = {
            "stock_3kernel": 18.55,
            "sm120_hc_fused_persistent": 12.56,
            "sm120_hc_2bar_persistent": 11.81,
            "sm120_hc_2bar_shared_mix": 11.81,
        }
        outp_cost = {
            "stock_separate": 17.04,
            "sm120_gated_outproj_v2": 14.75,
            "sm120_gated_outproj_early4": 14.75,

        }
        qidx_cost = {
            "stock_cublas": 4.06,
            "sm120_qsa_index_gemv": 3.71,
        }
        if family == "moe_sublayer":
            inc_v = moe_cost[incumbent.moe_backend]
            raw_c = moe_cost[candidate.moe_backend]
            cnd_v = raw_c if (self.confirm_seed73 or seed == 31) else inc_v * 1.02
        elif family == "hyperconnection":
            inc_v = hc_cost[incumbent.hc_backend]
            raw_c = hc_cost[candidate.hc_backend]
            cnd_v = raw_c if (self.confirm_seed73 or seed == 31) else inc_v * 1.02
        elif family == "attn_gated_outproj":
            inc_v = outp_cost[incumbent.gated_outproj_backend]
            raw_c = outp_cost[candidate.gated_outproj_backend]
            cnd_v = raw_c if (self.confirm_seed73 or seed == 31) else inc_v * 1.02
        elif family == "qsa_index_proj":
            inc_v = qidx_cost[incumbent.qsa_index_backend]
            raw_c = qidx_cost[candidate.qsa_index_backend]
            cnd_v = raw_c if (self.confirm_seed73 or seed == 31) else inc_v * 1.02
        elif family == "gdn_wide_inproj":
            inc_v = 40.50
            cnd_v = 39.37
        else:
            inc_v = 50.0
            cnd_v = 60.0

        inc_us = [inc_v] * self.config.rounds
        cnd_us = [cnd_v] * self.config.rounds
        raw = {
            "family": family,
            "seed": seed,
            "correct": True,
            "immutable_preserved": True,
            "finite": True,
            "max_abs_vs_incumbent": 0.0,
            "rel_l2_vs_incumbent": 0.0,
            "cos_vs_incumbent": 1.0,
            "max_abs_vs_fp64": 0.01 if family == "moe_sublayer" else 0.001,
            "rel_l2_vs_fp64": 0.05 if family == "moe_sublayer" else 0.001,
            "norm_ratio_vs_fp64": 1.0,
            "cos_vs_fp64": 0.994 if family == "moe_sublayer" else 0.99999,
            "incumbent_us": inc_us,
            "candidate_us": cnd_us,
        }
        return evaluate_micro_result(raw, family, seed=seed)

    def verify_full_model(
        self,
        incumbent: Qwen4MegakernelPolicy,
        candidate: Qwen4MegakernelPolicy,
        *,
        stage_dir: Path,
        meta: dict,
    ) -> dict:
        self.model_calls.append((incumbent.key, candidate.key))

        def _policy_decode_us(pol: Qwen4MegakernelPolicy) -> float:
            us = 452_000.0
            if pol.moe_backend == "sm120_megamoe_persistent":
                us -= 60_000.0
            elif pol.moe_backend == "sm120_megamoe_asymmetric":
                us -= 65_000.0
            elif pol.moe_backend == "sm120_megamoe_packed":
                us -= 68_500.0
            if pol.hc_backend == "sm120_hc_fused_persistent":
                us -= 29_700.0
            elif pol.hc_backend == "sm120_hc_2bar_persistent":
                us -= 33_500.0
            if pol.gated_outproj_backend == "sm120_gated_outproj_v2":
                us -= 7_000.0
            if pol.qsa_index_backend == "sm120_qsa_index_gemv":
                us -= 400.0
            return us

        inc_val = _policy_decode_us(incumbent)
        cnd_val = _policy_decode_us(candidate) if self.model_faster else inc_val * 0.99
        inc_us = [inc_val] * self.config.model_pairs
        cnd_us = [cnd_val] * self.config.model_pairs

        changed_fams = sum(
            [
                candidate.moe_backend != incumbent.moe_backend,
                candidate.hc_backend != incumbent.hc_backend,
                candidate.wide_gemv_backend != incumbent.wide_gemv_backend,
                candidate.gated_outproj_backend != incumbent.gated_outproj_backend,
                candidate.qsa_index_backend != incumbent.qsa_index_backend,
            ]
        )
        tok_ok = self.tokens_match and not (self.combined_fails_tokens and changed_fams > 1)
        inc_toks = [42] * self.config.decode_tokens
        cnd_toks = inc_toks if tok_ok else ([42] * 63 + [99])

        def _counters_for(pol: Qwen4MegakernelPolicy, arm: int, *, active: bool = True) -> dict:
            cnt = 2520 if active else 0
            return {
                "arm": arm,
                "megamoe": cnt if pol.moe_backend != "stock_cutlass" else 0,
                "hc_fused": cnt if pol.hc_backend != "stock_3kernel" else 0,
                "wide_gemv": cnt if pol.wide_gemv_backend != "stock_cublas" else 0,
                "gated_outproj": cnt if pol.gated_outproj_backend != "stock_separate" else 0,
                "qsa_index": cnt if pol.qsa_index_backend != "stock_cublas" else 0,
            }

        inc_counts = _counters_for(incumbent, 0, active=True)
        cnd_counts = _counters_for(candidate, 1, active=self.dispatch_nonzero)
        raw = {
            "incumbent_decode_us": inc_us,
            "candidate_decode_us": cnd_us,
            "incumbent_median_tok_s": round(63.0 / (inc_val * 1e-6), 2),
            "candidate_median_tok_s": round(63.0 / (cnd_val * 1e-6), 2),
            "candidate_dispatch_counts": dict(cnd_counts),
            "tokens_identical": tok_ok,
            "pairs": [
                {
                    "pair": i,
                    "incumbent_token_ids": inc_toks,
                    "candidate_token_ids": cnd_toks,
                    "incumbent_counters": dict(inc_counts),
                    "candidate_counters": dict(cnd_counts),
                }
                for i in range(self.config.model_pairs)
            ],
        }
        return evaluate_full_model_abba(
            raw,
            incumbent,
            candidate,
            model_pairs=self.config.model_pairs,
            decode_tokens=self.config.decode_tokens,
        )


def test_qwen4_policy_strict_validation_and_cli_help() -> None:
    pol = Qwen4MegakernelPolicy()
    assert pol.moe_backend == "stock_cutlass"
    assert pol.hc_backend == "stock_3kernel"
    assert pol.wide_gemv_backend == "stock_cublas"
    assert verify_policy_megakernels(pol) == {}

    mv = verify_policy_megakernels(
        Qwen4MegakernelPolicy(
            moe_backend="sm120_megamoe_persistent",
            hc_backend="sm120_hc_fused_persistent",
        )
    )
    assert set(mv.keys()) == {
        "sm120_qwen4_megamoe_kernel",
        "sm120_hc_combine_norm_mix_kernel",
    }
    assert all(rep.verified for rep in mv.values())

    mv_g2 = verify_policy_megakernels(
        Qwen4MegakernelPolicy(
            moe_backend="sm120_megamoe_asymmetric",
            hc_backend="sm120_hc_2bar_persistent",
            gated_outproj_backend="sm120_gated_outproj_v2",
            qsa_index_backend="sm120_qsa_index_gemv",
        )
    )
    assert set(mv_g2.keys()) == {
        "sm120_qwen4_megamoe_asymmetric_kernel",
        "sm120_hc_2bar_kernel",
        "sm120_gated_outproj_k4096_kernel",
    }
    assert all(rep.verified for rep in mv_g2.values())

    # Backward-compatible validation of Generation-1 approved policy JSON
    gen1_pol = Qwen4MegakernelPolicy.model_validate_json(
        json.dumps(
            {
                "version": 1,
                "moe_backend": "sm120_megamoe_persistent",
                "hc_backend": "sm120_hc_fused_persistent",
                "wide_gemv_backend": "stock_cublas",
            }
        )
    )
    assert gen1_pol.gated_outproj_backend == "stock_separate"
    assert gen1_pol.qsa_index_backend == "stock_cublas"

    for bad in (
        {"moe_backend": "triton_fp16"},
        {"hc_backend": "unverified"},
        {"wide_gemv_backend": "sm120_gemv_r8"},
        {"gated_outproj_backend": "unverified_outp"},
        {"qsa_index_backend": "unverified_qidx"},
        {"extra_knob": 123},
    ):
        with pytest.raises(ValidationError):
            Qwen4MegakernelPolicy.model_validate(bad)

    for fam in (
        "moe_sublayer",
        "hyperconnection",
        "gdn_wide_inproj",
        "attn_gated_outproj",
        "qsa_index_proj",
    ):
        cands = qwen4_family_candidates(pol, fam)
        assert cands and pol not in cands

    with pytest.raises(ValueError, match="Unsupported Qwen4 operator family"):
        qwen4_family_candidates(pol, "qsa_sparse_attn_indexer")

    assert CliRunner().invoke(app, ["qwen4-megakernel-evolve", "--help"]).exit_code == 0


def test_packed_routing_preserves_asymmetric_permissions_and_other_backends() -> None:
    parent = Qwen4MegakernelPolicy(
        moe_backend="sm120_megamoe_asymmetric",
        hc_backend="sm120_hc_2bar_persistent",
        gated_outproj_backend="sm120_gated_outproj_v2",
    )
    child = Qwen4MegakernelPolicy.model_validate(
        parent.model_dump() | {"moe_backend": "sm120_megamoe_packed"}
    )
    assert qwen4_family_candidates(parent, "moe_sublayer").count(child) == 1
    assert child not in qwen4_family_candidates(child, "moe_sublayer")
    assert parent in qwen4_family_candidates(child, "moe_sublayer")
    reports = verify_policy_megakernels(child)
    assert "sm120_qwen4_megamoe_asymmetric_kernel" in reports
    assert all(report.verified for report in reports.values())


@pytest.mark.parametrize(
    ("backend", "active", "inactive", "hook", "other"),
    [
        ("sm120_gemv_cg_gdn", "gdn_inproj", "qsa_qkv", GDN_GEMV_MODES, QSA_GEMV_MODES),
        ("sm120_gemv_cg_qsa", "qsa_qkv", "gdn_inproj", QSA_GEMV_MODES, GDN_GEMV_MODES),
    ],
)
def test_split_projection_requires_exclusive_dispatch(backend, active, inactive, hook, other):
    policy = Qwen4MegakernelPolicy(wide_gemv_backend=backend)
    assert hook[backend] == GEMV_MODES["sm120_gemv_cg"]
    assert backend not in other
    assert all(hook[k] == other[k] == v for k, v in GEMV_MODES.items())
    counters = {"wide_gemv": 630, active: 630, inactive: 0}

    def check(values):
        return verify_policy_dispatch_counters(
            policy, values, label="split", min_decode_steps=63
        )[0]

    assert check(counters)
    assert not check({"wide_gemv": 630})
    assert not check(counters | {active: 0, inactive: 630})
    assert not check(counters | {active: 629, inactive: 1})
    assert not check(counters | {"wide_gemv": 629})
    assert not check(counters | {active: 62, "wide_gemv": 62})


def test_projection_counters_preserve_aggregate_and_reset_together(tmp_path: Path):
    path = tmp_path / "control"
    init_control_shm(str(path))
    with path.open("r+b") as control:
        control.write(SHM_STRUCT.pack(0, 1, 2, 3, 4, 1890, 5, 6, 7, 630))
    write_control_arm(str(path), 1, reset_counters=False)
    values = read_control_counters(str(path))
    assert (values["gdn_inproj"], values["qsa_qkv"], values["wide_gemv"]) == (1890, 630, 2520)
    assert values["graph_recaptures"] == 7
    write_control_arm(str(path), 0, reset_counters=True)
    cleared = read_control_counters(str(path))
    assert all(cleared[k] == 0 for k in ("wide_gemv", "gdn_inproj", "qsa_qkv"))
    assert cleared["graph_recaptures"] == 7


def test_wide_gemv_search_and_worker_modes_match() -> None:
    parent = Qwen4MegakernelPolicy(
        moe_backend="sm120_megamoe_packed",
        hc_backend="sm120_hc_2bar_shared_mix",
        gated_outproj_backend="sm120_gated_outproj_v2",
    )
    choices = qwen4_family_candidates(parent, "gdn_wide_inproj")
    modes = {p.wide_gemv_backend for p in choices}
    assert modes == set(GDN_GEMV_MODES) - {"sm120_gemv_cg"}
    assert "sm120_gemv_cg_gdn" in modes
    assert "sm120_gemv_cg_qsa" not in modes
    assert {GDN_GEMV_MODES[name] for name in modes} == set(GEMV_MODES.values())
    assert len(set(GEMV_MODES.values())) == len(choices)
    assert GEMV_MODES["sm120_gemv_cg"] == 3
    for policy in choices:
        assert Qwen4MegakernelPolicy.model_validate(policy.model_dump()) == policy
        assert policy.model_copy(update={"wide_gemv_backend": "stock_cublas"}) == parent
        assert parent in qwen4_family_candidates(policy, "gdn_wide_inproj")


def test_early_gated_outproj_is_a_verified_successor_of_v2() -> None:
    parent = Qwen4MegakernelPolicy(
        moe_backend="sm120_megamoe_asymmetric",
        hc_backend="sm120_hc_2bar_persistent",
        gated_outproj_backend="sm120_gated_outproj_v2",
    )
    child = Qwen4MegakernelPolicy.model_validate(
        parent.model_dump() | {"gated_outproj_backend": "sm120_gated_outproj_early4"}
    )
    family = "attn_gated_outproj"
    assert qwen4_family_candidates(parent, family).count(child) == 1
    assert child not in qwen4_family_candidates(child, family)
    assert parent in qwen4_family_candidates(child, family)
    assert GATED_OUTPROJ_MODES[parent.gated_outproj_backend] == 0
    assert GATED_OUTPROJ_MODES[child.gated_outproj_backend] == 1
    reports = verify_policy_megakernels(child)
    assert reports["sm120_gated_outproj_k4096_kernel"].verified
    counters = {"megamoe": 2520, "hc_fused": 5103, "gated_outproj": 0}
    assert not verify_policy_dispatch_counters(child, counters, label="early")[0]
    counters["gated_outproj"] = 2520
    assert verify_policy_dispatch_counters(child, counters, label="early")[0]


def test_shared_mix_composes_with_packed_routing_on_gen2() -> None:
    parent = Qwen4MegakernelPolicy(
        moe_backend="sm120_megamoe_asymmetric",
        hc_backend="sm120_hc_2bar_persistent",
        gated_outproj_backend="sm120_gated_outproj_v2",
    )
    hc = parent.model_copy(update={"hc_backend": "sm120_hc_2bar_shared_mix"})
    moe = parent.model_copy(update={"moe_backend": "sm120_megamoe_packed"})
    assert qwen4_family_candidates(parent, "hyperconnection").count(hc) == 1
    assert hc not in qwen4_family_candidates(hc, "hyperconnection")
    assert parent in qwen4_family_candidates(hc, "hyperconnection")
    combined = hc.model_copy(update={"moe_backend": moe.moe_backend})
    proposals = compose_qwen4_proposals(
        parent,
        [
            {"family": "hyperconnection", "policy": hc.model_dump(), "predicted_saving_us": 1},
            {"family": "moe_sublayer", "policy": moe.model_dump(), "predicted_saving_us": 2},
        ],
    )
    assert proposals == [combined, moe, hc]
    reports = verify_policy_megakernels(combined)
    assert "sm120_hc_2bar_kernel" in reports
    assert "sm120_qwen4_megamoe_asymmetric_kernel" in reports
    assert all(report.verified for report in reports.values())


def test_packed_component_win_does_not_replace_gen2_on_small_model_gain(tmp_path: Path) -> None:
    parent = Qwen4MegakernelPolicy(
        moe_backend="sm120_megamoe_asymmetric",
        hc_backend="sm120_hc_2bar_persistent",
        gated_outproj_backend="sm120_gated_outproj_v2",
    )
    path = tmp_path / "parent.json"
    path.write_text(parent.model_dump_json())
    evo = FakeQwen4Evolution(
        make_qwen4_cfg(tmp_path, cycles=1, initial_policy_path=path, parent_run="gen2")
    )
    report = evo.run()
    child = parent.model_copy(update={"moe_backend": "sm120_megamoe_packed"})
    assert [seed for _, _, key, seed in evo.micro_calls if key == child.key] == [31, 73]
    assert evo.model_calls == [(parent.key, child.key)]
    assert report["deployment_approved"] is False
    assert report["approved_incumbent"] == parent.model_dump()


def test_qsa_projection_uses_same_stream_successor_before_duration() -> None:
    gemv = "internal::gemvx::kernel<int>"
    prep = "void sglang::qsa_index_q_prep_kernel<bf16>"
    events = [
        {"cat": "kernel", "tid": 2, "ts": 5, "name": prep},
        {"cat": "kernel", "tid": 2, "ts": 1, "name": gemv},
        {"cat": "kernel", "tid": 3, "ts": 2, "name": gemv},
        {"cat": "kernel", "tid": 2, "pid": 1, "ts": 3, "name": "unrelated"},
        {"cat": "cpu_op", "tid": 2, "ts": 4, "name": "unrelated"},
    ]
    assert kernel_successors(events) == {1: prep}
    for duration in (5.0, 17.2, 260.0):
        assert classify_kernel_family(gemv, duration, next_kernel=prep) == "qsa_index_proj"
    assert classify_kernel_family(gemv, 10, False) == "other_runtime_ops"
    assert classify_kernel_family(gemv, 10, next_kernel="grouped_gemma_rmsnorm_kernel") == "other_runtime_ops"
    assert classify_kernel_family(gemv, 90, next_kernel="softcap_inplace_logits_kernel") == "lm_head_projection"


def test_lm_head_and_greedy_reduction_have_separate_profile_buckets() -> None:
    gemv = "std::enable_if<!(false), void>::type internal::gemvx::kernel<int, int>"
    argmax = "void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::ArgMaxOps<float>>>"
    assert classify_kernel_family(gemv, 771.57) == "lm_head_projection"
    assert classify_kernel_family(gemv, 17.2) == "attn_gated_outproj"
    assert classify_kernel_family(argmax, 6.06) == "greedy_argmax"
    assert classify_kernel_family("at::native::reduce_kernel<sum_functor<float>>", 6.06) != "greedy_argmax"
    assert classify_kernel_family("sglang::fast_topk_detail::fast_topk_kernel", 6.06) != "greedy_argmax"


def test_ordered_qwen4_targets_uses_measured_cost_and_excludes_unsupported() -> None:
    families = [
        {"name": "qsa_sparse_attn_indexer", "supported": False, "total_us": 99999.0, "share": 0.50},
        {"name": "gdn_wide_inproj", "supported": True, "total_us": 39000.0, "share": 0.19},
        {"name": "moe_sublayer", "supported": True, "total_us": 95000.0, "share": 0.47},
        {"name": "hyperconnection", "supported": True, "total_us": 400.0, "share": 0.002},
    ]
    targets = ordered_qwen4_targets(families, min_share=0.03)
    assert [t["name"] for t in targets] == ["moe_sublayer", "gdn_wide_inproj"]


def test_megaverify_gate_blocks_unverified_megakernel_before_gpu_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_verify(policy: Qwen4MegakernelPolicy) -> dict[str, VerificationReport]:
        if policy.moe_backend != "stock_cutlass":
            return {
                "sm120_qwen4_megamoe_kernel": VerificationReport(
                    kernel_name="sm120_qwen4_megamoe_kernel",
                    verified=False,
                    num_tasks=4,
                    num_links=2,
                    traced_accesses=32,
                    max_abs_error=0.0,
                    max_rel_error=0.0,
                    reasons=["Simulated permission race on ws_router_logits"],
                )
            }
        return {}

    monkeypatch.setattr(
        "evolith.lab.qwen4_megakernel.verify_policy_megakernels", fake_verify
    )
    evo = FakeQwen4Evolution(
        make_qwen4_cfg(tmp_path, cycles=1, families_per_cycle=1)
    )
    rep = evo.run()
    assert rep["deployment_approved"] is False
    assert rep["evaluations_spent"] == 0
    assert evo.micro_calls == []
    trials = rep["cycles"][0]["micro_trials"]
    assert len(trials) == 2
    assert all(t["stage"] == "megaverify_gate" and t["accepted"] is False for t in trials)
    assert "Simulated permission race" in trials[0]["reasons"][0]


def test_fresh_seed_confirmation_full_model_abba_promotion_and_capability_gaps(
    tmp_path: Path,
) -> None:
    evo = FakeQwen4Evolution(make_qwen4_cfg(tmp_path, evaluations=20, families_per_cycle=5, min_share=0.004))
    rep = evo.run()

    assert rep["deployment_approved"] is True
    assert rep["status"] == "promoted"
    assert rep["approved_incumbent"] == {
        "version": 1,
        "moe_backend": "sm120_megamoe_asymmetric",
        "hc_backend": "sm120_hc_2bar_persistent",
        "wide_gemv_backend": "stock_cublas",
        "gated_outproj_backend": "sm120_gated_outproj_v2",
        "qsa_index_backend": "sm120_qsa_index_gemv",
    }
    # Cycle 0 observed stock baseline; Cycle 1 re-observed the newly promoted incumbent!
    assert evo.observed_policies[0] == Qwen4MegakernelPolicy().key
    assert (
        evo.observed_policies[1]
        == "moe:sm120_megamoe_asymmetric|hc:sm120_hc_2bar_persistent|gemv:stock_cublas|outp:sm120_gated_outproj_v2|qidx:sm120_qsa_index_gemv"
    )
    # Capability gaps are explicitly preserved
    gaps = [g["name"] for g in rep["cycles"][0]["capability_gaps"]]
    assert gaps == ["gdn_recurrence_conv", "qsa_sparse_attn_indexer"]

    moe_seeds = [s for fam, _, _, s in evo.micro_calls if fam == "moe_sublayer"]
    hc_seeds = [s for fam, _, _, s in evo.micro_calls if fam == "hyperconnection"]
    gemv_seeds = [
        s
        for fam, inc_k, cnd, s in evo.micro_calls
        if fam == "gdn_wide_inproj" and inc_k == Qwen4MegakernelPolicy().key and "r1" in cnd
    ]
    assert moe_seeds[:2] == [31, 73]
    assert hc_seeds[:2] == [31, 73]
    assert gemv_seeds == [31]
    assert 73 not in [s for fam, _, _, s in evo.micro_calls if fam == "gdn_wide_inproj"]

    # Approved policy JSON and append-only SQLite RunStore record exist
    approved_file = tmp_path / "results" / rep["run_id"] / "approved-qwen4-megakernel-policy.json"
    assert approved_file.is_file()
    assert json.loads(approved_file.read_text()) == rep["approved_incumbent"]
    stored = RunStore(tmp_path / "results" / "runs.sqlite3").list()
    assert any(r["run_id"] == rep["run_id"] and r["kind"] == "qwen4_sm120_megakernel" for r in stored)


def test_gen2_lineage_continuation_from_gen1_approved_policy(tmp_path: Path) -> None:
    gen1_path = tmp_path / "gen1-approved.json"
    gen1_path.write_text(
        json.dumps(
            {
                "version": 1,
                "moe_backend": "sm120_megamoe_persistent",
                "hc_backend": "sm120_hc_fused_persistent",
                "wide_gemv_backend": "stock_cublas",
            }
        )
    )
    evo = FakeQwen4Evolution(
        make_qwen4_cfg(
            tmp_path,
            cycles=2,
            evaluations=20,
            families_per_cycle=5,
            min_share=0.005,
            initial_policy_path=gen1_path,
            parent_run="20261217T121228Z-40e935e89d69",
        )
    )
    rep = evo.run()
    assert rep["deployment_approved"] is True
    assert rep["parent_run"] == "20261217T121228Z-40e935e89d69"
    assert rep["lineage"][0]["source"] == "initial_policy"
    assert rep["lineage"][0]["parent_run"] == "20261217T121228Z-40e935e89d69"
    assert rep["initial_incumbent"]["moe_backend"] == "sm120_megamoe_persistent"
    assert rep["approved_incumbent"]["moe_backend"] == "sm120_megamoe_asymmetric"
    assert rep["approved_incumbent"]["hc_backend"] == "sm120_hc_2bar_persistent"
    assert rep["approved_incumbent"]["gated_outproj_backend"] == "sm120_gated_outproj_v2"
    assert rep["approved_incumbent"]["qsa_index_backend"] == "sm120_qsa_index_gemv"


def test_compose_proposals_fallback_when_combined_fails(tmp_path: Path) -> None:
    inc = Qwen4MegakernelPolicy()
    winners = [
        {
            "family": "hyperconnection",
            "policy": inc.model_copy(update={"hc_backend": "sm120_hc_fused_persistent"}).model_dump(),
            "predicted_saving_us": 14_000.0,
        },
        {
            "family": "moe_sublayer",
            "policy": inc.model_copy(update={"moe_backend": "sm120_megamoe_persistent"}).model_dump(),
            "predicted_saving_us": 72_000.0,
        },
        {
            "family": "moe_sublayer",
            "policy": inc.model_copy(update={"moe_backend": "sm120_megamoe_asymmetric"}).model_dump(),
            "predicted_saving_us": 76_000.0,
        },
    ]
    props = compose_qwen4_proposals(inc, winners)
    assert [p.key for p in props] == [
        "moe:sm120_megamoe_asymmetric|hc:sm120_hc_fused_persistent|gemv:stock_cublas|outp:stock_separate|qidx:stock_cublas",
        "moe:sm120_megamoe_asymmetric|hc:stock_3kernel|gemv:stock_cublas|outp:stock_separate|qidx:stock_cublas",
        "moe:sm120_megamoe_persistent|hc:stock_3kernel|gemv:stock_cublas|outp:stock_separate|qidx:stock_cublas",
        "moe:stock_cutlass|hc:sm120_hc_fused_persistent|gemv:stock_cublas|outp:stock_separate|qidx:stock_cublas",
    ]

    evo = FakeQwen4Evolution(
        make_qwen4_cfg(tmp_path, cycles=1), combined_fails_tokens=True
    )
    rep = evo.run()
    assert rep["deployment_approved"] is True
    assert rep["approved_incumbent"]["moe_backend"] == "sm120_megamoe_asymmetric"
    assert rep["approved_incumbent"]["hc_backend"] == "stock_3kernel"
    assert len(rep["cycles"][0]["model_trials"]) == 2
    assert rep["cycles"][0]["model_trials"][0]["verdict"]["approved"] is False
    assert rep["cycles"][0]["model_trials"][1]["verdict"]["approved"] is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"confirm_seed73": False},
        {"tokens_match": False},
        {"dispatch_nonzero": False},
        {"model_faster": False},
    ],
)
def test_rejected_candidates_never_replace_incumbent(
    tmp_path: Path, kwargs: dict
) -> None:
    evo = FakeQwen4Evolution(make_qwen4_cfg(tmp_path, cycles=1), **kwargs)
    rep = evo.run()
    assert rep["deployment_approved"] is False
    assert rep["approved_incumbent"] == Qwen4MegakernelPolicy().model_dump()
    if kwargs.get("confirm_seed73") is False:
        assert evo.model_calls == []


def test_p0_full_model_gate_rejects_missing_incumbent_or_partial_candidate_dispatches() -> None:
    inc = Qwen4MegakernelPolicy(
        moe_backend="sm120_megamoe_persistent",
        hc_backend="sm120_hc_fused_persistent",
    )
    cand = Qwen4MegakernelPolicy(
        moe_backend="sm120_megamoe_asymmetric",
        hc_backend="sm120_hc_2bar_persistent",
        gated_outproj_backend="sm120_gated_outproj_v2",
    )
    toks = [198] * 64
    good_inc_c = {
        "arm": 0,
        "megamoe": 2520,
        "hc_fused": 5103,
        "wide_gemv": 0,
        "gated_outproj": 0,
        "qsa_index": 0,
    }
    good_cnd_c = {
        "arm": 1,
        "megamoe": 2520,
        "hc_fused": 5103,
        "wide_gemv": 0,
        "gated_outproj": 2520,
        "qsa_index": 0,
    }
    base_raw = {
        "incumbent_decode_us": [365_000.0] * 5,
        "candidate_decode_us": [350_000.0] * 5,
        "incumbent_median_tok_s": 172.60,
        "candidate_median_tok_s": 180.00,
        "tokens_identical": True,
        "candidate_dispatch_counts": dict(good_cnd_c),
        "pairs": [
            {
                "pair": i,
                "incumbent_token_ids": list(toks),
                "candidate_token_ids": list(toks),
                "incumbent_counters": dict(good_inc_c),
                "candidate_counters": dict(good_cnd_c),
            }
            for i in range(5)
        ],
    }

    ok_res = evaluate_full_model_abba(
        base_raw, inc, cand, model_pairs=5, decode_tokens=64
    )
    assert ok_res["approved"] is True
    assert ok_res["dispatched"] is True

    # Attack 1 (P0 reproduction): zero incumbent dispatches while final candidate dispatches
    zero_inc_raw = json.loads(json.dumps(base_raw))
    for p in zero_inc_raw["pairs"]:
        p["incumbent_counters"]["megamoe"] = 0
        p["incumbent_counters"]["hc_fused"] = 0
    res1 = evaluate_full_model_abba(
        zero_inc_raw, inc, cand, model_pairs=5, decode_tokens=64
    )
    assert res1["approved"] is False
    assert res1["dispatched"] is False
    assert any("pair[0].incumbent" in r for r in res1["reasons"])

    # Attack 2 (P0 reproduction): 4 of 5 candidate runs have 0 dispatches; only final run > 0
    partial_cnd_raw = json.loads(json.dumps(base_raw))
    for p in partial_cnd_raw["pairs"][:4]:
        p["candidate_counters"]["gated_outproj"] = 0
    res2 = evaluate_full_model_abba(
        partial_cnd_raw, inc, cand, model_pairs=5, decode_tokens=64
    )
    assert res2["approved"] is False
    assert res2["dispatched"] is False
    assert any("pair[3].candidate" in r for r in res2["reasons"])

    # Attack 3: stock backend unexpectedly executes megakernel (arm leak / wrong arm)
    leaked_stock_raw = json.loads(json.dumps(base_raw))
    leaked_stock_raw["pairs"][2]["incumbent_counters"]["gated_outproj"] = 2520
    res3 = evaluate_full_model_abba(
        leaked_stock_raw, inc, cand, model_pairs=5, decode_tokens=64
    )
    assert res3["approved"] is False
    assert res3["dispatched"] is False
    assert any("stock gated_outproj_backend" in r for r in res3["reasons"])

    # Attack 4: truncated pairs list
    truncated_raw = json.loads(json.dumps(base_raw))
    truncated_raw["pairs"] = truncated_raw["pairs"][:4]
    with pytest.raises(ValueError, match="requires exactly 5 pairs"):
        evaluate_full_model_abba(
            truncated_raw, inc, cand, model_pairs=5, decode_tokens=64
        )


def test_p1_moe_and_micro_correctness_gate_rejects_wrong_magnitude_and_fp64_drift() -> None:
    rng = np.random.default_rng(20261218)
    ref64 = rng.normal(0.0, 0.4, size=(2048,))
    # Realistic NVFP4 4-bit quantized incumbent & candidate (small quantization error vs FP64)
    inc = ref64 + rng.normal(0.0, 0.025, size=(2048,))
    cnd_good = inc + rng.normal(0.0, 0.001, size=(2048,))

    good_metrics = compute_micro_accuracy_metrics(
        cnd_good,
        inc,
        ref64,
        family="moe_sublayer",
        immutable_ok=True,
        finite_ok=True,
    )
    assert good_metrics["correct"] is True
    ctrl_ok, ctrl_reasons = evaluate_micro_correctness(good_metrics, "moe_sublayer")
    assert ctrl_ok is True and ctrl_reasons == []

    # Attack 1 (P1 reproduction): candidate scales output by 1.08x (cosine == 1.0 vs incumbent!)
    cnd_scaled = inc * 1.08
    scaled_metrics = compute_micro_accuracy_metrics(
        cnd_scaled,
        inc,
        ref64,
        family="moe_sublayer",
        immutable_ok=True,
        finite_ok=True,
    )
    assert float(scaled_metrics["cos_vs_incumbent"]) > 0.999999
    assert scaled_metrics["correct"] is False
    ctrl_scaled_ok, ctrl_scaled_reasons = evaluate_micro_correctness(
        scaled_metrics, "moe_sublayer"
    )
    assert ctrl_scaled_ok is False
    assert any("rel_l2_vs_incumbent" in r or "max_abs_vs_incumbent" in r for r in ctrl_scaled_reasons)

    # Attack 2: both incumbent and candidate share a 2.0x scale bug vs independent FP64 ref
    both_bad = ref64 * 2.0
    fp64_drift_metrics = compute_micro_accuracy_metrics(
        both_bad,
        both_bad,
        ref64,
        family="moe_sublayer",
        immutable_ok=True,
        finite_ok=True,
    )
    assert float(fp64_drift_metrics["max_abs_vs_incumbent"]) == 0.0
    assert fp64_drift_metrics["correct"] is False
    ctrl_fp64_ok, ctrl_fp64_reasons = evaluate_micro_correctness(
        fp64_drift_metrics, "moe_sublayer"
    )
    assert ctrl_fp64_ok is False
    assert any("norm_ratio_vs_fp64" in r or "rel_l2_vs_fp64" in r for r in ctrl_fp64_reasons)


def test_p1_container_and_shm_ipc_isolation(tmp_path: Path) -> None:
    evo = Qwen4MegakernelEvolution(make_qwen4_cfg(tmp_path))
    docker_cmd = evo._docker_run_script(
        cname="evolith-test-container",
        remote_dir="/tmp/evolith-qwen4-sm120/run1",
        remote_cache="/tmp/evolith-qwen4-sm120/jit_cache",
        worker_args="abba --pairs 5",
    )
    assert "--network=none" in docker_cmd
    assert "--ipc=private" in docker_cmd
    assert "--shm-size=16g" in docker_cmd
    assert "--ipc=host" not in docker_cmd
    assert f"EVOLITH_QWEN4_RUN_ID={evo.run_id}" in docker_cmd

    shm_root = tmp_path / "shm"
    work_root = tmp_path / "work"
    shm_root.mkdir()
    work_root.mkdir()

    with (
        IsolatedWorkerIPC("abba", shm_base=str(shm_root), tmp_base=str(work_root)) as ipc_a,
        IsolatedWorkerIPC("abba", shm_base=str(shm_root), tmp_base=str(work_root)) as ipc_b,
    ):
        assert ipc_a.shm_path != ipc_b.shm_path
        assert ipc_a.site_dir != ipc_b.site_dir
        assert stat.S_IMODE(os.stat(ipc_a.shm_dir).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(ipc_a.shm_path).st_mode) == 0o600

        # Exclusive creation must refuse overwriting an existing SHM control file
        with pytest.raises(FileExistsError):
            init_control_shm(ipc_a.shm_path)

        write_control_arm(ipc_a.shm_path, 1, reset_counters=True)
        write_control_arm(ipc_b.shm_path, 0, reset_counters=True)
        assert read_control_counters(ipc_a.shm_path)["arm"] == 1
        assert read_control_counters(ipc_b.shm_path)["arm"] == 0
        dir_a, dir_b = ipc_a.shm_dir, ipc_b.shm_dir

    assert not os.path.exists(dir_a)
    assert not os.path.exists(dir_b)


def test_sm120_grid_barrier_epoch_enforces_gpu_scope_producer_and_consumer_fences() -> None:
    from evolith.lab.qwen4_megakernel_worker import CUDA_EXTENSION_NAME, CUDA_SOURCE

    assert CUDA_EXTENSION_NAME == "evolith_sm120_qwen4_ext_v18"
    start = CUDA_SOURCE.index("void grid_barrier_epoch(")
    end = CUDA_SOURCE.index("\n}", start) + 2
    body = CUDA_SOURCE[start:end]
    first_sync = body.index("__syncthreads();")
    second_sync = body.rindex("__syncthreads();")
    assert 'fence.acq_rel.gpu' in body[:first_sync]
    assert 'fence.acq_rel.gpu' in body[second_sync:]


def test_gen3_published_pair_evidence_replays_against_gen2() -> None:
    root = Path(__file__).resolve().parents[1] / "docs/benchmarks/qwen4-sm120-megakernel-gen3"
    parent = Qwen4MegakernelPolicy.model_validate_json((root / "gen2-policy.json").read_text())
    child = Qwen4MegakernelPolicy.model_validate_json((root / "gen3-policy.json").read_text())
    pairs = json.loads((root / "abba.json").read_text())
    assert pairs["incumbent_policy"] == parent.model_dump()
    assert pairs["candidate_policy"] == child.model_dump()
    assert [p["order"] for p in pairs["pairs"]] == ["AB", "BA", "AB", "BA", "AB"]
    result = evaluate_full_model_abba(pairs, parent, child, model_pairs=5, decode_tokens=64)
    assert result["approved"] and result["tokens_identical"] and result["dispatched"]
    assert result["timing"] == pairs["timing"]
    assert result["timing"]["lower_bound"] == pytest.approx(1.03952, abs=1e-5)


def test_gen4_archived_timing_and_token_parity_against_gen3() -> None:
    # The isolated experiment extended the policy schema. Replay the timing
    # gate directly so the research backends stay outside the controller.
    root = Path(__file__).resolve().parents[1] / "docs/benchmarks"
    parent = json.loads((root / "qwen4-sm120-megakernel-gen3/gen3-policy.json").read_text())
    raw = json.loads((root / "qwen4-sm120-megakernel-gen4/abba.json").read_text())
    assert raw["incumbent_policy"] == parent | {"state_backend": "stock"}
    assert raw["candidate_policy"] == parent | {
        "state_backend": "vsplit_8",
        "moe_backend": "sm120_megamoe_shl2_down",
    }
    pairs = raw["pairs"]
    assert [p["order"] for p in pairs] == ["AB", "BA", "AB", "BA", "AB"]
    tokens = pairs[0]["incumbent_token_ids"]
    assert len(tokens) == 64
    for pair in pairs:
        assert pair["candidate_token_ids"] == pair["incumbent_token_ids"] == tokens
        assert pair["candidate_counters"]["state_count"] == 1890
        assert pair["incumbent_counters"]["state_count"] == 0
        assert pair["candidate_counters"]["megamoe"] == pair["incumbent_counters"]["megamoe"] == 2520
    result = decide(
        raw["incumbent_decode_us"], raw["candidate_decode_us"], min_gain=0.03, max_cv=0.10, seed=0
    )
    assert result.model_dump() == raw["timing"]
    assert result.lower_bound == pytest.approx(1.01466, abs=1e-5)
    assert not result.accepted and not raw["approved"]


def test_qwen4_megakernel_worker_runs_standalone_in_synced_remote_dir(tmp_path: Path) -> None:
    """Simulates remote `/work` rsync copy without `evolith` installed on sys.path."""
    import shutil
    import subprocess
    import sys

    lab_dir = Path(__file__).resolve().parents[1] / "src/evolith/lab"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    shutil.copy2(lab_dir / "qwen4_megakernel_worker.py", work_dir / "qwen4_megakernel_worker.py")
    shutil.copy2(lab_dir / "_qwen4_megakernel_cmds.py", work_dir / "_qwen4_megakernel_cmds.py")
    shutil.copytree(lab_dir / "qwen4_megakernel_csrc", work_dir / "qwen4_megakernel_csrc")

    probe = (
        f"import sys; sys.path.insert(0, {str(work_dir)!r})\n"
        "import qwen4_megakernel_worker as w\n"
        "assert 'grid_barrier_epoch' in w.CUDA_SOURCE\n"
        "cmds = w._cmds_mod()\n"
        "assert callable(cmds.cmd_prepare) and callable(cmds.cmd_abba)\n"
        "print(cmds.__file__)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"standalone worker probe failed:\n{proc.stderr}"
    assert Path(proc.stdout.strip()).resolve() == (work_dir / "_qwen4_megakernel_cmds.py").resolve()


def test_controller_fingerprint_tracks_all_worker_artifacts_and_fails_if_missing(
    tmp_path: Path,
) -> None:
    import shutil

    from evolith.lab.qwen4_megakernel import Qwen4MegakernelEvolution

    lab_dir = Path(__file__).resolve().parents[1] / "src/evolith/lab"
    work_dir = tmp_path / "lab_copy"
    work_dir.mkdir()
    shutil.copy2(lab_dir / "qwen4_megakernel_worker.py", work_dir / "qwen4_megakernel_worker.py")
    shutil.copy2(lab_dir / "_qwen4_megakernel_cmds.py", work_dir / "_qwen4_megakernel_cmds.py")
    shutil.copytree(lab_dir / "qwen4_megakernel_csrc", work_dir / "qwen4_megakernel_csrc")

    runner = Qwen4MegakernelEvolution.__new__(Qwen4MegakernelEvolution)
    runner.worker_path = work_dir / "qwen4_megakernel_worker.py"
    base_fp = runner._controller_fingerprint()

    # Mutating each of the 4 worker artifacts individually must change the controller fingerprint.
    for rel in (
        "qwen4_megakernel_worker.py",
        "_qwen4_megakernel_cmds.py",
        "qwen4_megakernel_csrc/kernels_part1.cuh",
        "qwen4_megakernel_csrc/kernels_part2.cuh",
    ):
        target = work_dir / rel
        original = target.read_bytes()
        try:
            target.write_bytes(original + b"\n// mutation\n")
            assert runner._controller_fingerprint() != base_fp, (
                f"controller fingerprint did not change when {rel} was modified"
            )
        finally:
            target.write_bytes(original)
    assert runner._controller_fingerprint() == base_fp

    # Missing any split artifact must fail-stop immediately.
    (work_dir / "qwen4_megakernel_csrc/kernels_part2.cuh").unlink()
    with pytest.raises(FileNotFoundError, match="kernels_part2.cuh"):
        runner._controller_fingerprint()
