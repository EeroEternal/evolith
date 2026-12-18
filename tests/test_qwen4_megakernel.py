import json
from pathlib import Path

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
    ordered_qwen4_targets,
    qwen4_family_candidates,
    verify_policy_megakernels,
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
            if policy.moe_backend == "sm120_megamoe_asymmetric"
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
        }
        hc_cost = {
            "stock_3kernel": 18.55,
            "sm120_hc_fused_persistent": 12.56,
            "sm120_hc_2bar_persistent": 11.81,
        }
        outp_cost = {
            "stock_separate": 17.04,
            "sm120_gated_outproj_v2": 14.75,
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
        timing = decide(inc_us, cnd_us, min_gain=0.03, max_cv=0.10, seed=seed)
        return {
            "family": family,
            "seed": seed,
            "correct": True,
            "incumbent_us": inc_us,
            "candidate_us": cnd_us,
            "timing": timing.model_dump(),
        }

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
        timing = decide(inc_us, cnd_us, min_gain=0.03, max_cv=0.10, seed=0)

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

        cnt = 2520 if self.dispatch_nonzero else 0
        counts = {
            "megamoe": cnt if candidate.moe_backend != "stock_cutlass" else 0,
            "hc_fused": cnt if candidate.hc_backend != "stock_3kernel" else 0,
            "wide_gemv": cnt if candidate.wide_gemv_backend != "stock_cublas" else 0,
            "gated_outproj": cnt if candidate.gated_outproj_backend != "stock_separate" else 0,
            "qsa_index": cnt if candidate.qsa_index_backend != "stock_cublas" else 0,
        }
        dispatched = True
        if candidate.moe_backend != "stock_cutlass":
            dispatched = dispatched and counts["megamoe"] > 0
        if candidate.hc_backend != "stock_3kernel":
            dispatched = dispatched and counts["hc_fused"] > 0
        if candidate.wide_gemv_backend != "stock_cublas":
            dispatched = dispatched and counts["wide_gemv"] > 0
        if candidate.gated_outproj_backend != "stock_separate":
            dispatched = dispatched and counts["gated_outproj"] > 0
        if candidate.qsa_index_backend != "stock_cublas":
            dispatched = dispatched and counts["qsa_index"] > 0

        reasons = list(timing.reasons)
        if not tok_ok:
            reasons.append("Generated 64-token greedy outputs differed from incumbent.")
        if not dispatched:
            reasons.append("Candidate megakernel dispatch counter was zero.")

        return {
            "incumbent_decode_us": inc_us,
            "candidate_decode_us": cnd_us,
            "incumbent_median_tok_s": round(63.0 / (inc_val * 1e-6), 2),
            "candidate_median_tok_s": round(63.0 / (cnd_val * 1e-6), 2),
            "candidate_dispatch_counts": counts,
            "timing": timing.model_dump(),
            "tokens_identical": tok_ok,
            "dispatched": dispatched,
            "approved": timing.accepted and tok_ok and dispatched,
            "reasons": reasons,
            "pairs": [
                {
                    "pair": i,
                    "incumbent_token_ids": inc_toks,
                    "candidate_token_ids": cnd_toks,
                }
                for i in range(self.config.model_pairs)
            ],
        }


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
