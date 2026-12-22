"""Phase 2 (issue #37): Hypothesis property-based & stateful tests for trusted gates and archive."""

from __future__ import annotations

import json
import math
import statistics
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from evolith.xengine.archive import XEngineArchive, compute_patch_stack_hash
from evolith.xengine.gates import (
    compute_paired_round_stats,
    evaluate_candidate,
    evaluate_screen,
    validate_monotonic_gate_contract,
)
from evolith.xengine.task import CandidateStatus, PrecisionTrack, TierMetric, XEngineRSITask


def _write_clean_parity(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "triton_recompilations": 0,
                "chunked_schedule": {
                    "prefill_steps": 4,
                    "decode_steps": 64,
                    "chunked_prefill_steps": 4,
                    "decode_steps_with_partial_prefill": 3,
                    "max_active_sequences": 5,
                },
                "cases": [
                    {
                        "name": "prime_squares_table",
                        "single_match": {"exact_token_match_rate": 1.0},
                        "batched_match": {"exact_token_match_rate": 1.0},
                        "chunked_match": {"exact_token_match_rate": 1.0},
                        "reference_lossless_match": True,
                        "max_cross_mode_logit_diff": 0.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _make_task(tmp_path: Path, labels: tuple[str, ...], repeats: int, **overrides: object) -> XEngineRSITask:
    verify_tiers = ";".join(f"{lbl}:4:16:512:64" for lbl in labels)
    vals: dict[str, object] = {
        "project_root": tmp_path,
        "source_repo": tmp_path / "src",
        "screen_tiers": "screen_t0:1:8:512:64",
        "verify_tiers": verify_tiers,
        "repeats": repeats,
        "min_geomean_gain": 0.03,
        "min_paired_se_z": 0.0,
        "max_tier_cv": 0.25,
    }
    vals.update(overrides)
    return XEngineRSITask(**vals)  # type: ignore[arg-type]


def _build_clean_metrics(
    labels: tuple[str, ...],
    repeats: int,
    base_tp: float,
    gain_mult: float,
) -> tuple[dict[str, list[TierMetric]], dict[str, list[TierMetric]]]:
    baseline: dict[str, list[TierMetric]] = {}
    candidate: dict[str, list[TierMetric]] = {}
    for idx, lbl in enumerate(labels):
        tier_base = base_tp * (1.0 + 0.05 * idx)
        baseline[lbl] = [
            TierMetric(
                label=lbl,
                repeat=r,
                output_throughput_tok_s=tier_base + 0.01 * r,
                median_ttft_ms=100.0,
                mean_tpot_ms=10.0,
                p99_itl_ms=20.0,
                idle_kv_cache_usage=0.0,
            )
            for r in range(repeats)
        ]
        candidate[lbl] = [
            TierMetric(
                label=lbl,
                repeat=r,
                output_throughput_tok_s=(tier_base + 0.01 * r) * gain_mult,
                median_ttft_ms=98.0,
                mean_tpot_ms=9.8,
                p99_itl_ms=19.5,
                idle_kv_cache_usage=0.0,
            )
            for r in range(repeats)
        ]
    return baseline, candidate


# ---------------------------------------------------------------------------
# Property 1: evaluate_candidate ALWAYS fails closed on malformed/incomplete evidence
# ---------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    n_tiers=st.integers(min_value=1, max_value=3),
    repeats=st.integers(min_value=2, max_value=5),
    role=st.sampled_from(("baseline", "candidate")),
    fault=st.sampled_from(
        (
            "drop_repeat",
            "dup_repeat",
            "extra_repeat",
            "drop_tier",
            "extra_tier",
            "nan_throughput",
            "non_positive_ttft",
            "idle_kv_leak",
        )
    ),
    base_tp=st.floats(min_value=50.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
)
def test_evaluate_candidate_fail_closed_property(
    n_tiers: int,
    repeats: int,
    role: str,
    fault: str,
    base_tp: float,
) -> None:
    labels = tuple(f"tier_{i}" for i in range(n_tiers))
    with tempfile.TemporaryDirectory(prefix="pbt_gates_fc_") as td:
        tmp = Path(td)
        task = _make_task(tmp, labels, repeats)
        parity = _write_clean_parity(tmp / "parity.json")
        baseline, candidate = _build_clean_metrics(labels, repeats, base_tp, gain_mult=1.10)

        # Sanity: clean fixture passes before fault injection.
        clean_dec = evaluate_candidate(baseline, candidate, parity, task)
        assert clean_dec.accepted is True

        target_map = baseline if role == "baseline" else candidate
        lbl0 = labels[0]
        if fault == "drop_repeat":
            target_map[lbl0].pop()
        elif fault == "dup_repeat":
            target_map[lbl0][-1] = target_map[lbl0][0].model_copy()
        elif fault == "extra_repeat":
            target_map[lbl0].append(target_map[lbl0][0].model_copy(update={"repeat": repeats}))
        elif fault == "drop_tier":
            del target_map[lbl0]
        elif fault == "extra_tier":
            target_map["unconfigured_tier"] = [
                m.model_copy(update={"label": "unconfigured_tier"}) for m in target_map[lbl0]
            ]
        elif fault == "nan_throughput":
            target_map[lbl0][0] = target_map[lbl0][0].model_copy(
                update={"output_throughput_tok_s": float("nan")}
            )
        elif fault == "non_positive_ttft":
            target_map[lbl0][0] = target_map[lbl0][0].model_copy(update={"median_ttft_ms": 0.0})
        elif fault == "idle_kv_leak":
            # idle_kv_cache_usage is enforced on candidate rows
            candidate[lbl0][0] = candidate[lbl0][0].model_copy(update={"idle_kv_cache_usage": 0.01})

        dec = evaluate_candidate(baseline, candidate, parity, task)
        assert dec.accepted is False
        assert len(dec.reasons) >= 1


# ---------------------------------------------------------------------------
# Property 2: Metamorphic throughput scaling & repeat-order permutation invariance
# ---------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    repeats=st.integers(min_value=2, max_value=5),
    scale=st.floats(min_value=0.05, max_value=100.0, allow_nan=False, allow_infinity=False),
    gain_mult=st.floats(min_value=0.90, max_value=1.25, allow_nan=False, allow_infinity=False),
    data=st.data(),
)
def test_evaluate_candidate_metamorphic_scaling_and_permutation_invariance(
    repeats: int,
    scale: float,
    gain_mult: float,
    data: st.DataObject,
) -> None:
    labels = ("tier_a", "tier_b")
    with tempfile.TemporaryDirectory(prefix="pbt_gates_meta_") as td:
        tmp = Path(td)
        task = _make_task(tmp, labels, repeats, min_paired_se_z=1.5)
        parity = _write_clean_parity(tmp / "parity.json")

        baseline: dict[str, list[TierMetric]] = {}
        candidate: dict[str, list[TierMetric]] = {}
        for lbl in labels:
            b_tps = data.draw(
                st.lists(
                    st.floats(min_value=100.0, max_value=110.0, allow_nan=False, allow_infinity=False),
                    min_size=repeats,
                    max_size=repeats,
                )
            )
            c_jitters = data.draw(
                st.lists(
                    st.floats(min_value=0.99, max_value=1.01, allow_nan=False, allow_infinity=False),
                    min_size=repeats,
                    max_size=repeats,
                )
            )
            baseline[lbl] = [
                TierMetric(
                    label=lbl,
                    repeat=r,
                    output_throughput_tok_s=b_tps[r],
                    median_ttft_ms=100.0,
                    mean_tpot_ms=10.0,
                    p99_itl_ms=20.0,
                )
                for r in range(repeats)
            ]
            candidate[lbl] = [
                TierMetric(
                    label=lbl,
                    repeat=r,
                    output_throughput_tok_s=b_tps[r] * gain_mult * c_jitters[r],
                    median_ttft_ms=99.0,
                    mean_tpot_ms=9.9,
                    p99_itl_ms=19.8,
                )
                for r in range(repeats)
            ]

        orig = evaluate_candidate(baseline, candidate, parity, task)
        orig_paired = compute_paired_round_stats(baseline, candidate)

        # Metamorphic 1: positive uniform throughput scaling preserves decision & gain & paired z.
        scaled_b = {
            lbl: [
                m.model_copy(update={"output_throughput_tok_s": m.output_throughput_tok_s * scale})
                for m in rows
            ]
            for lbl, rows in baseline.items()
        }
        scaled_c = {
            lbl: [
                m.model_copy(update={"output_throughput_tok_s": m.output_throughput_tok_s * scale})
                for m in rows
            ]
            for lbl, rows in candidate.items()
        }
        scaled = evaluate_candidate(scaled_b, scaled_c, parity, task)
        scaled_paired = compute_paired_round_stats(scaled_b, scaled_c)
        assert scaled.accepted == orig.accepted
        assert math.isclose(scaled.geomean_gain, orig.geomean_gain, rel_tol=1e-9, abs_tol=1e-9)
        assert (orig_paired is None) == (scaled_paired is None)
        if orig_paired is not None and scaled_paired is not None:
            for orig_v, scaled_v in zip(orig_paired, scaled_paired, strict=True):
                assert math.isclose(scaled_v, orig_v, rel_tol=1e-7, abs_tol=1e-9)

        # Metamorphic 2: permuting row order (AB/BA storage order) preserves all outcomes.
        perm_b = {lbl: data.draw(st.permutations(rows)) for lbl, rows in baseline.items()}
        perm_c = {lbl: data.draw(st.permutations(rows)) for lbl, rows in candidate.items()}
        permed = evaluate_candidate(perm_b, perm_c, parity, task)
        perm_paired = compute_paired_round_stats(perm_b, perm_c)
        assert permed.accepted == orig.accepted
        assert math.isclose(permed.geomean_gain, orig.geomean_gain, rel_tol=1e-12, abs_tol=1e-12)
        assert (orig_paired is None) == (perm_paired is None)
        if orig_paired is not None and perm_paired is not None:
            for orig_v, perm_v in zip(orig_paired, perm_paired, strict=True):
                assert math.isclose(perm_v, orig_v, rel_tol=1e-12, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Property 3: validate_monotonic_gate_contract catches EVERY relaxation and accepts tightening
# ---------------------------------------------------------------------------


_LOWER_KEYS = ("repeats", "min_geomean_gain", "min_paired_se_z")
_UPPER_KEYS = (
    "max_tier_throughput_regression",
    "max_ttft_regression",
    "max_tpot_regression",
    "max_p99_itl_regression",
    "max_tier_cv",
    "max_cross_mode_logit_drift",
)
_CEILING_KEYS = ("max_vram_used_mib", "max_p99_itl_ms", "max_ttft_ms")


@st.composite
def _gate_contract_strategy(draw: st.DrawFn) -> dict[str, object]:
    return {
        "repeats": draw(st.integers(min_value=2, max_value=8)),
        "min_geomean_gain": draw(st.floats(min_value=0.01, max_value=0.20, allow_nan=False)),
        "min_paired_se_z": draw(st.floats(min_value=0.5, max_value=4.0, allow_nan=False)),
        "max_tier_throughput_regression": draw(st.floats(min_value=0.01, max_value=0.10, allow_nan=False)),
        "max_ttft_regression": draw(st.floats(min_value=0.01, max_value=0.15, allow_nan=False)),
        "max_tpot_regression": draw(st.floats(min_value=0.01, max_value=0.15, allow_nan=False)),
        "max_p99_itl_regression": draw(st.floats(min_value=0.01, max_value=0.15, allow_nan=False)),
        "max_tier_cv": draw(st.floats(min_value=0.02, max_value=0.20, allow_nan=False)),
        "max_cross_mode_logit_drift": draw(st.floats(min_value=0.01, max_value=0.50, allow_nan=False)),
        "max_vram_used_mib": draw(st.floats(min_value=1024.0, max_value=81920.0, allow_nan=False)),
        "max_p99_itl_ms": draw(st.floats(min_value=10.0, max_value=500.0, allow_nan=False)),
        "max_ttft_ms": draw(st.floats(min_value=50.0, max_value=5000.0, allow_nan=False)),
        "precision_track": PrecisionTrack.LOSSLESS.value,
    }


@settings(max_examples=80, deadline=None)
@given(
    base=_gate_contract_strategy(),
    relax_kind=st.sampled_from(
        ("lower", "upper", "ceiling_raise", "ceiling_remove", "precision_track")
    ),
    data=st.data(),
)
def test_monotonic_gate_contract_property(
    base: dict[str, object],
    relax_kind: str,
    data: st.DataObject,
) -> None:
    # 1. Identical or strictly tightened contract ALWAYS passes.
    tightened = dict(base)
    tightened["repeats"] = int(base["repeats"]) + 1  # type: ignore[arg-type]
    tightened["min_geomean_gain"] = float(base["min_geomean_gain"]) + 0.01  # type: ignore[arg-type]
    tightened["max_tier_cv"] = max(0.0, float(base["max_tier_cv"]) * 0.8)  # type: ignore[arg-type]
    tightened["max_ttft_ms"] = float(base["max_ttft_ms"]) * 0.9  # type: ignore[arg-type]
    ok_same, viol_same = validate_monotonic_gate_contract(base, base)
    assert ok_same and not viol_same
    ok_tight, viol_tight = validate_monotonic_gate_contract(base, tightened)
    assert ok_tight and not viol_tight

    # 2. ANY single-field relaxation ALWAYS fails with explicit violation.
    relaxed = dict(base)
    if relax_kind == "lower":
        k = data.draw(st.sampled_from(_LOWER_KEYS))
        relaxed[k] = float(base[k]) - 0.005 if k != "repeats" else int(base[k]) - 1  # type: ignore[arg-type]
    elif relax_kind == "upper":
        k = data.draw(st.sampled_from(_UPPER_KEYS))
        relaxed[k] = float(base[k]) + 0.005  # type: ignore[arg-type]
    elif relax_kind == "ceiling_raise":
        k = data.draw(st.sampled_from(_CEILING_KEYS))
        relaxed[k] = float(base[k]) + 1.0  # type: ignore[arg-type]
    elif relax_kind == "ceiling_remove":
        k = data.draw(st.sampled_from(_CEILING_KEYS))
        relaxed[k] = None
    else:
        relaxed["precision_track"] = PrecisionTrack.CALIBRATED_LOSSY.value

    ok_relax, viol_relax = validate_monotonic_gate_contract(base, relaxed)
    assert ok_relax is False
    assert len(viol_relax) >= 1


# ---------------------------------------------------------------------------
# Property 4: evaluate_screen CV early-stop & fail-closed truncation property
# ---------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    screen_repeats=st.integers(min_value=2, max_value=5),
    threshold=st.floats(min_value=0.02, max_value=0.40, allow_nan=False),
    data=st.data(),
)
def test_evaluate_screen_cv_and_truncation_property(
    screen_repeats: int,
    threshold: float,
    data: st.DataObject,
) -> None:
    samples = data.draw(
        st.lists(
            st.floats(min_value=20.0, max_value=500.0, allow_nan=False, allow_infinity=False),
            min_size=screen_repeats,
            max_size=screen_repeats,
        )
    )
    cv = statistics.pstdev(samples) / statistics.mean(samples)
    # Skip razor-edge floating equality right on the threshold boundary.
    if abs(cv - threshold) < 1e-6:
        return

    with tempfile.TemporaryDirectory(prefix="pbt_screen_cv_") as td:
        tmp = Path(td)
        task = _make_task(
            tmp,
            ("v0",),
            2,
            screen_repeats=screen_repeats,
            screen_cv_threshold=threshold,
        )
        parity = _write_clean_parity(tmp / "parity.json")
        metrics_path = tmp / "screen.json"
        metrics_path.write_text(
            json.dumps(
                {
                    "tiers": [
                        {
                            "label": "screen_t0",
                            "repeat": r,
                            "output_throughput_tok_s": tp,
                            "median_ttft_ms": 100.0,
                            "mean_tpot_ms": 10.0,
                            "p99_itl_ms": 20.0,
                        }
                        for r, tp in enumerate(samples)
                    ]
                }
            ),
            encoding="utf-8",
        )
        dec = evaluate_screen(metrics_path, parity, task)
        if cv > threshold:
            assert dec.passed is False
            assert any("CV" in r for r in dec.reasons)
        else:
            assert dec.passed is True

        # Truncating below `screen_repeats` ALWAYS fails closed.
        trunc_path = tmp / "screen-trunc.json"
        trunc_path.write_text(
            json.dumps(
                {
                    "tiers": [
                        {
                            "label": "screen_t0",
                            "repeat": r,
                            "output_throughput_tok_s": tp,
                            "median_ttft_ms": 100.0,
                            "mean_tpot_ms": 10.0,
                            "p99_itl_ms": 20.0,
                        }
                        for r, tp in enumerate(samples[:-1])
                    ]
                }
            ),
            encoding="utf-8",
        )
        dec_trunc = evaluate_screen(trunc_path, parity, task)
        assert dec_trunc.passed is False
        assert any("fail-closed" in r for r in dec_trunc.reasons)


# ---------------------------------------------------------------------------
# Property 5: XEngineArchive stateful machine (append-only lineage & monotonicity)
# ---------------------------------------------------------------------------


class XEngineArchiveStateMachine(RuleBasedStateMachine):
    """Stateful PBT verifying append-only archive lineage, incumbent chains, and monotonic gates."""

    def __init__(self) -> None:
        super().__init__()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="pbt_archive_sm_")
        self.archive = XEngineArchive(Path(self._tmpdir.name) / "archive.sqlite3")
        self.upstream_sha = "sha0000"
        self.known_shas: set[str] = {self.upstream_sha}
        self.gate_contract: dict[str, object] = {
            "repeats": 4,
            "min_geomean_gain": 0.03,
            "min_paired_se_z": 2.0,
            "max_tier_cv": 0.10,
            "precision_track": PrecisionTrack.LOSSLESS.value,
        }
        self.non_override_contracts: list[dict[str, object]] = [dict(self.gate_contract)]
        self.cand_counter = 0
        self.sha_counter = 0
        self.prev_counts = (0, 0, 0, 0)
        self.initial_anchor_id: int | None = None

        anchor = self.archive.ensure_initial_anchor(
            upstream_sha=self.upstream_sha,
            gate_contract_sha256="gate-init",
            gate_contract_json=json.dumps(self.gate_contract, sort_keys=True),
        )
        self.initial_anchor_id = int(anchor["incumbent_id"])

    def teardown(self) -> None:
        self.archive.close()
        self._tmpdir.cleanup()

    def _next_cid(self) -> str:
        self.cand_counter += 1
        return f"g{self.cand_counter:04d}-pbt"

    @rule(
        status=st.sampled_from(
            (
                CandidateStatus.SCREEN_REJECTED,
                CandidateStatus.VERIFY_REJECTED,
                CandidateStatus.FAILED,
            )
        ),
        origin=st.sampled_from(("proposer", "scout_synthesized", "human_override")),
    )
    def reject_candidate(self, status: CandidateStatus, origin: str) -> None:
        cid = self._next_cid()
        self.archive.start_candidate(
            cid,
            self.archive.next_generation(),
            self.archive.current_parent(upstream_sha=self.upstream_sha),
            f"diff-{cid}".encode("utf-8"),
            f"src-{cid}",
            upstream_sha=self.upstream_sha,
            origin=origin,
            gate_contract_sha256="gate-active",
        )
        self.archive.finish_candidate(cid, status, f"ev/{cid}", "rejected in state machine")

    @rule(
        tighten_gain=st.floats(min_value=0.0, max_value=0.01, allow_nan=False),
        gain=st.floats(min_value=0.03, max_value=0.25, allow_nan=False),
        origin=st.sampled_from(("proposer", "scout_synthesized", "human_override")),
    )
    def accept_candidate_with_monotonic_gate(
        self, tighten_gain: float, gain: float, origin: str
    ) -> None:
        next_contract = dict(self.gate_contract)
        next_contract["min_geomean_gain"] = round(
            float(self.gate_contract["min_geomean_gain"]) + tighten_gain, 6  # type: ignore[arg-type]
        )
        # Must satisfy monotonic envelope against ALL historical non-override contracts.
        for hist in self.non_override_contracts:
            ok, viols = validate_monotonic_gate_contract(hist, next_contract)
            assert ok, f"unexpected monotonic violation: {viols}"

        self.gate_contract = next_contract
        self.non_override_contracts.append(dict(next_contract))
        cid = self._next_cid()
        contract_json = json.dumps(next_contract, sort_keys=True)
        self.archive.start_candidate(
            cid,
            self.archive.next_generation(),
            self.archive.current_parent(upstream_sha=self.upstream_sha),
            f"accepted-diff-{cid}".encode("utf-8"),
            f"src-{cid}",
            upstream_sha=self.upstream_sha,
            origin=origin,
            gate_contract_sha256=f"gate-{cid}",
        )
        self.archive.accept_candidate(
            cid,
            f"ev/{cid}",
            gain,
            gate_contract_json=contract_json,
        )
        # Incumbent patch stack hash must match accepted_patches for current upstream_sha.
        cur = self.archive.current_incumbent()
        assert cur is not None
        expected_hash = compute_patch_stack_hash(
            self.archive.accepted_patches(upstream_sha=self.upstream_sha)
        )
        assert cur["patch_stack_hash"] == expected_hash

    @rule(relax_delta=st.floats(min_value=0.001, max_value=0.02, allow_nan=False))
    def relaxed_contract_always_rejected_against_envelope(self, relax_delta: float) -> None:
        relaxed = dict(self.gate_contract)
        relaxed["min_geomean_gain"] = max(
            0.0, float(self.gate_contract["min_geomean_gain"]) - relax_delta  # type: ignore[arg-type]
        )
        if float(relaxed["min_geomean_gain"]) < float(self.gate_contract["min_geomean_gain"]):  # type: ignore[arg-type]
            ok, viols = validate_monotonic_gate_contract(self.non_override_contracts[-1], relaxed)
            assert ok is False and len(viols) >= 1

    @rule(gain=st.floats(min_value=0.0, max_value=0.10, allow_nan=False))
    def verified_rebase_and_unverified_refusal(self, gain: float) -> None:
        self.sha_counter += 1
        new_sha = f"rebase{self.sha_counter:04d}"
        # Unverified rebase MUST be refused.
        with pytest.raises(ValueError, match="rebase refused"):
            self.archive.record_rebase(
                new_upstream_sha=new_sha,
                gate_contract_sha256="gate-rebase",
                gate_contract_json=json.dumps(self.gate_contract, sort_keys=True),
                verified_non_regression=False,
                rebase_geomean_gain=-0.01,
            )
        # Verified rebase succeeds and appends to incumbents.
        self.archive.record_rebase(
            new_upstream_sha=new_sha,
            gate_contract_sha256="gate-rebase",
            gate_contract_json=json.dumps(self.gate_contract, sort_keys=True),
            verified_non_regression=True,
            rebase_geomean_gain=gain,
        )
        # Record override or accept on new_sha before switching active upstream_sha so lineage stays anchored.
        self.archive.record_manual_override(
            new_sha=new_sha,
            previous_sha=self.upstream_sha,
            reason="verified rebase anchor",
            active_gate_config=self.gate_contract,
        )
        self.upstream_sha = new_sha
        self.known_shas.add(new_sha)

    @rule(reason=st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=3, max_size=24))
    def manual_override(self, reason: str) -> None:
        clean_reason = reason.strip() or "operator override"
        self.sha_counter += 1
        new_sha = f"ovr{self.sha_counter:04d}"
        self.archive.record_manual_override(
            new_sha=new_sha,
            previous_sha=self.upstream_sha,
            reason=clean_reason,
            active_gate_config=self.gate_contract,
        )
        self.upstream_sha = new_sha
        self.known_shas.add(new_sha)

    @rule(gain_vs_anchor=st.floats(min_value=-0.05, max_value=0.50, allow_nan=False))
    def anchor_check(self, gain_vs_anchor: float) -> None:
        cur = self.archive.current_incumbent()
        assert cur is not None
        self.archive.record_anchor_check(
            incumbent_id=int(cur["incumbent_id"]),
            measured_gain_vs_anchor=gain_vs_anchor,
            passed=gain_vs_anchor >= 0.0,
        )

    @invariant()
    def append_only_lineage_and_accounting_invariants(self) -> None:
        cands = self.archive.list_candidates()
        incs = self.archive.list_incumbents()
        events = self.archive.list_events()
        overrides = self.archive.list_baseline_overrides()

        # 1. Append-only: counts never decrease.
        counts = (len(cands), len(incs), len(events), len(overrides))
        assert all(cur >= prev for cur, prev in zip(counts, self.prev_counts, strict=True))
        self.prev_counts = counts

        # 2. Initial anchor is immutable.
        anchor = self.archive.anchor_incumbent()
        assert anchor is not None
        assert int(anchor["incumbent_id"]) == self.initial_anchor_id

        # 3. Incumbent parent chain is strictly linked in append order.
        for idx, inc in enumerate(incs):
            if idx == 0:
                assert inc["parent_incumbent_id"] is None
            else:
                assert inc["parent_incumbent_id"] == incs[idx - 1]["incumbent_id"]

        # 4. Origin stats accounting matches exact candidate table.
        stats = self.archive.origin_stats()
        accepted_rows = [r for r in cands if r["status"] == CandidateStatus.ACCEPTED.value]
        assert stats["total_candidates"] == len(cands)
        assert stats["total_accepted"] == len(accepted_rows)
        assert stats["manual_overrides"] == len(overrides)
        assert 0.0 <= float(stats["autonomous_accepted_ratio"]) <= 1.0  # type: ignore[arg-type]

        # 5. Baseline lineage rejects any unrecorded SHA once candidates or overrides exist.
        if cands or overrides:
            ok_unknown, _ = self.archive.verify_baseline_lineage("unrecorded_rogue_sha_9999")
            assert ok_unknown is False
            ok_current, _ = self.archive.verify_baseline_lineage(self.upstream_sha)
            assert ok_current is True


TestXEngineArchiveStateful = XEngineArchiveStateMachine.TestCase
TestXEngineArchiveStateful.settings = settings(max_examples=25, stateful_step_count=15, deadline=None)


# ---------------------------------------------------------------------------
# Property 6: RuleBasedStateMachine for XEngineRSILoop orchestration invariants
# ---------------------------------------------------------------------------


class _LoopStubWorkspace:
    def __init__(self, task: XEngineRSITask) -> None:
        self.task = task
        self.counter = 0

    def create_candidate(self, candidate_id: str, accepted_patches: list[bytes]) -> Path:
        d = self.task.candidates_dir / candidate_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def freeze_source(self, source_dir: Path, archive_path: Path) -> Path:
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        archive_path.write_bytes(f"tar:{source_dir.name}".encode("utf-8"))
        return archive_path

    def capture_patch(self, candidate_dir: Path) -> bytes:
        self.counter += 1
        return (
            "diff --git a/worker/xengine_worker/models/deepseek_v41_sm120.py b/worker/xengine_worker/models/deepseek_v41_sm120.py\n"
            "--- a/worker/xengine_worker/models/deepseek_v41_sm120.py\n"
            "+++ b/worker/xengine_worker/models/deepseek_v41_sm120.py\n"
            "@@ -1,1 +1,2 @@\n"
            f"+# step-{self.counter}\n"
        ).encode("utf-8")


class _LoopStubProposer:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def propose(self, candidate_dir: Path, prompt: str, evidence_dir: Path) -> str:
        self.prompts.append(prompt)
        return (
            'EVOLITH_PROPOSAL_JSON: {"hypothesis": "Stateful loop hypothesis", '
            '"niche_key": "(plane=l1_kernel,focus=sm120_dispatch_buckets)", '
            '"patch_summary": "Targeted scheduler/kernel edit"}'
        )


class _LoopStubRemote:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.mode: str = "accept"
        self.screen_calls = 0
        self.verify_calls = 0

    def preflight(self) -> None:
        return None

    def _write_metrics(self, path: Path, tp: float, labels: tuple[str, ...], repeats: int) -> Path:
        rows = [
            {
                "label": lbl,
                "repeat": r,
                "output_throughput_tok_s": tp + r * 0.2,
                "median_ttft_ms": 100.0,
                "mean_tpot_ms": 10.0,
                "p99_itl_ms": 20.0,
            }
            for lbl in labels
            for r in range(repeats)
        ]
        path.write_text(json.dumps({"tiers": rows}), encoding="utf-8")
        return path

    def screen_baseline(self, baseline_hash: str, baseline_archive: Path) -> Path:
        p = self.tmp / f"base-screen-{baseline_hash[:8]}.json"
        return self._write_metrics(p, 100.0, ("in512_c1", "in512_c32"), 1)

    def screen(self, candidate_id: str, source: Path, evidence_dir: Path) -> Path:
        from evolith.xengine.remote import RemoteInfraError

        self.screen_calls += 1
        if self.mode == "infra_fail":
            raise RemoteInfraError("Transient SSH disconnect")
        _write_clean_parity(evidence_dir / "screen-parity.json")
        tp = 94.0 if self.mode == "screen_reject" else 108.0
        return self._write_metrics(
            evidence_dir / "screen-metrics.json", tp, ("in512_c1", "in512_c32"), 1
        )

    def verify(
        self, candidate_id: str, baseline_archive: Path, candidate_archive: Path, evidence_dir: Path
    ) -> tuple[Path, Path, Path]:
        self.verify_calls += 1
        labels = ("in512_c16", "in512_c128", "in1024_c32", "in1024_c128")
        parity = _write_clean_parity(evidence_dir / "verify-parity.json")
        base = self._write_metrics(evidence_dir / "baseline-metrics.json", 100.0, labels, 4)
        tp = 100.5 if self.mode == "verify_reject" else 108.0
        cand = self._write_metrics(evidence_dir / "candidate-metrics.json", tp, labels, 4)
        return cand, base, parity


class XEngineRSILoopStateMachine(RuleBasedStateMachine):
    """End-to-end stateful orchestration fuzzer for XEngineRSILoop + XEngineArchive."""

    def __init__(self) -> None:
        super().__init__()
        from evolith.xengine.loop import XEngineRSILoop

        self._td = tempfile.TemporaryDirectory(prefix="pbt_loop_sm_")
        self.tmp = Path(self._td.name)
        self.niche = "(plane=l1_kernel,focus=sm120_dispatch_buckets)"
        self.task = XEngineRSITask(
            project_root=self.tmp,
            source_repo=self.tmp / "source",
            campaign="t1-2",
            max_generations=1,
            min_geomean_gain=0.03,
            min_paired_se_z=0.0,
        )
        self.archive = XEngineArchive(self.task.state_dir / "archive.sqlite3")
        self.proposer = _LoopStubProposer()
        self.remote = _LoopStubRemote(self.tmp)
        self.workspace = _LoopStubWorkspace(self.task)
        self.formal_error: str | None = None

        self.loop = XEngineRSILoop(
            self.task,
            workspace=self.workspace,  # type: ignore[arg-type]
            archive=self.archive,
            proposer=self.proposer,  # type: ignore[arg-type]
            remote=self.remote,  # type: ignore[arg-type]
        )
        self.loop._upstream_sha = lambda: "deadbeef"  # type: ignore[method-assign]

        # Patch module-level local gates cleanly for the lifetime of this state machine instance.
        import evolith.xengine.loop as loop_mod

        self._loop_mod = loop_mod
        self._orig_local = loop_mod.run_local_gates
        self._orig_redteam = loop_mod.run_redteam_gate
        self._orig_dispatch = loop_mod.run_dispatch_verification
        self._orig_formal = loop_mod.run_formal_verification

        loop_mod.run_local_gates = lambda *a, **kw: None  # type: ignore[assignment]
        loop_mod.run_redteam_gate = lambda *a, **kw: None  # type: ignore[assignment]
        loop_mod.run_dispatch_verification = lambda *a, **kw: None  # type: ignore[assignment]

        def _fake_formal(*args: object, **kwargs: object) -> None:
            if self.formal_error is not None:
                raise RuntimeError(self.formal_error)

        loop_mod.run_formal_verification = _fake_formal  # type: ignore[assignment]

        # Reference model of expected streaks & incumbent parent.
        self.expected_parent: str | None = None
        self.emp_strikes: int = 0
        self.local_clause_strikes: dict[str, int] = {}
        self.prev_cand_count: int = 0

    def teardown(self) -> None:
        self._loop_mod.run_local_gates = self._orig_local
        self._loop_mod.run_redteam_gate = self._orig_redteam
        self._loop_mod.run_dispatch_verification = self._orig_dispatch
        self._loop_mod.run_formal_verification = self._orig_formal
        self.archive.close()
        self._td.cleanup()

    def _is_expected_blocked(self) -> bool:
        return self.emp_strikes >= 2 or any(c >= 2 for c in self.local_clause_strikes.values())

    @rule(
        clause=st.sampled_from(
            (
                "Z3_FUSED_AR_3WAY_SOUNDNESS",
                "Z3_DSPARK_BT_CACHE_HORIZON",
                "Z3_CROSS_LANG_SWA_POOL_SAFETY",
                "DIFF_CUDA_GUARD_EQUIVALENCE",
            )
        )
    )
    def run_formal_rejection(self, clause: str) -> None:
        was_blocked = self._is_expected_blocked()
        self.formal_error = f"Formal verification REJECTED: {clause} [VIOLATION]: minimal witness"
        self.remote.mode = "accept"
        prev_screens = self.remote.screen_calls
        statuses = self.loop.run()
        assert statuses == [CandidateStatus.LOCAL_REJECTED]
        # Never wastes GPU time on formal or breaker rejection.
        assert self.remote.screen_calls == prev_screens
        if not was_blocked:
            self.local_clause_strikes[clause] = self.local_clause_strikes.get(clause, 0) + 1

    @rule(kind=st.sampled_from(("screen_reject", "verify_reject")))
    def run_empirical_gpu_rejection(self, kind: str) -> None:
        was_blocked = self._is_expected_blocked()
        self.formal_error = None
        self.remote.mode = kind
        prev_screens = self.remote.screen_calls
        statuses = self.loop.run()
        if was_blocked:
            assert statuses == [CandidateStatus.LOCAL_REJECTED]
            assert self.remote.screen_calls == prev_screens
        else:
            expected_st = (
                CandidateStatus.SCREEN_REJECTED
                if kind == "screen_reject"
                else CandidateStatus.VERIFY_REJECTED
            )
            assert statuses == [expected_st]
            assert self.remote.screen_calls == prev_screens + 1
            self.emp_strikes += 1

    @rule()
    def run_accepted_candidate(self) -> None:
        was_blocked = self._is_expected_blocked()
        self.formal_error = None
        self.remote.mode = "accept"
        statuses = self.loop.run()
        if was_blocked:
            assert statuses == [CandidateStatus.LOCAL_REJECTED]
        else:
            assert statuses == [CandidateStatus.ACCEPTED]
            self.expected_parent = str(self.archive.list_candidates()[-1]["candidate_id"])
            self.emp_strikes = 0
            self.local_clause_strikes = {}

    @rule()
    def run_infra_failure_and_resume(self) -> None:
        was_blocked = self._is_expected_blocked()
        self.formal_error = None
        self.remote.mode = "infra_fail"
        statuses = self.loop.run()
        if was_blocked:
            assert statuses == [CandidateStatus.LOCAL_REJECTED]
            return
        # Infra error records FAILED with 0 strikes; resuming on healthy remote promotes candidate.
        assert statuses == [CandidateStatus.FAILED]
        cid = str(self.archive.list_candidates()[-1]["candidate_id"])
        assert (self.niche in self.archive.blocked_niches(strike_limit=2, parent_id=self.expected_parent)) == was_blocked
        self.remote.mode = "accept"
        resumed = self.loop.resume(cid)
        assert resumed == CandidateStatus.ACCEPTED
        self.expected_parent = cid
        self.emp_strikes = 0
        self.local_clause_strikes = {}

    @invariant()
    def loop_orchestration_invariants(self) -> None:
        # 1. Append-only archive count.
        cands = self.archive.list_candidates()
        assert len(cands) >= self.prev_cand_count
        self.prev_cand_count = len(cands)

        # 2. Current parent strictly tracks the latest accepted candidate.
        assert self.archive.current_parent(upstream_sha="deadbeef") == self.expected_parent

        # 3. 2-strike breaker matches empirical + repeated-same-clause reference model.
        blocked = self.archive.blocked_niches(strike_limit=2, parent_id=self.expected_parent)
        assert (self.niche in blocked) == self._is_expected_blocked()

        # 4. No prompt ever leaks an in-flight self-placeholder row.
        for prompt in self.proposer.prompts:
            assert "legacy candidate" not in prompt
            assert "unannotated patch" not in prompt


TestXEngineRSILoopStateful = XEngineRSILoopStateMachine.TestCase
TestXEngineRSILoopStateful.settings = settings(max_examples=20, stateful_step_count=12, deadline=None)

