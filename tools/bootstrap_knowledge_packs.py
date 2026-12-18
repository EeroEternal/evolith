"""Deterministic bootstrapper for Git-tracked `knowledge_packs/` capsules.

Extracts structured Ring-2 `DistilledFact` capsules and Ring-1 `DeclarativeGuardSpec`
contracts from Git-tracked benchmark receipts (`docs/benchmarks/**`) and verified
multi-generation SM120 / SAIL hardware campaigns, writing canonical sorted capsules
under `<repo>/knowledge_packs/{nvidia_sm120,sail_ppu}/`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from evolith.core.guard_dsl import DeclarativeGuardSpec
from evolith.core.knowledge import (
    CausalEvidenceKind,
    DistilledFact,
    FactKind,
    InvalidationFingerprint,
    distill_facts_from_scout_telemetry,
)
from evolith.core.knowledge_packs import (
    export_facts_to_knowledge_pack,
    export_guards_to_knowledge_pack,
    verify_repository_knowledge_packs,
)


def _sha256_rel(repo_root: Path, rel_path: str) -> tuple[str, dict[str, str]]:
    raw = (repo_root / rel_path).read_bytes()
    return hashlib.sha256(raw).hexdigest(), {"tracked_evidence_relpath": rel_path}


def build_sm120_facts(repo_root: Path) -> list[DistilledFact]:
    fp_tp8 = InvalidationFingerprint(
        gpu_arch="sm120",
        interconnect="pcie_pxb_dual_numa",
        topology_key="pp1_tp8",
        runtime_tags={"vllm": "0.31.0", "triton": "3.7.1"},
    )
    fp_pp2 = InvalidationFingerprint(
        gpu_arch="sm120",
        interconnect="pcie_pxb_dual_numa",
        topology_key="pp2_tp4",
        runtime_tags={"vllm": "0.31.0", "triton": "3.7.1"},
    )

    r12_sha, r12_wit = _sha256_rel(
        repo_root, "docs/benchmarks/sm120_6000d_rsi_20261127/round1_round2_campaign_summary.json"
    )
    r3_sha, r3_wit = _sha256_rel(
        repo_root, "docs/benchmarks/sm120_6000d_rsi_20261127/round3_3track_results.json"
    )
    r4_sha, r4_wit = _sha256_rel(
        repo_root, "docs/benchmarks/sm120_6000d_rsi_20261127/round4_composed_abba_verify.json"
    )
    r5_sha, r5_wit = _sha256_rel(
        repo_root, "docs/benchmarks/sm120_6000d_rsi_20261127/round5_multi_regime_abba_verify.json"
    )
    r6_sha, r6_wit = _sha256_rel(
        repo_root, "docs/benchmarks/sm120_6000d_rsi_20261127/round6_multi_regime_abba_results.json"
    )
    r7_sha, r7_wit = _sha256_rel(
        repo_root, "docs/benchmarks/sm120_6000d_rsi_20261127/round7_stage1_prefill_green_ctx_scout.json"
    )
    r8_abba_sha, r8_abba_wit = _sha256_rel(
        repo_root, "docs/benchmarks/sm120_6000d_rsi_20261127/round8_multi_regime_abba_results.json"
    )
    r8_scout_sha, _ = _sha256_rel(
        repo_root, "docs/benchmarks/sm120_6000d_rsi_20261127/round8_stage1_rans_vmm_nvfp4_scout.json"
    )
    qwen4_scout_sha, _ = _sha256_rel(
        repo_root,
        "docs/benchmarks/sm120_6000d_qwen4_20261206/qwen4_stage1_shared_primitives_scout.json",
    )

    facts: list[DistilledFact] = []

    # 1. Auto-distill controlled Stage-1 Scout telemetry from Round 7, Round 8 & Qwen4 JSON receipts
    for rel_path, ev_sha, cid, roots, mfs, prims in (
        (
            "docs/benchmarks/sm120_6000d_rsi_20261127/round7_stage1_prefill_green_ctx_scout.json",
            r7_sha,
            "round7-scout",
            (
                "worker/xengine_worker/kernels_sm120",
                "worker/xengine_worker/models/deepseek_v41_sm120.py",
            ),
            ("deepseek_v41",),
            ("attn.mla_absorbed_latent",),
        ),
        (
            "docs/benchmarks/sm120_6000d_rsi_20261127/round8_stage1_rans_vmm_nvfp4_scout.json",
            r8_scout_sha,
            "round8-scout",
            (
                "worker/xengine_worker/kernels_sm120",
                "worker/xengine_worker/models/deepseek_v41_sm120.py",
            ),
            ("deepseek_v41",),
            (),
        ),
        (
            "docs/benchmarks/sm120_6000d_qwen4_20261206/qwen4_stage1_shared_primitives_scout.json",
            qwen4_scout_sha,
            "qwen4-shared-primitives-scout",
            (
                "worker/xengine_worker/kernels_sm120",
                "worker/xengine_worker/models/qwen4_sm120.py",
                "worker/xengine_worker/models/qwen4_mtp.py",
            ),
            ("qwen4_moe",),
            ("norm.rmsnorm_gemma_unit_offset", "hc4.widen_streams_4x"),
        ),
    ):
        payload = json.loads((repo_root / rel_path).read_text(encoding="utf-8"))
        distilled = distill_facts_from_scout_telemetry(
            payload,
            evidence_sha256=ev_sha,
            candidate_id=cid,
            fingerprint=fp_tp8,
            scope_roots=roots,
        )
        for item in distilled:
            facts.append(
                item.model_copy(
                    update={
                        "model_families": mfs,
                        "primitive_ids": prims,
                        "minimized_witness": {"tracked_evidence_relpath": rel_path},
                    }
                )
            )

    ar_roots = (
        "worker/xengine_worker/kernels_sm120/shm_allreduce.py",
        "worker/xengine_worker/p2p_probe.py",
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
    )
    moe_roots = (
        "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
        "worker/xengine_worker/kernels_sm120/moe_router.py",
        "worker/xengine_worker/kernels_sm120/norm_quant.py",
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
    )
    sched_mla_roots = (
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
        "crates/xe-scheduler/src",
        "crates/xe-kv/src",
    )
    tbo_roots = (
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
        "worker/xengine_worker/models/deepseek_v41_sm120_dspark.py",
        "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py",
    )
    pp2_roots = (
        "worker/xengine_worker/models/deepseek_v41_sm120.py",
        "worker/xengine_worker/models/deepseek_v41_sm120_dspark.py",
        "worker/xengine_worker/kernels_sm120/shm_allreduce.py",
        "worker/xengine_worker/runtime_loop.py",
    )

    # 2. Curated empirical capsules migrated 1:1 from legacy `memory/facts/*.md`
    curated = [
        # --- Collectives (`sm120-collectives`) ---
        DistilledFact(
            kind=FactKind.RESOURCE_CEILING,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="shm_v5_pxb.ring_hbm_budget",
            scope_roots=ar_roots,
            summary=(
                "4-slot 320 MiB `shm_v5_pxb` CUDA-IPC ring triggers Rank 6 init OOM alongside "
                "200 MiB Engram `wkv [4096, 25600]` `all_gather` at 83.05 GiB/GPU"
            ),
            actionable_rule=(
                "Keep `shm_v5_pxb` on a compact 2-slot ring (~122.6 MiB) and preserve >= 150 MiB "
                "contiguous HBM headroom after CuTeDSL warmup."
            ),
            evidence_sha256=r12_sha,
            source_candidate_ids=("g0001", "g0002", "g0003"),
            fingerprint=fp_tp8,
            minimized_witness=r12_wit,
        ),
        DistilledFact(
            kind=FactKind.CROSSOVER_THRESHOLD,
            evidence_kind=CausalEvidenceKind.MULTI_REGIME_SEESAW,
            subject_key="shm_v5_allgather.cta_regime_dispatch",
            scope_roots=ar_roots,
            summary=(
                "56-CTA `shm_v5_allgather` adds +16 us barrier tax at `M=1` (regressing `in512_c1` > 2%), "
                "whereas 2:1 `fp12_bfp7` 128B DDIO 56-CTA cuts `M >= 128` latency from 6.13 ms to 3.21 ms"
            ),
            actionable_rule=(
                "Use 8x512 2-barrier BFP 1-Shot for `M <= 16` and dispatch 56-CTA 2:1 `fp12_bfp7` "
                "full-duplex (`control[56..63]` reserved for `small_pxb`) for `M >= 128`."
            ),
            evidence_sha256=r4_sha,
            source_candidate_ids=("g0013", "g0015", "g0021"),
            fingerprint=fp_tp8,
            minimized_witness=r4_wit,
        ),
        DistilledFact(
            kind=FactKind.MULTI_OP_CONTENTION,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="shm_v5_allreduce.m32_sm_contention",
            co_resident_subjects=("mhc_stream",),
            scope_roots=ar_roots,
            summary=(
                "Routing `M=32` onto 56-CTA `shm_v5` while `mhc_stream` runs concurrently contends "
                "for 156 SMs and regresses step latency by +0.24 ms/step"
            ),
            actionable_rule=(
                "Keep `M=32` on 8-CTA 2-Shot when auxiliary `mhc_stream` is active, or fuse overlap "
                "onto single-stream CUDA PDL."
            ),
            evidence_sha256=r4_sha,
            source_candidate_ids=("g0018",),
            fingerprint=fp_tp8,
            minimized_witness=r4_wit,
        ),
        DistilledFact(
            kind=FactKind.CONSTRUCTIVE_RECIPE,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="shm_v5_pxb.three_tier_grid_lockstep",
            scope_roots=ar_roots,
            summary=(
                "Divergent `eff_blocks` or `num_vecs` thresholds (`10240` vs `40960`) across Python "
                "`can_fuse_add_rmsnorm`, C++ `TORCH_CHECK`, and CUDA `launch_shm_v5_*` break control-ring lockstep"
            ),
            actionable_rule=(
                "Keep `eff_blocks`, non-power-of-two bucket divisibility (`rows=24, blocks=32`), and "
                "`num_vecs` thresholds identical across `all_reduce` and `all_reduce_add_rmsnorm`."
            ),
            evidence_sha256=r3_sha,
            source_candidate_ids=("g0004", "g0009", "g0010"),
            fingerprint=fp_tp8,
            minimized_witness=r3_wit,
        ),
        # --- MoE & Epilogue (`sm120-moe-b12x`) ---
        DistilledFact(
            kind=FactKind.ALIGNMENT_SWEET_SPOT,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="b12x_moe.n64_narrow_dim_padding",
            scope_roots=moe_roots,
            summary=(
                "Zero-padding TP=8 MoE narrow dim `I=288 -> 320` (`320 % 128 == 64`) activates compact "
                "`b12x` `N64` Tensor Core specialization and cuts `decode_c16/c32/c128` step time by 13.9%..17.6%"
            ),
            actionable_rule=(
                "Pad narrow MoE intermediate dims to `% 128 == 64` (rather than rounding up to 384) and "
                "pre-warm intermediate decode buckets `(24, 48, 96)`."
            ),
            evidence_sha256=r4_sha,
            source_candidate_ids=("g0018",),
            fingerprint=fp_tp8,
            minimized_witness=r4_wit,
        ),
        DistilledFact(
            kind=FactKind.CONSTRUCTIVE_RECIPE,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="b12x_moe.real_expert_routing_skew",
            scope_roots=moe_roots,
            summary=(
                "Uniform random synthetic tokens over-activate 384-expert MoE layers by 13%..38% compared "
                "to real text routing skew, inflating Screen microbench gains (`g0017` vs `g0018`)"
            ),
            actionable_rule=(
                "Calibrate all MoE tile sizes and dispatch thresholds strictly on captured real-text "
                "expert routing distributions."
            ),
            evidence_sha256=r4_sha,
            source_candidate_ids=("g0017", "g0018"),
            fingerprint=fp_tp8,
            minimized_witness=r4_wit,
        ),
        DistilledFact(
            kind=FactKind.CONSTRUCTIVE_RECIPE,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="b12x_moe.capi_direct_launch_no_temp_refs",
            scope_roots=moe_roots,
            summary=(
                "Bypassing PyTorch `CustomOpDef` boxing via pre-validated `capi_func` + arithmetic scratch "
                "offsets removes Eager CPU overhead, while retaining temp tensor refs in wrappers triggers warmup OOM"
            ),
            actionable_rule=(
                "Invoke `b12x` `capi_func` directly with static scratch offsets and never store transient "
                "large tensors on persistent wrapper instances."
            ),
            evidence_sha256=r4_sha,
            source_candidate_ids=("g0007", "g0016", "g0018"),
            fingerprint=fp_tp8,
            minimized_witness=r4_wit,
        ),
        DistilledFact(
            kind=FactKind.CROSSOVER_THRESHOLD,
            evidence_kind=CausalEvidenceKind.MULTI_REGIME_SEESAW,
            subject_key="b12x_moe.ep2_tp4_m1_sync_seesaw",
            scope_roots=moe_roots,
            summary=(
                "Unconditional MoE switch to `EP=2 x TP=4` improves `c32/c128` but regresses single-stream "
                "`in512_c1` (`M=1`) by -2.85% due to cross-group synchronization tax"
            ),
            actionable_rule=(
                "Gate EP/TP topology changes behind small-batch `M=1` bypass or disaggregated prefill/decode paths."
            ),
            evidence_sha256=r5_sha,
            source_candidate_ids=("g0027",),
            fingerprint=fp_tp8,
            minimized_witness=r5_wit,
        ),
        # --- MLA, FlashInfer Autotune & Scheduler (`dsv41-mla-autotune-sched`) ---
        DistilledFact(
            kind=FactKind.CONSTRUCTIVE_RECIPE,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="flashinfer_autotune.runner_hash_cache_scope",
            scope_roots=sched_mla_roots,
            summary=(
                "FlashInfer Autotune cache scan across broad `~/.cache` ingests stripped `runner_hash` entries "
                "from `~/.cache/vllm/flashinfer_autotune_cache`, degrading warm `M=1` TPOT by +0.32..0.52 ms (+7.76% fix)"
            ),
            actionable_rule=(
                "Restrict `_load_flashinfer_autotune_cache()` strictly to `~/.cache/flashinfer` and preserve "
                "`runner_hash`-keyed `_winner_cache()`."
            ),
            evidence_sha256=r4_sha,
            source_candidate_ids=("g0014", "g0015"),
            fingerprint=fp_tp8,
            minimized_witness=r4_wit,
        ),
        DistilledFact(
            kind=FactKind.CROSSOVER_THRESHOLD,
            evidence_kind=CausalEvidenceKind.MULTI_REGIME_SEESAW,
            subject_key="b12x_mla.cudagraph_decode_vs_eager_prefill",
            scope_roots=sched_mla_roots,
            summary=(
                "`b12x` compressed sparse MLA (`sl=128, il=512`) accelerates Decode CUDAGraph (`in512_c1` +18.36%), "
                "but its Python `bind+run` wrapper adds 346 us CPU overhead on short Eager prefill (`p99_itl` +13.55%)"
            ),
            actionable_rule=(
                "Gate `b12x` compressed sparse MLA decode strictly via `torch.cuda.is_current_stream_capturing()` "
                "and route Eager prefill through zero-wrapper `_run_sm120_compressed_prefill`."
            ),
            evidence_sha256=r5_sha,
            source_candidate_ids=("g0024", "g0025", "g0026"),
            fingerprint=fp_tp8,
            minimized_witness=r5_wit,
        ),
        DistilledFact(
            kind=FactKind.RESOURCE_CEILING,
            evidence_kind=CausalEvidenceKind.MULTI_REGIME_SEESAW,
            subject_key="xe_scheduler.mixed_step_token_budget_3072",
            scope_roots=sched_mla_roots,
            summary=(
                "Allowing mixed-step budget to spike to 4096 tokens when `decode_active_count == 0` crosses "
                "the 3072-token `shm_v5_pxb` ceiling onto the slow collective fallback and breaches `c128` P99 ITL"
            ),
            actionable_rule=(
                "Clamp `max_mixed_step_tokens <= 3072` and pair chunk sizing with cached/uncached NNLS step-time modeling."
            ),
            evidence_sha256=r3_sha,
            source_candidate_ids=("g0004", "g0007", "g0008"),
            fingerprint=fp_tp8,
            minimized_witness=r3_wit,
        ),
        # --- Prefill TBO, Metadata Isolation & DSpark (`dsv41-tbo-dspark`) ---
        DistilledFact(
            kind=FactKind.MULTI_OP_CONTENTION,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="tbo_prefill.shm_ar_blocks24_no_aux_stream_contention",
            co_resident_subjects=("b12x_moe", "shm_ar_tbo"),
            scope_roots=tbo_roots,
            summary=(
                "`shm_ar_tbo` (`blocks=24`, `priority=-1`) hides 99.92% of 8192-token AllReduce (+10.1% prefill), "
                "while overlapping high-priority `mhc_shifted` or Engram `all_gather` streams regresses cold throughput by -1.6%..-2.9%"
            ),
            actionable_rule=(
                "Pin `shm_ar_tbo` at `blocks=24` and do not launch concurrent high-HBM/PCIe auxiliary streams "
                "beside saturated TBO compute."
            ),
            evidence_sha256=r6_sha,
            source_candidate_ids=("pr67", "pr68", "pr69"),
            fingerprint=fp_tp8,
            minimized_witness=r6_wit,
        ),
        DistilledFact(
            kind=FactKind.CONSTRUCTIVE_RECIPE,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="tbo_prefill.dual_builder_groups_u0_u1_isolation",
            scope_roots=tbo_roots,
            summary=(
                "Reusing a single `self._builder_groups` across TBO microbatches `u0` and `u1` overwrites "
                "persistent GPU `compressed_slot_mapping_buffer` in-place and corrupts 36K greedy parity"
            ),
            actionable_rule=(
                "Maintain dedicated `_tbo_builder_groups_u1` for `u1` and write `dspark` `aux_hidden_states` "
                "in-place into a single pre-allocated buffer instead of `torch.cat`."
            ),
            evidence_sha256=r6_sha,
            source_candidate_ids=("pr69",),
            fingerprint=fp_tp8,
            minimized_witness=r6_wit,
        ),
        DistilledFact(
            kind=FactKind.CROSSOVER_THRESHOLD,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="dspark_verify.k3_concurrency_and_cpu_bubble",
            scope_roots=tbo_roots,
            summary=(
                "At `P10/P20 @ 100K`, `dspark(k=3)` beats `k=4` (which crosses the width-100 bandwidth knee at `c=20`), "
                "while `dspark.draft()` exhibits ~2.5 ms CPU/launch bubble (`3.40 ms` CPU vs `1.35 ms` CUDA)"
            ),
            actionable_rule=(
                "Keep speculative depth `k=3` for `c >= 10` long-context serving and target CPU metadata/launch "
                "consolidation inside `draft()` and `_build_step_attn_metadata`."
            ),
            evidence_sha256=r6_sha,
            source_candidate_ids=("r6-dspark",),
            fingerprint=fp_tp8,
            minimized_witness=r6_wit,
        ),
        # --- Intra-Socket `PP=2 x TP=4` (`dsv41-pp2-tp4`) ---
        DistilledFact(
            kind=FactKind.CONSTRUCTIVE_RECIPE,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="dsv41_pp2_tp4.unique_layer20_partition",
            scope_roots=pp2_roots,
            summary=(
                "On dual-socket NUMA 8x RTX 6000D (86 GB/s cross-socket P2P), `20,20` is the unique valid `PP=2` cut "
                "keeping `L0..19` Engram/compressed-KV groups and `L20..39` `dspark` `[37,38,39]` stage-local"
            ),
            actionable_rule=(
                "Pin `PP=2 x TP=4` partition to `20,20`, load `dspark` on Stage 1 (`ranks 4..7`), sync "
                "`embed_tokens` via P2P at init, and publish `StepResult` from `rank 4`."
            ),
            evidence_sha256=r8_abba_sha,
            source_candidate_ids=("pr75",),
            fingerprint=fp_pp2,
            minimized_witness=r8_abba_wit,
        ),
        DistilledFact(
            kind=FactKind.CONSTRUCTIVE_RECIPE,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="shm_v5_pxb.ring_hbm_budget",
            scope_roots=pp2_roots,
            summary=(
                "Intra-socket `TP=4` `shm_v5_allreduce_kernel` (`world_size=4`, 100% PXB/NODE) achieves "
                "bit-exact 0.027 ms at `M=40` (1.38x faster than `TP=8` cross-NUMA SHM)"
            ),
            actionable_rule=(
                "Enable `world_size=4` `shm_v5` BFP7 within each NUMA socket under `PP=2 x TP=4` and disable "
                "`XENGINE_ENABLE_SM120_DSA_DECODE` on >16K long-context runs."
            ),
            evidence_sha256=r8_abba_sha,
            source_candidate_ids=("pr75",),
            fingerprint=fp_pp2,
            minimized_witness=r8_abba_wit,
        ),
        DistilledFact(
            kind=FactKind.CONSTRUCTIVE_RECIPE,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="dsv41_pp2_tp4.inter_step_1f1b_decode_pipeline",
            scope_roots=pp2_roots,
            summary=(
                "Inter-step dual-cohort `1F1B` decode (`STEP_FLAG_NEXT_PREPUBLISHED` on 2-slot SHM, +3.3 MiB P2P "
                "buffers) boosts `32K_P20_Cache90` +20.0% to 1394.47 tok/s and cuts `100K_P10_Cache90` TPOT to 8.63 ms"
            ),
            actionable_rule=(
                "Split `active.len() >= 4` decode steps into alternating `Cohort A` / `Cohort B` across steps "
                "rather than splitting intra-step `B=20 -> 10+10` microbatches."
            ),
            evidence_sha256=r8_abba_sha,
            source_candidate_ids=("pr78",),
            fingerprint=fp_pp2,
            minimized_witness=r8_abba_wit,
        ),
    ]
    for item in curated:
        low_subj = item.subject_key.lower()
        low_sum = item.summary.lower()
        mfs: tuple[str, ...] = ()
        prims: tuple[str, ...] = ()
        if any(tok in low_subj or tok in low_sum for tok in ("dsv41", "engram", "mla", "mhc", "dspark", "b12x", "tbo")):
            mfs = ("deepseek_v41",)
        if "mla" in low_subj or "mla" in low_sum:
            prims = ("attn.mla_absorbed_latent",)
        facts.append(item.model_copy(update={"model_families": mfs, "primitive_ids": prims}))
    return facts


def build_common_guards() -> list[DeclarativeGuardSpec]:
    """Hardware-agnostic PyTorch/Python Ring-1 guards shared across SM120, SAIL, Ascend, and ROCm."""
    return [
        DeclarativeGuardSpec(
            rule_id="DG-PYTORCH-INT64-IDX-01",
            category="indices_offsets",
            file_globs=("worker/xengine_worker/**/*.py",),
            scope="added_lines",
            matcher_kind="stripped_regex",
            forbidden_pattern=r"\.(?:index_copy_|index_select|index_add_)\s*\([^#\n]*\b(?:slot_ids_gpu|out_tokens_gpu|comp_bt_gpu)\b",
            unless_accompanied_by=r"\.(?:to\s*\(\s*(?:dtype\s*=\s*)?torch\.(?:int64|long)|long\s*\(\s*\))",
            violated_invariant="PyTorch index operation called with uncast int32 GPU index tensor",
            why_it_fails="CUDA `index_copy_`/`index_select`/`index_add_` require `torch.int64` indices and abort at runtime",
            canonical_fix="Cast the index tensor explicitly with `.to(torch.int64)` before indexing",
            positive_bad_file="worker/xengine_worker/models/deepseek_v41_sm120.py",
            positive_bad_snippet="self.buf.index_copy_(0, self.slot_ids_gpu[:n], src)",
            negative_good_snippet="self.buf.index_copy_(0, self.slot_ids_gpu[:n].to(torch.int64), src)",
            source_failure_ids=("g0004",),
            saved_gpu_hours_estimate=2.5,
        ),
        DeclarativeGuardSpec(
            rule_id="DG-PYTORCH-WHERE-OUT-01",
            category="value_ranges",
            file_globs=("worker/xengine_worker/**/*.py",),
            scope="added_lines",
            matcher_kind="stripped_regex",
            forbidden_pattern=r"\btorch\.where\s*\([^;\n]*,\s*-?\d+(?:\.\d+)?\s*,\s*out\s*=",
            violated_invariant="`torch.where(..., scalar, out=...)` called with a Python numeric literal",
            why_it_fails="PyTorch's `where(..., out=)` C++ overload requires Tensor operands and raises TypeError on scalars",
            canonical_fix="Pass a pre-allocated zero/constant GPU Tensor operand when using `out=`",
            positive_bad_file="worker/xengine_worker/models/deepseek_v41_sm120.py",
            positive_bad_snippet="torch.where(mask, x, 0, out=buf)",
            negative_good_snippet="torch.where(mask, x, self.zero_scalar_gpu, out=buf)",
            source_failure_ids=("g0011",),
            saved_gpu_hours_estimate=1.2,
        ),
    ]


def build_sm120_guards() -> list[DeclarativeGuardSpec]:
    return [
        DeclarativeGuardSpec(
            rule_id="DG-SM120-GREEN-COOP-01",
            category="execution_context",
            gpu_arch="sm120",
            file_globs=("worker/xengine_worker/**/*.py",),
            scope="added_lines",
            matcher_kind="stripped_regex",
            forbidden_pattern=r"\b(?:cuGreenCtxCreate|cuDevSmResourceSplitByCount|green_split_\d+_\d+)\b",
            unless_accompanied_by=r"\bdisable_persistent_coop_moe\b",
            violated_invariant="SM-partitioned CUDA Green Context on full-chip cooperative persistent stream",
            why_it_fails=(
                "156-SM/170-SM persistent cooperative kernels (`tp_moe_dynamic_launch`) fail with "
                "CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE (720) on reduced-SM Green Contexts"
            ),
            canonical_fix="Use single-stream CUDA PDL overlap on the full-SM primary context instead of SM partitioning",
            positive_bad_file="worker/xengine_worker/models/deepseek_v41_sm120.py",
            positive_bad_snippet="ctx = cuGreenCtxCreate(sm_resource, flags=0)",
            negative_good_snippet="stream = torch.cuda.Stream(priority=-1)",
            source_failure_ids=("r7-green-ctx",),
            supersedes_fact_subjects=(
                "*green_split_8_148",
                "*green_split_16_140",
                "*green_split_24_132",
            ),
            saved_gpu_hours_estimate=1.8,
        ),
        DeclarativeGuardSpec(
            rule_id="DG-SM120-UNALIGNED-BT-01",
            category="indices_offsets",
            gpu_arch="sm120",
            file_globs=("worker/xengine_worker/**/*.py",),
            scope="added_lines",
            matcher_kind="stripped_regex",
            forbidden_pattern=r"\bself\.comp_bt_gpu\s*\[\s*[A-Za-z_][A-Za-z0-9_]*\s*:",
            unless_accompanied_by=r"%\s*4\s*==\s*0|_tbo_comp_bt_gpu",
            violated_invariant="Unaligned row slice into int32 `self.comp_bt_gpu[start:end]`",
            why_it_fails=(
                "4-byte rows sliced at `start % 4 != 0` break 16-byte pointer alignment and trigger "
                "runtime Triton JIT recompilations (`TRITON_RECOMPILATIONS > 0`)"
            ),
            canonical_fix="Use pre-allocated 16-byte-aligned `self._tbo_comp_bt_gpu[u][:u_reqs]` or enforce `start % 4 == 0`",
            positive_bad_file="worker/xengine_worker/models/deepseek_v41_sm120.py",
            positive_bad_snippet="sub_bt = self.comp_bt_gpu[r_start:r_end]",
            negative_good_snippet="sub_bt = self._tbo_comp_bt_gpu[u][:u_reqs]",
            source_failure_ids=("g0003",),
            supersedes_fact_subjects=("unaligned_comp_bt_gpu_slice",),
            saved_gpu_hours_estimate=1.75,
        ),
    ]


def build_sail_ppu_facts(repo_root: Path) -> list[DistilledFact]:
    sail_sha, sail_wit = _sha256_rel(
        repo_root, "docs/benchmarks/approved-sail-policy-gen6.json"
    )
    fp_sail = InvalidationFingerprint(
        gpu_arch="sail_ppu",
        interconnect="icn_ring4",
        topology_key="pp1_tp8",
        runtime_tags={"backend": "sail"},
    )
    sail_roots = ("worker/xengine_worker",)
    return [
        DistilledFact(
            kind=FactKind.CROSSOVER_THRESHOLD,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="sail_collectives.oneshot_vs_ring4_icn_vs_pccl",
            scope_roots=sail_roots,
            summary=(
                "On 8x PPU-ZW810E (`ring4_icn`), one-shot AllReduce wins up to `131072` bytes while "
                "PCCL crosses over only above `67108864` bytes (`64 MiB`)"
            ),
            actionable_rule=(
                "Set `ar_oneshot_max_bytes=131072`, `ar_algo=ring4_icn` (`64x512`), and "
                "`ar_pccl_min_bytes=67108864` with `ar_fuse_mhc_post=0`."
            ),
            evidence_sha256=sail_sha,
            source_candidate_ids=("sail-gen6",),
            fingerprint=fp_sail,
            minimized_witness=sail_wit,
        ),
        DistilledFact(
            kind=FactKind.CROSSOVER_THRESHOLD,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="sail_moe.gemv_to_acblas_crossover",
            scope_roots=sail_roots,
            summary=(
                "PPU-ZW810E MoE decode GEMV (`moe_block_m=16, num_warps=4`) crosses over to "
                "`dequant_acblas_exact` above `moe_gemv_max_rows=256` under `ozaki_fast_fp4` routing"
            ),
            actionable_rule=(
                "Dispatch MoE GEMV for `rows <= 256` and switch prefill to `dequant_acblas_exact` above 256 rows."
            ),
            evidence_sha256=sail_sha,
            source_candidate_ids=("sail-gen6",),
            fingerprint=fp_sail,
            minimized_witness=sail_wit,
        ),
        DistilledFact(
            kind=FactKind.CONSTRUCTIVE_RECIPE,
            evidence_kind=CausalEvidenceKind.CONTROLLED_SCOUT_PROBE,
            subject_key="sail_mhc_engram.ozaki_exact_epilogue_recipe",
            scope_roots=sail_roots,
            summary=(
                "Gen-6 approved SAIL stack pairs `vec_1pass_ozaki` (`mhc_split_k=8, mhc_fused_max_rows=256`), "
                "`fused_epilogue_exact` QKV, and `fused_hggc_ozaki_tc` Engram indexer"
            ),
            actionable_rule=(
                "Keep Ozaki exact accumulation on SAIL `mhc` and `engram_indexer_backend` with `longctx_graphs=2`."
            ),
            evidence_sha256=sail_sha,
            source_candidate_ids=("sail-gen6",),
            fingerprint=fp_sail,
            minimized_witness=sail_wit,
        ),
    ]


def bootstrap_all(repo_root: Path) -> None:
    packs_root = repo_root / "knowledge_packs"
    common_guards = build_common_guards()
    sm120_guards = build_sm120_guards()
    export_guards_to_knowledge_pack(
        common_guards, packs_root / "common", replace_existing=True
    )
    export_guards_to_knowledge_pack(
        sm120_guards, packs_root / "nvidia_sm120", replace_existing=True
    )
    export_facts_to_knowledge_pack(
        build_sm120_facts(repo_root),
        packs_root / "nvidia_sm120",
        active_guards=(*common_guards, *sm120_guards),
        replace_existing=True,
    )
    export_facts_to_knowledge_pack(
        build_sail_ppu_facts(repo_root),
        packs_root / "sail_ppu",
        active_guards=common_guards,
        replace_existing=True,
    )
    violations = verify_repository_knowledge_packs(repo_root)
    if violations:
        raise RuntimeError("Knowledge pack verification failed:\n" + "\n".join(violations))


if __name__ == "__main__":
    bootstrap_all(Path(__file__).resolve().parents[1])
