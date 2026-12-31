"""Git-Tracked Structured Knowledge Capsules (`knowledge_packs/`).

Provides the single canonical repository-resident store for verified Ring-2
`DistilledFact` capsules (`facts.jsonl`), Ring-1 `DeclarativeGuardSpec`
contracts (`guards.json`), and read-only generated `benchmark_priors.json`
derived strictly from SHA-256-verified raw `EvalithReceiptV1` files and the
append-only hash-chained Promotion Ledger (`ledger/promotions.jsonl`).

Core principle:
    Knowledge packs only *record* adjudication outcomes; they never *decide* them.
"""

from __future__ import annotations

import fnmatch
import hashlib
from pathlib import Path

from evolith.core.evalith_receipt import (
    EvalithReceiptV1,
)
from evolith.core.guard_dsl import (
    DeclarativeGuardSpec,
    load_distilled_guards,
)
from evolith.core.knowledge import (
    CausalEvidenceKind,
    DistilledFact,
    _canonical_arch_family,
    compute_fact_id,
    scan_privacy_leaks,
)
from evolith.core.knowledge_packs.io_and_render import (
    discover_knowledge_pack_dirs,
)
from evolith.core.knowledge_packs.priors import (
    BENCHMARK_PRIORS_FILENAME,
    FACTS_JSONL_FILENAME,
    GUARDS_JSON_FILENAME,
    KNOWLEDGE_PACKS_DIRNAME,
    HardwareBenchmarkPriors,
    _verify_pack_raw_receipts,
    rebuild_benchmark_priors,
)
from evolith.core.knowledge_tiering import audit_knowledge_pack_tiering
from evolith.core.promotion_ledger import (
    BENCHMARK_RECEIPTS_DIRNAME,
    EXPERIMENTS_DIRNAME,
    MANDATORY_EVIDENCE_PACKS,
    PROMOTION_LEDGER_RELPATH,
    RUNS_REGISTRY_FILENAME,
    VERDICTS_DIRNAME,
    VERIFIED_WINNER_APPROVAL_STATES,
    BenchmarkContract,
    PromotionLedger,
    ReceiptVerificationError,
    RunsRegistry,
    load_abba_manifests,
    load_abba_manifests_raw,
    load_raw_historical_baseline_snapshots,
    load_verified_receipt,
    validate_abba_experiment,
    verify_pack_against_trusted_baseline,
    verify_promotion_ledger,
)
from evolith.core.upstream_knowledge import verify_upstream_research_packs


def _is_single_run_evalith_receipt_json(path: Path) -> bool:
    try:
        EvalithReceiptV1.model_validate_json(path.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def _verify_fact_abba_winner(
    *,
    project_root: Path,
    pack_dir: Path,
    rel_facts: str,
    lineno: int,
    fact: DistilledFact,
    priors: HardwareBenchmarkPriors | None,
    contract: BenchmarkContract | None,
    ledger: PromotionLedger | None = None,
    registry: RunsRegistry | None = None,
) -> list[str]:
    """Enforce strict 4-leg registered AB/BA manifest + verified ledger event + raw adjudication."""
    violations: list[str] = []
    witness = fact.minimized_witness or {}
    abba_ids = witness.get("abba_run_ids")
    has_exact_4_distinct = (
        isinstance(abba_ids, list)
        and len(abba_ids) == 4
        and all(isinstance(x, str) and x.strip() for x in abba_ids)
        and len({x.strip() for x in abba_ids}) == 4
    )

    if (
        isinstance(witness.get("tracked_evidence_relpath"), str)
        and witness["tracked_evidence_relpath"].strip()
    ):
        ev_file = project_root / witness["tracked_evidence_relpath"].strip()
        if ev_file.is_file() and _is_single_run_evalith_receipt_json(ev_file):
            violations.append(
                f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` sets "
                f"`tracked_evidence_relpath={witness['tracked_evidence_relpath']!r}` pointing to a single-run "
                "`EvalithReceiptV1` JSON while claiming `verified_abba_winner` | "
                "a single-run receipt cannot spoof a 4-leg AB/BA verdict | "
                "Fix: provide a verified 4-leg AB/BA verdict and 4 distinct passing `abba_run_ids`."
            )

    if not has_exact_4_distinct:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
            "`evidence_kind='verified_abba_winner'` without exact 4 distinct interleaved "
            "`abba_run_ids` (`[A1, B1, B2, A2]`) in `minimized_witness` | "
            "`tracked_evidence_relpath` alone never bypasses 4-leg raw-receipt AB/BA adjudication | "
            "Fix: provide exact 4 distinct `[A1, B1, B2, A2]` `abba_run_ids` backed by raw receipts, or downgrade `evidence_kind`."
        )
        return violations

    if priors is None:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
            f"`evidence_kind='verified_abba_winner'`, but `{BENCHMARK_PRIORS_FILENAME}` is missing or invalid in `{pack_dir.name}/` | "
            "AB/BA winner witnesses cannot bypass adjudication when `benchmark_priors.json` is absent | "
            "Fix: archive all 4 `[A1, B1, B2, A2]` raw receipts and rebuild `benchmark_priors.json`."
        )
        return violations

    assert abba_ids is not None
    priors_by_run_id = {r.run_id: r for r in priors.runs}
    priors_idx_by_run_id = {r.run_id: idx for idx, r in enumerate(priors.runs)}
    priors_by_key = {r.run_key: r for r in priors.runs}
    a1_id, b1_id, b2_id, a2_id = (str(x).strip() for x in abba_ids)
    leg_ids = (a1_id, b1_id, b2_id, a2_id)
    missing_legs = [rid for rid in leg_ids if rid not in priors_by_run_id]
    if missing_legs:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` references "
            f"unknown `abba_run_ids` {missing_legs} absent from `{BENCHMARK_PRIORS_FILENAME}`"
        )
        return violations

    legs = tuple(priors_by_run_id[rid] for rid in leg_ids)
    engines = {lg.engine for lg in legs}
    lossy_tracks = {bool(lg.metrics.get("kv_fp8_calibrated_lossy")) for lg in legs}
    leg_indices = [priors_idx_by_run_id[rid] for rid in leg_ids]
    group_ids = {lg.abba_group_id for lg in legs}
    roles = tuple(lg.abba_role for lg in legs)
    if len(engines) != 1 or len(lossy_tracks) != 1:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
            f"mix engines ({sorted(engines)}) or precision tracks (lossy={sorted(lossy_tracks)})"
        )
        return violations
    if not (leg_indices[0] < leg_indices[1] < leg_indices[2] < leg_indices[3]):
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
            f"indices {leg_indices} are not strictly chronological (`A1 < B1 < B2 < A2`)"
        )
        return violations
    if len(group_ids) != 1 or next(iter(group_ids)) is None or roles != ("A1", "B1", "B2", "A2"):
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` `abba_run_ids` "
            f"lack matching `abba_group_id` ({sorted(str(g) for g in group_ids)}) or exact "
            f"`abba_role` tuple {roles!r} != ('A1', 'B1', 'B2', 'A2')"
        )
        return violations

    group_id = str(next(iter(group_ids)))
    expected_legs = {"A1": a1_id, "B1": b1_id, "B2": b2_id, "A2": a2_id}
    try:
        registered_manifests = load_abba_manifests(pack_dir)
    except Exception as exc:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: failed loading registered AB/BA manifests: {exc}"
        )
        return violations
    matched_manifest = next(
        (
            m
            for m in registered_manifests
            if m.abba_group_id == group_id and m.legs == expected_legs
        ),
        None,
    )
    if matched_manifest is None:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
            f"`evidence_kind='verified_abba_winner'` for `abba_run_ids={list(leg_ids)}`, but no "
            f"pre-registered AB/BA manifest in `{pack_dir.name}/experiments/*_abba.json` matches those exact 4 legs | "
            "ad-hoc post-hoc AB/BA claims are forbidden | "
            "Fix: register a pre-execution `experiments/<id>_abba.json` manifest and verify it through the promotion ledger."
        )
        return violations

    if ledger is None or registry is None or contract is None:
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` requires a verified "
            f"`ledger/promotions.jsonl` and `experiments/runs_registry.json` in `{pack_dir.name}/`"
        )
        return violations

    abba_ev = ledger.abba_event_for(matched_manifest.experiment_id)
    if (
        abba_ev is None
        or abba_ev.candidate_run_id != b1_id
        or abba_ev.verdict != "ACCEPTED"
        or abba_ev.approval_state not in VERIFIED_WINNER_APPROVAL_STATES
    ):
        ev_desc = (
            f"{abba_ev.verdict}/{abba_ev.approval_state.value}"
            if abba_ev is not None
            else "missing"
        )
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
            f"`evidence_kind='verified_abba_winner'`, but ledger `abba_experiment_adjudication` for "
            f"`{matched_manifest.experiment_id}` is `{ev_desc}` (requires ACCEPTED / ABBA_VERIFIED or DEPLOYMENT_APPROVED) | "
            "Fix: relabel `evidence_kind` to `'multi_regime_seesaw'` until raw 4-leg AB/BA adjudication passes."
        )
        return violations

    receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
    receipt_sha_by_id = {r.run_id: r.receipt_sha256 for r in registry.runs}
    reg_by_id = {r.run_id: r for r in registry.runs}

    inc_raw: EvalithReceiptV1 | None = None
    if matched_manifest.precision_track == "lossless":
        inc_run = priors.incumbent_run()
        ref_inc = inc_run
        if inc_run is not None and inc_run.run_id in (b1_id, b2_id):
            prev_k = inc_run.previous_incumbent_run_key
            ref_inc = priors_by_key.get(prev_k) if prev_k is not None else None
        if ref_inc is not None:
            try:
                loaded_inc = load_verified_receipt(
                    ref_inc.run_id, ref_inc.receipt_sha256, receipts_dir
                )
                if isinstance(loaded_inc, EvalithReceiptV1):
                    inc_raw = loaded_inc
            except ReceiptVerificationError as exc:
                violations.append(
                    f"[Evolith-KDG-14] {rel_facts}:{lineno}: incumbent raw receipt error: {exc}"
                )
                return violations

    verdict = validate_abba_experiment(
        matched_manifest,
        receipts_dir,
        receipt_sha_by_id,
        expected_contract=contract,
        run_by_id=reg_by_id,
        approved_incumbent_receipt=inc_raw,
    )
    if (
        verdict.verdict != "ACCEPTED"
        or verdict.approval_state not in VERIFIED_WINNER_APPROVAL_STATES
    ):
        violations.append(
            f"[Evolith-KDG-14] {rel_facts}:{lineno}: `{fact.subject_key}` claims "
            f"`evidence_kind='verified_abba_winner'`, but raw 4-leg AB/BA adjudication failed "
            f"({'; '.join(verdict.reasons)}) | "
            "Fix: relabel `evidence_kind` to `'multi_regime_seesaw'` until all 4 raw legs pass."
        )
    return violations


def verify_repository_knowledge_packs(
    project_root: Path,
    *,
    baseline_path: Path | None = None,
    require_trusted_baseline: bool = False,
    verify_receipts: bool = True,
    verify_ledger: bool = True,
) -> list[str]:
    """Run `<1s` CPU-only CI verification over `<project_root>/knowledge_packs/`."""
    violations: list[str] = []
    legacy_facts_dir = project_root / "memory" / "facts"
    if legacy_facts_dir.is_dir():
        legacy_mds = sorted(p.name for p in legacy_facts_dir.glob("*.md") if p.is_file())
        if legacy_mds:
            violations.append(
                f"[Evolith-KDG-06] Legacy handwritten fact cards {legacy_mds} exist under `memory/facts/` | "
                "creates dual-track drift alongside structured `knowledge_packs/` capsules | "
                "Fix: migrate empirical facts into `knowledge_packs/<arch>/facts.jsonl` and remove `memory/facts/*.md`."
            )

    baseline_bundles, baseline_errors = load_raw_historical_baseline_snapshots(
        project_root,
        baseline_path=baseline_path,
        require_trusted_baseline=require_trusted_baseline,
    )
    violations.extend(baseline_errors)

    baseline_packs_with_priors: set[str] = set()
    for bundle in baseline_bundles:
        for pname, snap in bundle.packs.items():
            if snap.benchmark_priors_raw is not None or snap.runs_registry_raw is not None:
                baseline_packs_with_priors.add(pname)

    common_guards_path = project_root / KNOWLEDGE_PACKS_DIRNAME / "common" / GUARDS_JSON_FILENAME
    common_guards: tuple[DeclarativeGuardSpec, ...] = ()
    if common_guards_path.is_file():
        try:
            common_guards = load_distilled_guards(common_guards_path).guards
        except Exception:
            common_guards = ()

    discovered_dirs = discover_knowledge_pack_dirs(project_root)
    discovered_names = {d.name for d in discovered_dirs}
    for pname in sorted(baseline_packs_with_priors):
        if pname not in discovered_names:
            violations.append(
                f"[Evolith-KDG-11] Mandatory benchmark-evidence pack `knowledge_packs/{pname}` "
                "present in trusted baseline was deleted"
            )

    for pack_dir in discovered_dirs:
        pack_name = pack_dir.name
        is_mandatory_pack = (
            pack_name in MANDATORY_EVIDENCE_PACKS or pack_name in baseline_packs_with_priors
        )
        pack_guards: list[DeclarativeGuardSpec] = list(common_guards)
        guards_path = pack_dir / GUARDS_JSON_FILENAME
        if guards_path.is_file():
            raw_guards = guards_path.read_text(encoding="utf-8")
            rel_guards = guards_path.relative_to(project_root).as_posix()
            violations.extend(scan_privacy_leaks(raw_guards, rel_guards))
            try:
                reg = load_distilled_guards(guards_path)
                rule_ids = [g.rule_id for g in reg.guards]
                if rule_ids != sorted(rule_ids):
                    violations.append(
                        f"[Evolith-GuardDSL-12] {rel_guards}: guards must be sorted by `rule_id`"
                    )
                if pack_name != "common":
                    for g in reg.guards:
                        if g.gpu_arch is None:
                            violations.append(
                                f"[Evolith-GuardDSL-13] {rel_guards}: arch-agnostic guard `{g.rule_id}` "
                                f"(`gpu_arch=None`) is trapped inside `{pack_name}/` | "
                                "other hardware backends will silently miss it | "
                                "Fix: move arch-agnostic guards into `knowledge_packs/common/guards.json`."
                            )
                    pack_guards.extend(reg.guards)
            except Exception as exc:
                violations.append(
                    f"[Evolith-GuardDSL-12] {rel_guards}: invalid guard registry ({exc})"
                )

        superseded_patterns = tuple(
            (subj.strip(), g.rule_id)
            for g in pack_guards
            for subj in g.supersedes_fact_subjects
            if subj.strip()
        )

        priors: HardwareBenchmarkPriors | None = None
        ledger: PromotionLedger | None = None
        reg_obj: RunsRegistry | None = None
        ledger_lines: list[str] = []
        pack_contract: BenchmarkContract | None = None
        priors_path = pack_dir / BENCHMARK_PRIORS_FILENAME
        receipts_dir = pack_dir / BENCHMARK_RECEIPTS_DIRNAME
        experiments_dir = pack_dir / EXPERIMENTS_DIRNAME
        verdicts_dir = pack_dir / VERDICTS_DIRNAME
        registry_path = experiments_dir / RUNS_REGISTRY_FILENAME
        ledger_path = pack_dir / PROMOTION_LEDGER_RELPATH

        has_evidence_surface = (
            is_mandatory_pack
            or priors_path.is_file()
            or receipts_dir.is_dir()
            or experiments_dir.is_dir()
            or verdicts_dir.is_dir()
            or ledger_path.is_file()
        )

        if has_evidence_surface:
            if not priors_path.is_file():
                violations.append(
                    f"[Evolith-KDG-11] Mandatory `{pack_name}/{BENCHMARK_PRIORS_FILENAME}` is missing/deleted | "
                    "deleting benchmark_priors.json cannot bypass verification | "
                    "Fix: restore `benchmark_priors.json` via `evolith knowledge rebuild`."
                )
            if not receipts_dir.is_dir():
                violations.append(
                    f"[Evolith-KDG-11] Mandatory `{pack_name}/{BENCHMARK_RECEIPTS_DIRNAME}/` directory is missing/deleted | "
                    "deleting raw receipts cannot bypass verification | "
                    "Fix: restore all raw receipt files."
                )
            if not experiments_dir.is_dir() or not registry_path.is_file():
                violations.append(
                    f"[Evolith-KDG-15] Mandatory `{pack_name}/{EXPERIMENTS_DIRNAME}/{RUNS_REGISTRY_FILENAME}` is missing/deleted"
                )
            if not ledger_path.is_file():
                violations.append(
                    f"[Evolith-Ledger-01] Mandatory `{pack_name}/{PROMOTION_LEDGER_RELPATH}` is missing/deleted"
                )

        if registry_path.is_file():
            try:
                reg_obj = RunsRegistry.model_validate_json(
                    registry_path.read_text(encoding="utf-8")
                )
                pack_contract = reg_obj.contract
            except Exception as exc:
                violations.append(
                    f"[Evolith-KDG-15] `{pack_name}/experiments/runs_registry.json`: {exc}"
                )

        if ledger_path.is_file():
            ledger_lines = [
                ln.strip()
                for ln in ledger_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]

        if priors_path.is_file():
            raw_priors = priors_path.read_text(encoding="utf-8")
            rel_priors = priors_path.relative_to(project_root).as_posix()
            violations.extend(scan_privacy_leaks(raw_priors, rel_priors))
            try:
                priors = HardwareBenchmarkPriors.model_validate_json(raw_priors)
                if pack_name != "common" and _canonical_arch_family(
                    priors.gpu_arch
                ) != _canonical_arch_family(pack_name):
                    violations.append(
                        f"[Evolith-KDG-11] {rel_priors}: `gpu_arch={priors.gpu_arch}` mismatches pack `{pack_name}`"
                    )
                if verify_receipts:
                    violations.extend(
                        _verify_pack_raw_receipts(
                            project_root,
                            pack_dir,
                            priors,
                            is_mandatory=has_evidence_surface,
                        )
                    )
            except Exception as exc:
                violations.append(
                    f"[Evolith-KDG-11] {rel_priors}: invalid HardwareBenchmarkPriors ({exc})"
                )

        if (
            has_evidence_surface
            and verify_ledger
            and ledger_path.is_file()
            and registry_path.is_file()
            and receipts_dir.is_dir()
        ):
            ledger, ledger_errs = verify_promotion_ledger(pack_dir)
            violations.extend(ledger_errs)
            if not ledger_errs:
                _, rebuild_errs = rebuild_benchmark_priors(pack_dir, check=True)
                violations.extend(rebuild_errs)

        if priors is not None:
            cur_abba_raw = load_abba_manifests_raw(pack_dir)
            for bundle in baseline_bundles:
                base_snap = bundle.packs.get(pack_name)
                if base_snap is not None:
                    violations.extend(
                        verify_pack_against_trusted_baseline(
                            pack_name=pack_name,
                            baseline_ref=f"{bundle.baseline_ref}@{bundle.commit_sha[:10]}",
                            baseline_snap=base_snap,
                            current_priors_runs=priors.runs,
                            current_min_archived_runs=priors.min_archived_runs,
                            current_ledger=ledger,
                            current_ledger_lines=ledger_lines,
                            current_abba_manifests_raw=cur_abba_raw,
                        )
                    )

        _, tier_violations = audit_knowledge_pack_tiering(pack_dir)
        violations.extend(tier_violations)

        facts_path = pack_dir / FACTS_JSONL_FILENAME
        if facts_path.is_file():
            raw_text = facts_path.read_text(encoding="utf-8")
            rel_facts = facts_path.relative_to(project_root).as_posix()
            violations.extend(scan_privacy_leaks(raw_text, rel_facts))
            seen_ids: list[str] = []
            for lineno, raw_line in enumerate(raw_text.splitlines(), start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    fact = DistilledFact.model_validate_json(line)
                except Exception as exc:
                    violations.append(
                        f"[Evolith-KDG-08] {rel_facts}:{lineno}: invalid DistilledFact ({exc})"
                    )
                    continue
                expected_id = compute_fact_id(
                    kind=fact.kind,
                    gpu_arch=fact.fingerprint.gpu_arch,
                    subject_key=fact.subject_key,
                    scope_roots=fact.scope_roots,
                    topology_key=fact.fingerprint.topology_key,
                )
                if fact.fact_id != expected_id:
                    violations.append(
                        f"[Evolith-KDG-08] {rel_facts}:{lineno}: `fact_id` `{fact.fact_id}` != canonical `{expected_id}`"
                    )
                matched_guard_id = next(
                    (
                        gid
                        for pat, gid in superseded_patterns
                        if fnmatch.fnmatchcase(fact.subject_key.strip(), pat)
                    ),
                    None,
                )
                if matched_guard_id is not None:
                    violations.append(
                        f"[Evolith-KDG-10] {rel_facts}:{lineno}: fact `{fact.subject_key}` is already enforced "
                        f"by Ring-1 guard `{matched_guard_id}`"
                    )
                seen_ids.append(fact.fact_id)

                if fact.evidence_kind == CausalEvidenceKind.VERIFIED_ABBA_WINNER:
                    violations.extend(
                        _verify_fact_abba_winner(
                            project_root=project_root,
                            pack_dir=pack_dir,
                            rel_facts=rel_facts,
                            lineno=lineno,
                            fact=fact,
                            priors=priors,
                            contract=pack_contract,
                            ledger=ledger,
                            registry=reg_obj,
                        )
                    )

                if fact.minimized_witness and isinstance(
                    fact.minimized_witness.get("tracked_evidence_relpath"), str
                ):
                    ev_rel = fact.minimized_witness["tracked_evidence_relpath"]
                    ev_file = project_root / ev_rel
                    if not ev_file.is_file():
                        violations.append(
                            f"[Evolith-KDG-09] {rel_facts}:{lineno}: tracked evidence `{ev_rel}` not found"
                        )
                    else:
                        actual_sha = hashlib.sha256(ev_file.read_bytes()).hexdigest()
                        if actual_sha != fact.evidence_sha256:
                            violations.append(
                                f"[Evolith-KDG-09] {rel_facts}:{lineno}: `evidence_sha256` mismatch against `{ev_rel}` "
                                f"({fact.evidence_sha256[:12]} != {actual_sha[:12]})"
                            )

            if seen_ids != sorted(seen_ids) or len(seen_ids) != len(set(seen_ids)):
                violations.append(
                    f"[Evolith-KDG-08] {rel_facts}: lines must be deduplicated and strictly sorted by `fact_id`"
                )

    violations.extend(verify_upstream_research_packs(project_root))
    return violations
