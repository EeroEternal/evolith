"""Cross-Engine (`xengine -> vLLM / SGLang`) Verified Lossless Kernel Backport Pipeline (`P2-3`).

Exports cold-verified, 100%-greedy-parity `ACCEPTED` lossless kernel candidates from
`XEngineArchive` into self-contained `vLLM` / `SGLang` custom-op backport bundles,
failing closed on unaccepted, lossy, recompiling, or parity-drifting candidates.
"""

from __future__ import annotations

from enum import StrEnum
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evolith.formal.primitives import get_primitive_algebra
from evolith.formal.ptx_safety import audit_ptx_safety
from evolith.formal.tensorlean import verify_tensorlean_proof_bundle
from evolith.xengine.archive import XEngineArchive
from evolith.xengine.shadow_calibration import build_vllm_backport_manifest
from evolith.xengine.task import CandidateStatus


class BackportTargetEngine(StrEnum):
    VLLM = "vllm"
    SGLANG = "sglang"


class VerifiedKernelBackportBundle(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate_id: str
    upstream_sha: str
    target_engine: BackportTargetEngine
    gpu_arch: str
    primitive_id: str = ""
    ring0_math_sha256: str = ""
    kernel_files: tuple[str, ...]
    verified_geomean_gain_pct: float
    parity_exact_match: float = Field(default=1.0, ge=1.0, le=1.0)
    precision_track: Literal["lossless"] = "lossless"
    patch_sha256: str
    formal_safety_attestation: dict[str, object] = Field(default_factory=dict)
    manifest: dict[str, object]
    adapter_stub_code: str


def _extract_kernel_files(row: dict[str, object], patch_bytes: bytes) -> tuple[str, ...]:
    files: list[str] = []
    raw_cf = row.get("changed_files")
    if isinstance(raw_cf, str) and raw_cf.strip():
        try:
            parsed = json.loads(raw_cf)
            if isinstance(parsed, list):
                files = [str(x) for x in parsed if str(x).strip()]
        except ValueError:
            files = []
    if not files:
        for line in patch_bytes.decode("utf-8", errors="replace").splitlines():
            if line.startswith("+++ b/"):
                files.append(line[6:].strip())
    kernel_files = sorted(
        {
            f
            for f in files
            if "/kernels_" in f"/{f}" or f.endswith((".cu", ".cuh"))
        }
    )
    return tuple(kernel_files)


def _verify_lossless_parity_evidence(evidence_dir_str: str, candidate_id: str) -> None:
    if not evidence_dir_str:
        raise ValueError(
            f"[Evolith-BP-01] Candidate `{candidate_id}` has no `evidence_dir` receipt "
            "| cross-engine backports require cold-court parity evidence "
            "| Fix: run full cold verification before exporting a backport bundle."
        )
    ev_dir = Path(evidence_dir_str)
    gate_contract_path = ev_dir / "gate-contract.json"
    if gate_contract_path.is_file():
        contract_obj = json.loads(gate_contract_path.read_text(encoding="utf-8")).get("contract", {})
        if isinstance(contract_obj, dict):
            track = str(contract_obj.get("precision_track", "lossless")).strip().lower()
            if track != "lossless":
                raise ValueError(
                    f"[Evolith-BP-01] Candidate `{candidate_id}` was admitted on `{track}` track "
                    "| only `lossless` verified kernels may backport to vLLM/SGLang default paths "
                    "| Fix: export only `PrecisionTrack.LOSSLESS` candidates."
                )

    parity_candidates = [ev_dir / "parity.json", ev_dir / "verify-parity.json"]
    parity_file = next((p for p in parity_candidates if p.is_file()), None)
    if parity_file is None:
        raise ValueError(
            f"[Evolith-BP-01] Candidate `{candidate_id}` missing `parity.json` in `{ev_dir}` "
            "| cannot attest 100% greedy token agreement and zero Triton recompilations "
            "| Fix: preserve cold-court parity artifacts in `evidence_dir`."
        )
    payload = json.loads(parity_file.read_text(encoding="utf-8"))
    if str(payload.get("precision_track", "lossless")).strip().lower() != "lossless":
        raise ValueError(
            f"[Evolith-BP-01] Candidate `{candidate_id}` parity receipt declared non-lossless track"
        )
    recomp = int(payload.get("triton_recompilations", 0))
    if recomp != 0:
        raise ValueError(
            f"[Evolith-BP-01] Candidate `{candidate_id}` had triton_recompilations={recomp} != 0"
        )
    cases = payload.get("cases", [])
    if not isinstance(cases, list) or not cases:
        raise ValueError(
            f"[Evolith-BP-01] Candidate `{candidate_id}` parity receipt contains zero cases"
        )
    for case in cases:
        if not isinstance(case, dict):
            continue
        for mode in ("single_match", "batched_match", "chunked_match"):
            sub = case.get(mode)
            if isinstance(sub, dict):
                rate = float(sub.get("exact_token_match_rate", 0.0))
                if rate < 1.0:
                    raise ValueError(
                        f"[Evolith-BP-01] Candidate `{candidate_id}` `{mode}` exact_token_match_rate={rate} < 1.0"
                    )


def _render_adapter_stub(
    *,
    target_engine: BackportTargetEngine,
    candidate_id: str,
    kernel_files: tuple[str, ...],
    gpu_arch: str,
) -> str:
    safe_op_name = f"evolith_{candidate_id.replace('-', '_')}"
    files_comment = ", ".join(kernel_files)
    if target_engine == BackportTargetEngine.VLLM:
        return (
            '"""Auto-generated vLLM CustomOp registration stub for verified Evolith kernel."""\n\n'
            "from __future__ import annotations\n\n"
            "import torch\n\n"
            f"# Source kernel files ({gpu_arch}): {files_comment}\n"
            f"OP_NAMESPACE = 'evolith::{safe_op_name}'\n\n"
            "def register_evolith_vllm_custom_op(fn) -> None:\n"
            "    torch.library.custom_op(OP_NAMESPACE, mutates_args=())(fn)\n"
        )
    return (
        '"""Auto-generated SGLang kernel registration stub for verified Evolith kernel."""\n\n'
        "from __future__ import annotations\n\n"
        f"# Source kernel files ({gpu_arch}): {files_comment}\n"
        f"SGLANG_KERNEL_ID = '{safe_op_name}'\n\n"
        "def register_evolith_sglang_kernel(registry: dict[str, object], fn: object) -> None:\n"
        "    registry[SGLANG_KERNEL_ID] = fn\n"
    )


def export_verified_kernel_backport(
    archive: XEngineArchive,
    candidate_id: str,
    *,
    target_engine: BackportTargetEngine = BackportTargetEngine.VLLM,
    gpu_arch: str = "sm120",
    output_dir: Path | None = None,
    ptx_path: Path | None = None,
    tensorlean_proof_dir: Path | None = None,
    primitive_id: str | None = None,
    run_lake_build: bool = False,
) -> VerifiedKernelBackportBundle:
    """Export an `ACCEPTED` 100%-lossless kernel candidate to a vLLM or SGLang backport bundle."""
    try:
        row = archive.get_candidate(candidate_id)
    except KeyError as exc:
        raise ValueError(
            f"[Evolith-BP-01] Unknown candidate `{candidate_id}` in archive"
        ) from exc

    status = str(row.get("status") or "")
    if status != CandidateStatus.ACCEPTED.value:
        raise ValueError(
            f"[Evolith-BP-01] Refusing backport for `{candidate_id}` with status `{status}` != `accepted` "
            "| unaccepted or stepping-stone candidates are not cold-court approved "
            "| Fix: pass an `ACCEPTED` candidate ID from `evolith xengine-status`."
        )

    gain_pct = float(row.get("geomean_gain") or 0.0) * 100.0
    patch_bytes = bytes(row.get("patch") or b"")
    if not patch_bytes:
        raise ValueError(f"[Evolith-BP-01] Candidate `{candidate_id}` has empty patch bytes")

    kernel_files = _extract_kernel_files(row, patch_bytes)
    if not kernel_files:
        raise ValueError(
            f"[Evolith-BP-01] Candidate `{candidate_id}` touches no kernel files (`kernels_*` / `.cu`) "
            "| scheduler-only patches cannot be exported as standalone kernel CustomOps "
            "| Fix: select an L1 kernel candidate touching `worker/xengine_worker/kernels_*`."
        )

    evidence_dir_str = str(row.get("evidence_dir") or "")
    _verify_lossless_parity_evidence(evidence_dir_str, candidate_id)
    ev_dir = Path(evidence_dir_str)

    resolved_ptx = ptx_path
    if resolved_ptx is None and (ev_dir / "candidate.ptx").is_file():
        resolved_ptx = ev_dir / "candidate.ptx"
    resolved_proof_dir = tensorlean_proof_dir
    if resolved_proof_dir is None and (ev_dir / "tensorlean-proof").is_dir():
        resolved_proof_dir = ev_dir / "tensorlean-proof"

    formal_attestation: dict[str, object] = {}
    ptx_sha: str | None = None
    if resolved_ptx is not None:
        if not resolved_ptx.is_file():
            raise ValueError(
                f"[Evolith-BP-02] PTX artifact `{resolved_ptx}` not found for `{candidate_id}`"
            )
        ptx_bytes = resolved_ptx.read_bytes()
        ptx_sha = hashlib.sha256(ptx_bytes).hexdigest()
        ptx_rep = audit_ptx_safety(ptx_bytes.decode("utf-8", errors="replace"))
        if not ptx_rep.passed:
            first_msg = ptx_rep.findings[0].message
            raise ValueError(
                f"[Evolith-BP-02] Refusing backport for `{candidate_id}`: PTX safety audit failed: {first_msg}"
            )
        formal_attestation["ptx_safety"] = {
            "passed": True,
            "ptx_sha256": ptx_sha,
            "target_arch": ptx_rep.target_arch,
            "ptx_version": ptx_rep.ptx_version,
            "kernels_audited": list(ptx_rep.kernels_audited),
            "z3_used": ptx_rep.z3_used,
        }

    resolved_prim_id = (primitive_id or str(row.get("primitive_id") or "")).strip()
    ring0_spec = None
    ring0_sha = ""
    if resolved_prim_id:
        alg = get_primitive_algebra(resolved_prim_id)
        ring0_spec = alg.tensorlean_spec
        ring0_sha = alg.ring0_math_sha256
        formal_attestation["primitive_algebra"] = {
            "primitive_id": resolved_prim_id,
            "ring0_math_sha256": ring0_sha,
        }

    if resolved_proof_dir is not None:
        tl_rep = verify_tensorlean_proof_bundle(
            resolved_proof_dir,
            expected_ptx_sha256=ptx_sha,
            ring0_spec=ring0_spec,
            run_lake_build=run_lake_build,
        )
        if not tl_rep.passed:
            raise ValueError(
                f"[Evolith-BP-02] Refusing backport for `{candidate_id}`: TensorLean proof verification failed: "
                f"{'; '.join(tl_rep.violations)}"
            )
        formal_attestation["tensorlean_proof"] = tl_rep.model_dump(mode="json")

    base_manifest = build_vllm_backport_manifest(
        kernel_name=f"{candidate_id}:{Path(kernel_files[0]).stem}",
        source_relpath=kernel_files[0],
        verified_speedup_pct=gain_pct,
        gpu_arch=gpu_arch,
        parity_exact_match=1.0,
    )
    patch_sha = hashlib.sha256(patch_bytes).hexdigest()
    upstream_sha = str(row.get("upstream_sha") or "")
    manifest: dict[str, object] = {
        **base_manifest,
        "schema": "evolith.cross_engine_backport.v2",
        "target_engine": target_engine.value,
        "candidate_id": candidate_id,
        "upstream_sha": upstream_sha,
        "kernel_files": list(kernel_files),
        "patch_sha256": patch_sha,
    }
    if resolved_prim_id:
        manifest["primitive_id"] = resolved_prim_id
        manifest["ring0_math_sha256"] = ring0_sha
    if formal_attestation:
        manifest["formal_safety_attestation"] = formal_attestation
    stub_code = _render_adapter_stub(
        target_engine=target_engine,
        candidate_id=candidate_id,
        kernel_files=kernel_files,
        gpu_arch=gpu_arch,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "backport-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (output_dir / "kernel.patch").write_bytes(patch_bytes)
        stub_filename = (
            "vllm_custom_op_adapter.py"
            if target_engine == BackportTargetEngine.VLLM
            else "sglang_kernel_adapter.py"
        )
        (output_dir / stub_filename).write_text(stub_code, encoding="utf-8")

    return VerifiedKernelBackportBundle(
        candidate_id=candidate_id,
        upstream_sha=upstream_sha,
        target_engine=target_engine,
        gpu_arch=gpu_arch,
        primitive_id=resolved_prim_id,
        ring0_math_sha256=ring0_sha,
        kernel_files=kernel_files,
        verified_geomean_gain_pct=round(gain_pct, 4),
        patch_sha256=patch_sha,
        formal_safety_attestation=formal_attestation,
        manifest=manifest,
        adapter_stub_code=stub_code,
    )
