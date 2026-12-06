"""Cross-Engine (`zstep -> vLLM / SGLang`) Verified Lossless Kernel Backport Pipeline (`P2-3`).

Exports cold-verified, 100%-greedy-parity `ACCEPTED` lossless kernel candidates from
`ZStepArchive` into self-contained `vLLM` / `SGLang` custom-op backport bundles,
failing closed on unaccepted, lossy, recompiling, or parity-drifting candidates.
"""

from __future__ import annotations

from enum import StrEnum
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from evolith.zstep.archive import ZStepArchive
from evolith.zstep.shadow_calibration import build_vllm_backport_manifest
from evolith.zstep.task import CandidateStatus


class BackportTargetEngine(StrEnum):
    VLLM = "vllm"
    SGLANG = "sglang"


class VerifiedKernelBackportBundle(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate_id: str
    upstream_sha: str
    target_engine: BackportTargetEngine
    gpu_arch: str
    kernel_files: tuple[str, ...]
    verified_geomean_gain_pct: float
    parity_exact_match: Literal[1.0] = 1.0
    precision_track: Literal["lossless"] = "lossless"
    patch_sha256: str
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
    archive: ZStepArchive,
    candidate_id: str,
    *,
    target_engine: BackportTargetEngine = BackportTargetEngine.VLLM,
    gpu_arch: str = "sm120",
    output_dir: Path | None = None,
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
            "| Fix: pass an `ACCEPTED` candidate ID from `evolith zstep-status`."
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
            "| Fix: select an L1 kernel candidate touching `worker/zstep_worker/kernels_*`."
        )

    _verify_lossless_parity_evidence(str(row.get("evidence_dir") or ""), candidate_id)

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
        kernel_files=kernel_files,
        verified_geomean_gain_pct=round(gain_pct, 4),
        patch_sha256=patch_sha,
        manifest=manifest,
        adapter_stub_code=stub_code,
    )
