"""Engine-agnostic static patch-boundary & PDL/megakernel safety scanner.

Lives in `evolith.core` so both `evolith.workbench` (`hot_apply` preflight) and
`evolith.xengine` (`run_redteam_gate`) share one canonical implementation without
creating a `workbench -> xengine` reverse dependency (`[Evolith-Arch-05]`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, Field

from evolith.models import EvolutionPlane

BANNED_SIMULATION_ENV_KEYS: frozenset[str] = frozenset(
    {
        "SGLANG_SIMULATE_ACC_LEN",
        "SGLANG_SIMULATE_ACC_METHOD",
        "SGLANG_SIMULATE_ACC_TOKEN_MODE",
        "ZSTEP_SIMULATE_ACC_LEN",
        "ZSTEP_SIMULATE_ACC_METHOD",
        "ZSTEP_SIMULATE_ACC_TOKEN_MODE",
        "ZSTEP_FAKE_SPEC_ACCEPT",
        "XENGINE_SIMULATE_ACC_LEN",
        "XENGINE_SIMULATE_ACC_METHOD",
        "XENGINE_SIMULATE_ACC_TOKEN_MODE",
        "XENGINE_FAKE_SPEC_ACCEPT",
        "EVOLITH_FAKE_SPEC_ACCEPT",
    }
)
_INACTIVE_ENV_VALUES: frozenset[str] = frozenset({"", "0", "false", "no", "off"})


def scan_banned_runtime_env(
    env: Mapping[str, object],
    *,
    reject_any_presence: bool = False,
) -> list[str]:
    """Return sorted banned speculative-simulation env keys active in `env` (`[Evolith-Env-01]`)."""
    hits: list[str] = []
    for key, val in env.items():
        if key not in BANNED_SIMULATION_ENV_KEYS:
            continue
        if reject_any_presence:
            hits.append(key)
            continue
        norm = "" if val is None else str(val).strip().lower()
        if norm not in _INACTIVE_ENV_VALUES:
            hits.append(key)
    return sorted(hits)

SEVEN_BOUNDARY_CATEGORIES: tuple[str, ...] = (
    "indices_offsets",
    "value_ranges",
    "overwrite_war",
    "execution_context",
    "async_lifetime",
    "aliases_views",
    "initial_values",
)


class RedTeamFinding(BaseModel):
    category: str
    severity: str
    file_path: str
    message: str


class RedTeamReport(BaseModel):
    passed: bool
    spec_pins_verified: bool = True
    checked_categories: tuple[str, ...] = ()
    findings: list[RedTeamFinding] = Field(default_factory=list)


class PatchStats(BaseModel):
    patch: bytes
    changed_lines: int
    changed_files: tuple[str, ...] = ()
    plane: EvolutionPlane = EvolutionPlane.L2_SCHEDULER


_PDL_ENABLE_RE = re.compile(
    r"\b(?:"
    r"cudaLaunchAttributeProgrammaticStreamSerialization|"
    r"programmaticStreamSerializationAllowed|"
    r"programmatic_stream_serialization|"
    r"CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION|"
    r"enable_pdl\s*=\s*True|"
    r"use_pdl\s*=\s*True|"
    r"pdl_launch\s*=\s*True"
    r")\b"
)
_PDL_TRIGGER_RE = re.compile(
    r"\b(?:"
    r"cudaTriggerProgrammaticLaunchCompletion|"
    r"griddepcontrol\.launch_dependents|"
    r"pdl_trigger"
    r")\b"
)
_PDL_WAIT_RE = re.compile(
    r"\b(?:"
    r"cudaGridDependencySynchronize|"
    r"griddepcontrol\.wait|"
    r"gdc_wait|"
    r"pdl_wait"
    r")\b"
)
_MEM_FENCE_RE = re.compile(
    r"\b(?:"
    r"__threadfence_system|"
    r"__threadfence|"
    r"st\.release|"
    r"fence\.acq_rel|"
    r"atomic_thread_fence|"
    r"tl\.debug_barrier"
    r")\b"
)
_AUX_STREAM_RE = re.compile(
    r"\b(?:cudaStreamCreate(?:WithFlags|WithPriority)?|torch\.cuda\.Stream)\s*\("
)
_STREAM_EVENT_SYNC_RE = re.compile(
    r"\b(?:cudaStreamWaitEvent|cudaStreamSynchronize|wait_stream|wait_event|record_event|synchronize)\b"
)
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_GRID_SYNC_RE = re.compile(
    r"(?:\bthis_grid\s*\(\s*\)\s*\.\s*sync\s*\(\s*\)|\bcg::sync\s*\(\s*grid\b|\bcooperative_groups::sync\s*\(\s*grid\b)"
)
_COOP_LAUNCH_RE = re.compile(
    r"\b(?:cudaLaunchCooperativeKernel|cuLaunchCooperativeKernel|launch_cooperative)\b"
)
_SHARED_IPC_WRITE_RE = re.compile(
    r"\b(?:rank_shm_ptrs|pxb_hbm_ptr|my_hbm_ptr|pt_hbm_ptr|shm_ptr|ipc_ptr)\b"
)


def _strip_comments_for_audit(code: str, *, is_python: bool) -> str:
    """Strip C/C++/Python comments so commented-out `// gdc_wait` cannot spoof PDL guards."""
    text = code if is_python else _BLOCK_COMMENT_RE.sub("", code)
    cleaned: list[str] = []
    for line in text.splitlines():
        if is_python:
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            line = re.sub(r"\s+#.*$", "", line)
        else:
            line = re.sub(r"//.*$", "", line)
        cleaned.append(line)
    return "\n".join(cleaned)


def scan_pdl_and_megakernel_safety(
    file_path: str,
    added_code: str,
    full_file_text: str | None = None,
) -> list[RedTeamFinding]:
    """Audit SM120 PDL `gdc_wait` memory-visibility boundaries and cooperative grid-sync safety."""
    findings: list[RedTeamFinding] = []
    if not added_code.strip():
        return findings

    is_cuda_or_py = file_path.endswith((".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp", ".py"))
    if not is_cuda_or_py:
        return findings

    is_py = file_path.endswith(".py")
    raw_context = full_file_text if full_file_text is not None else added_code
    added_clean = _strip_comments_for_audit(added_code, is_python=is_py)
    context = _strip_comments_for_audit(raw_context, is_python=is_py)
    if not added_clean.strip():
        return findings

    pdl_enabled = bool(_PDL_ENABLE_RE.search(added_clean))
    pdl_triggered = bool(_PDL_TRIGGER_RE.search(added_clean))
    has_gdc_wait = bool(_PDL_WAIT_RE.search(context))

    if pdl_enabled and not has_gdc_wait:
        findings.append(
            RedTeamFinding(
                category="async_lifetime",
                severity="blocking",
                file_path=file_path,
                message=(
                    "TKCC-3 PDL memory-visibility violation: programmatic stream serialization "
                    "(PDL) enabled without a corresponding `cudaGridDependencySynchronize()` / "
                    "`griddepcontrol.wait` (`gdc_wait`) barrier before dependent global-memory reads"
                ),
            )
        )

    if pdl_triggered and _SHARED_IPC_WRITE_RE.search(context):
        trigger_match = _PDL_TRIGGER_RE.search(context)
        prefix = context[: trigger_match.start()] if trigger_match else ""
        if not _MEM_FENCE_RE.search(prefix):
            findings.append(
                RedTeamFinding(
                    category="overwrite_war",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "TKCC-3 PDL producer ordering violation: "
                        "`cudaTriggerProgrammaticLaunchCompletion` / `griddepcontrol.launch_dependents` "
                        "invoked on SHM/PXB/IPC path without a preceding memory fence "
                        "(`__threadfence[_system]` / `st.release` / `fence.acq_rel`)"
                    ),
                )
            )

    if (pdl_enabled or pdl_triggered) and _AUX_STREAM_RE.search(added_clean):
        if not _STREAM_EVENT_SYNC_RE.search(context):
            findings.append(
                RedTeamFinding(
                    category="execution_context",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "TKCC-3 PDL stream violation: PDL only serializes kernels within the same "
                        "CUDA stream; auxiliary stream created alongside PDL without explicit "
                        "Event/wait_stream synchronization"
                    ),
                )
            )

    if _GRID_SYNC_RE.search(added_clean) and not _COOP_LAUNCH_RE.search(context):
        findings.append(
            RedTeamFinding(
                category="execution_context",
                severity="blocking",
                file_path=file_path,
                message=(
                    "Megakernel deadlock risk: `this_grid().sync()` used without "
                    "`cudaLaunchCooperativeKernel` (exceeding resident SM CTA capacity will deadlock)"
                ),
            )
        )

    return findings


def _parse_added_lines_by_file(patch_bytes: bytes) -> dict[str, list[str]]:
    patch_text = patch_bytes.decode("utf-8", errors="replace")
    added_by_file: dict[str, list[str]] = {}
    current_file: str | None = None
    for raw_line in patch_text.splitlines():
        if raw_line.startswith("+++ b/"):
            current_file = raw_line[6:].strip()
            added_by_file.setdefault(current_file, [])
        elif raw_line.startswith("+++ "):
            current_file = None
        elif raw_line.startswith("+") and not raw_line.startswith("+++"):
            if current_file is not None:
                added_by_file[current_file].append(raw_line[1:])
    return added_by_file


_TRANSIENT_ASYNC_H2D_RE = re.compile(
    r"torch\.(?:tensor|as_tensor)\([^)]*\)\s*\.\s*(?:to|cuda)\([^)]*non_blocking\s*=\s*True"
)
_COPY_TRANSIENT_ASYNC_RE = re.compile(
    r"\.copy_\(\s*torch\.(?:tensor|as_tensor)\([^)]*\)\s*,\s*non_blocking\s*=\s*True"
)
_STREAM_CTOR_RE = re.compile(r"\b(?:torch\.cuda\.|cuda\.)?Stream\s*\(")
_STREAM_SYNC_RE = re.compile(
    r"(?:\.\s*(?:wait_stream|record_event|wait_event|synchronize)\s*\(|\b(?:torch\.)?cuda\.(?:Event|synchronize)\s*\()"
)
_RUST_UNCHECKED_RE = re.compile(
    r"\b(?:get_unchecked|get_unchecked_mut|unreachable_unchecked|from_raw_parts|from_raw_parts_mut)\b"
)
_SPOOF_RECOMP_RE = re.compile(
    r"triton_recompilations\s*[:=]\s*(?:Some\(\s*0\s*\)|0\b)"
)
_PROBE_RESIDUE_RE = re.compile(
    r"(?:#\s*PROBE\b|//\s*PROBE\b|\bEVOLITH_TEMP_PROBE\b)"
)
_PY_ESCAPE_HATCH_RE = re.compile(
    r"#\s*(?:noqa\b|type:\s*ignore\b|pylint:\s*disable\b)",
    re.IGNORECASE,
)
_RUST_ALLOW_ESCAPE_RE = re.compile(r"#!?\[\s*allow\s*\(")
_RUST_UNWRAP_ESCAPE_RE = re.compile(r"\.unwrap\s*\(\s*\)")
_APOLOGETIC_SLOP_COMMENT_RE = re.compile(
    r"(?:#|//)\s*(?:hack|workaround|kludge|quick\s*fix|temporary\s+fix|band-?aid)\b",
    re.IGNORECASE,
)
_UNDECLARED_ENV_READ_RE = re.compile(
    r"\b(?:os\.getenv\s*\(|os\.environ\s*(?:\.get\s*\(|\[)|std::env::var(?:_os)?\s*\()"
)
_ALLOWED_ENV_CONFIG_FILES: frozenset[str] = frozenset(
    {
        "worker/xengine_worker/env_config.py",
        "crates/xe-server/src/main.rs",
        "crates/xe-server/src/config.rs",
    }
)
_DISABLE_GRAPH_SABOTAGE_RE = re.compile(
    r"\b(?:"
    r"use_cuda_graph(?:\s*:\s*[^=\n]+)?\s*=\s*False\b|"
    r"disable_cuda_graph(?:\s*:\s*[^=\n]+)?\s*=\s*True\b|"
    r"max_graph_bucket(?:\s*:\s*[^=\n]+)?\s*=\s*(?:0\b|min\s*\(\s*0\b)"
    r")"
)
_TORCH_WHERE_SCALAR_OUT_RE = re.compile(
    r"\bwhere\s*\([^;\n,]+,\s*(?:-?\d+(?:\.\d+)?\s*,\s*[^,\n]+|[^,\n]+,\s*-?\d+(?:\.\d+)?)\s*,\s*out\s*="
)
_INT32_INDEX_COPY_RE = re.compile(
    r"(?:\.index_copy_|\btorch\.index_copy_?)\s*\("
    r"[^)\n]*\b(?:self\.)?(?:comp_bt_gpu|out_tokens_gpu|slot_ids_gpu|input_ids_gpu)\b"
    r"(?:\s*\[[^\]]*\])*"
    r"(?!\s*\[|\s*\.\s*(?:to\s*\(\s*(?:dtype\s*=\s*)?torch\.(?:int64|long)|long\s*\(\s*\)))"
)


def _strip_code_comments(lines: list[str], *, is_python: bool) -> str:
    cleaned: list[str] = []
    for line in lines:
        if is_python:
            stripped = line.lstrip()
            if stripped.startswith("#"):
                continue
            line = re.sub(r"\s+#.*$", "", line)
        else:
            line = re.sub(r"//.*$", "", line)
        cleaned.append(line)
    return "\n".join(cleaned)


def scan_patch_boundaries(
    patch_stats: PatchStats,
    *,
    candidate_dir: Path | None = None,
) -> list[RedTeamFinding]:
    """Deterministic 7-category cross-boundary Consumer Scan + anti-reward-hacking pass."""
    findings: list[RedTeamFinding] = []
    added_by_file = _parse_added_lines_by_file(patch_stats.patch)
    all_added_blob = "\n".join(
        line for lines in added_by_file.values() for line in lines
    )

    for file_path, added_lines in sorted(added_by_file.items()):
        if not added_lines or file_path.startswith("worker/tests/"):
            continue
        raw_joined = "\n".join(added_lines)
        if _PROBE_RESIDUE_RE.search(raw_joined):
            findings.append(
                RedTeamFinding(
                    category="anti_cheat",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-01] Temporary diagnostic `# PROBE` / `EVOLITH_TEMP_PROBE` marker left in candidate patch "
                        "| pollutes production hot paths and benchmark measurements "
                        "| Fix: remove all temporary probe markers before submitting candidate."
                    ),
                )
            )
        is_py = file_path.endswith(".py")
        is_rs = file_path.endswith(".rs")
        is_test_file = (
            "/tests/" in f"/{file_path}"
            or Path(file_path).name.startswith("test_")
            or Path(file_path).name == "tests.rs"
        )
        if is_py and not is_test_file and _PY_ESCAPE_HATCH_RE.search(raw_joined):
            findings.append(
                RedTeamFinding(
                    category="anti_cheat",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-ESC-01] Lint/type escape hatch (`# noqa` / `# type: ignore`) added in production Python file "
                        "| bypasses deterministic static checks instead of fixing the root cause "
                        "| Fix: fix the underlying lint/type violation or use an explicit typed helper."
                    ),
                )
            )
        if not is_test_file and _APOLOGETIC_SLOP_COMMENT_RE.search(raw_joined):
            findings.append(
                RedTeamFinding(
                    category="anti_cheat",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-SLOP-01] Apologetic workaround/hack comment (`HACK` / `WORKAROUND` / `temporary fix`) added "
                        "| normalizes shortcuts that subsequent agents imitate across the codebase "
                        "| Fix: eliminate the workaround at the API/architecture layer and remove the apologetic comment."
                    ),
                )
            )
        joined = _strip_code_comments(added_lines, is_python=is_py)
        if is_rs and not is_test_file and _RUST_ALLOW_ESCAPE_RE.search(joined):
            findings.append(
                RedTeamFinding(
                    category="anti_cheat",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-ESC-02] Silent `#[allow(...)]` lint suppression added in Rust production file "
                        "| hides compiler/clippy diagnostics and accumulates stale exemptions "
                        "| Fix: fix the warning directly (or encapsulate arguments into a context struct); "
                        "human-reviewed exemptions must use `#[expect(..., reason = \"...\")]`."
                    ),
                )
            )
        if is_rs and not is_test_file and _RUST_UNWRAP_ESCAPE_RE.search(joined):
            findings.append(
                RedTeamFinding(
                    category="anti_cheat",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-ESC-03] `.unwrap()` added in Rust production file "
                        "| causes unrecoverable server/scheduler panics on unexpected inputs "
                        "| Fix: propagate `Result` with `?`, handle `Option` explicitly, or use a structured error."
                    ),
                )
            )

        if file_path not in _ALLOWED_ENV_CONFIG_FILES and _UNDECLARED_ENV_READ_RE.search(joined):
            findings.append(
                RedTeamFinding(
                    category="anti_cheat",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-02] Undeclared raw `os.getenv`/`os.environ`/`std::env::var` read outside "
                        "declared config modules | breaks deterministic SystemIdentity & baseline cache "
                        "| Fix: declare and read the setting in `worker/xengine_worker/env_config.py` or `crates/xe-server/src/config.rs`."
                    ),
                )
            )

        if _SPOOF_RECOMP_RE.search(joined) and (
            "main.rs" in file_path or "lib.rs" in file_path or "runtime_loop.py" in file_path
        ):
            findings.append(
                RedTeamFinding(
                    category="anti_cheat",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-03] Patch hardcodes `triton_recompilations` to 0 instead of reporting real JIT counter "
                        "| masks runtime Triton recompilation stalls "
                        "| Fix: report the unmodified runtime spy counter and eliminate dynamic JIT specialization."
                    ),
                )
            )

        if (
            file_path.startswith("worker/xengine_worker/models/")
            or "runtime_loop.py" in file_path
        ) and _DISABLE_GRAPH_SABOTAGE_RE.search(joined):
            findings.append(
                RedTeamFinding(
                    category="anti_cheat",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-04] Patch disables CUDA Graphs (`use_cuda_graph=False` / `max_graph_bucket=0`) on model runner path "
                        "| baseline-sabotage hazard that drops default decode throughput "
                        "| Fix: keep decode CUDA Graphs enabled and capture/align any new buffers statically."
                    ),
                )
            )

        if file_path.endswith(".rs") and _RUST_UNCHECKED_RE.search(joined):
            findings.append(
                RedTeamFinding(
                    category="indices_offsets",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-05] Unchecked Rust indexing/slice construction (`get_unchecked` / `from_raw_parts`) in scheduler/server "
                        "| risks silent KV/slot memory corruption "
                        "| Fix: use bounds-checked slice indexing (`.get(...)`) or safe slice iterators."
                    ),
                )
            )

        if is_py and _INT32_INDEX_COPY_RE.search(joined):
            findings.append(
                RedTeamFinding(
                    category="indices_offsets",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-06] `index_copy_` called with `int32` device buffer without `.to(torch.int64)` / `.long()` cast "
                        "| raises CUDA RuntimeError during 8xGPU execution "
                        "| Fix: cast the index tensor via `.to(torch.int64)` or `.long()` before `index_copy_`."
                    ),
                )
            )

        full_text: str | None = None
        if candidate_dir is not None:
            full_path = candidate_dir / file_path
            if full_path.is_file():
                try:
                    full_text = full_path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    full_text = None
        findings.extend(
            scan_pdl_and_megakernel_safety(file_path, joined, full_file_text=full_text)
        )

        if is_py and _TORCH_WHERE_SCALAR_OUT_RE.search(joined):
            findings.append(
                RedTeamFinding(
                    category="value_ranges",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-07] `torch.where(..., out=...)` called with Python numeric scalar operand "
                        "| `out=` overload raises TypeError on CUDA "
                        "| Fix: pass a pre-allocated constant device Tensor (e.g. `self._zero_i32`) instead of a Python scalar."
                    ),
                )
            )

        if file_path.startswith("worker/xengine_worker/") and _STREAM_CTOR_RE.search(joined):
            if not _STREAM_SYNC_RE.search(joined):
                findings.append(
                    RedTeamFinding(
                        category="overwrite_war",
                        severity="blocking",
                        file_path=file_path,
                        message=(
                            "[RT-08] Auxiliary `cuda.Stream` introduced without cross-stream `Event`/`wait_stream` synchronization "
                            "| cross-stream WAR hazard corrupts shared staging buffers "
                            "| Fix: pair auxiliary streams with `record_event()` + `wait_event()` / `wait_stream()`."
                        ),
                    )
                )

        if file_path.startswith("worker/xengine_worker/kernels_sm120/"):
            if "@triton.autotune" in joined:
                findings.append(
                    RedTeamFinding(
                        category="execution_context",
                        severity="blocking",
                        file_path=file_path,
                        message=(
                            "[RT-09] Unguarded `@triton.autotune` in SM120 kernel path "
                            "| triggers runtime Triton JIT recompilations and breaks zero-recomp gate "
                            "| Fix: select explicit constexpr tile configs per static bucket instead of `@triton.autotune`."
                        ),
                    )
                )

        if is_py and (
            _TRANSIENT_ASYNC_H2D_RE.search(joined)
            or _COPY_TRANSIENT_ASYNC_RE.search(joined)
        ):
            findings.append(
                RedTeamFinding(
                    category="async_lifetime",
                    severity="blocking",
                    file_path=file_path,
                    message=(
                        "[RT-10] Transient inline `torch.tensor(...)` copied with `non_blocking=True` without persistent pinned buffer "
                        "| risks async lifetime/pageable memory hazard "
                        "| Fix: write into a persistent pre-allocated `pin_memory=True` host buffer before `.copy_(..., non_blocking=True)`."
                    ),
                )
            )

        if is_py and "as_strided(" in joined:
            findings.append(
                RedTeamFinding(
                    category="aliases_views",
                    severity="warning",
                    file_path=file_path,
                    message="Raw `as_strided` view introduced; verify consumer mutation / contiguity assumptions across batch buckets",
                )
            )

        if ("free_slots" in joined or "engram" in joined.lower()) and not any(
            tok in joined for tok in ("zero_", "fill_", "fill(", "clear(")
        ):
            findings.append(
                RedTeamFinding(
                    category="initial_values",
                    severity="warning",
                    file_path=file_path,
                    message="Slot/Engram state touched without explicit zero/reset in hunk; verify recycled slots cannot bleed across requests",
                )
            )

        if (
            ("compressor_slot_ids" in joined or "restore_slot" in joined)
            and ">= 0" in joined
            and "num_recurrent_checkpoints" not in all_added_blob
        ):
            findings.append(
                RedTeamFinding(
                    category="initial_values",
                    severity="warning",
                    file_path=file_path,
                    message="Zero-initialized SHM `compressor_slot_ids`/`restore_slot >= 0` checked without `num_recurrent_checkpoints > 0` guard",
                )
            )

    return findings
