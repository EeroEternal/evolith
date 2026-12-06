"""Adversarial Rag-Tile, SplitMix64 Canary Redzone & Numerical Pathology Parity Suite.

Operationalizes the concrete bug classes uncovered across production GPU kernels
(*TensorLean*, arXiv:2612.05654: 42 out-of-bounds/neighbor overwrites + 23 numerical
`NaN`/overflow faults) into fast, deterministic pre-cold-court verification primitives:

1. **Rag-Tile & Padded-Stride Shape Suites (`generate_adversarial_shape_suite`)**:
   - Non-multiple-of-tile expert group sizes (`M_g in {0, 1, 7, 63, 127, 129}` vs `BLOCK_M=128`,
     catching DeepGEMM-style tail writes into the next expert group's rows);
   - Padded head-dimension gaps (`rotary_dim == head_dim < max_head_dim`, e.g., `80 < 96`,
     catching FlashAttention-3 `append_kv` silent adjacent-head KV-cache corruption);
   - Empty / zero-column varlen page tables (`(batch, 0)`, catching FlashAttention-4 `#3165`)
     and wide reduction rows (`65537 > 65536`, catching Liger `#1525`).
2. **Position-Unique SplitMix64 Canary Redzones (`CanaryRedzoneSpec`, `verify_canary_bytes`)**:
   - Deterministic position-dependent SplitMix64 byte fingerprints (avoiding uniform padding
     constants that miss intra-buffer copy shifts) across leading/trailing redzones and
     untouched neighbor slices (adjacent heads, padding rows `m >= M_valid`, neighbor KV pages).
   - Emits exact witness coordinates (`[Evolith-Canary-01..03]`) usable directly by
     `TreeSearch` (`SurgicalRepairCategory.PTX_OR_BOUNDARY_WITNESS`).
3. **Extreme Numerical Pathologies (`generate_numerical_pathology_cases`)**:
   - All-`-inf` initial mask tiles (`m - m_new = NaN` trap in online softmax / cross-entropy),
   - Single finite element surrounded by `-inf`, all-zero RMSNorm rows, and FP8/NVFP4
     saturation edges (`±448.0` E4M3, `±6.0` E2M1).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import StrEnum
import math
import struct
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AdversarialOpFamily(StrEnum):
    MOE_GROUPED_GEMM = "moe_grouped_gemm"
    PAGED_KV_APPEND_ROPE = "paged_kv_append_rope"
    ONLINE_SOFTMAX_OR_NORM = "online_softmax_or_norm"
    MLA_OR_VARLEN_ATTN = "mla_or_varlen_attn"


class NumericalPathologyKind(StrEnum):
    ALL_NEG_INF_FIRST_TILE = "all_neg_inf_first_tile"
    ALL_NEG_INF_FULL_ROW = "all_neg_inf_full_row"
    SINGLE_FINITE_AMONG_NEG_INF = "single_finite_among_neg_inf"
    ZERO_VARIANCE_ROW = "zero_variance_row"
    FP8_E4M3_SATURATION_EDGE = "fp8_e4m3_saturation_edge"
    NVFP4_E2M1_SATURATION_EDGE = "nvfp4_e2m1_saturation_edge"


class AdversarialShapeCase(BaseModel):
    """One boundary shape/stride configuration targeting a known GPU kernel bug archetype."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    op_family: AdversarialOpFamily
    bug_archetype: str
    params: dict[str, Any]
    tail_slack_rows: int = Field(default=64, ge=0)


class NumericalPathologyCase(BaseModel):
    """Deterministic 1D/row numerical stress vector targeting `NaN`/overflow traps."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    kind: NumericalPathologyKind
    block_size: int = Field(ge=1)
    values: tuple[float, ...]
    allow_all_masked_zero_or_neg_inf: bool = False
    description: str


class CanaryRegionSlice(BaseModel):
    """Byte range `[byte_offset, byte_offset + byte_length)` that MUST remain bit-exact untouched."""

    model_config = ConfigDict(frozen=True)

    region_name: str
    byte_offset: int = Field(ge=0)
    byte_length: int = Field(ge=1)


class CanaryCorruptionWitness(BaseModel):
    """Pinpoint byte-level witness of an out-of-bounds or neighbor-slice overwrite."""

    model_config = ConfigDict(frozen=True)

    region_name: str
    relative_byte_offset: int = Field(ge=0)
    absolute_byte_offset: int = Field(ge=0)
    corrupted_byte_count: int = Field(ge=1)
    expected_hex_prefix: str
    actual_hex_prefix: str

    def format_diagnostic(self, *, context_label: str = "kernel") -> str:
        return (
            f"[Evolith-Canary-01] Silent out-of-bounds write detected in `{context_label}` region "
            f"`{self.region_name}` at byte +{self.relative_byte_offset} "
            f"(abs offset {self.absolute_byte_offset}, {self.corrupted_byte_count} corrupted bytes: "
            f"expected 0x{self.expected_hex_prefix}, got 0x{self.actual_hex_prefix}) "
            "| unmasked tail loop or padded-stride offset wrote into neighbor slice / redzone "
            "| Fix: guard global stores with exact bounds predicate (e.g., `row < M_valid && col < D_valid`)."
        )


class CanaryAuditReport(BaseModel):
    """Result of auditing canary redzones and numerical finiteness after kernel execution."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    checked_regions: int = Field(ge=0)
    checked_canary_bytes: int = Field(ge=0)
    non_finite_output_elements: int = Field(default=0, ge=0)
    witnesses: tuple[CanaryCorruptionWitness, ...] = ()
    reasons: tuple[str, ...] = ()


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def build_canary_pattern(byte_length: int, *, seed: int = 0xE701174C0DE5AFEA, base_offset: int = 0) -> bytes:
    """Generate deterministic, position-unique IEEE-finite canary bytes via SplitMix64.

    Avoids `0x00`, `0xFF`, and IEEE-754 `NaN`/`Inf` exponent-all-ones patterns in 16-bit words
    so canary regions remain valid finite BF16/FP16 values if speculatively loaded under masks,
    while uniquely fingerprinting every 8-byte aligned position.
    """
    if byte_length <= 0:
        return b""
    out = bytearray(byte_length)
    start_word = base_offset // 8
    end_word = (base_offset + byte_length + 7) // 8
    for word_idx in range(start_word, end_word):
        raw = _splitmix64(seed ^ word_idx)
        word_bytes = struct.pack("<Q", raw)
        # Clear bit 10 in each 16-bit lane (`0x7C00`/`0x7F80` exponent MSB cluster) so neither
        # FP16 nor BF16 interprets the sentinel as NaN/Inf on masked/predicated hardware loads,
        # and set bit 0 so no lane is ever all-zero.
        safe_lanes = bytearray(8)
        for lane in range(4):
            lo = word_bytes[2 * lane] | 0x01
            hi = word_bytes[2 * lane + 1] & 0xBF
            if hi == 0:
                hi = 0x3C
            safe_lanes[2 * lane] = lo
            safe_lanes[2 * lane + 1] = hi
        for i in range(8):
            abs_pos = word_idx * 8 + i
            rel_pos = abs_pos - base_offset
            if 0 <= rel_pos < byte_length:
                out[rel_pos] = safe_lanes[i]
    return bytes(out)


def verify_canary_bytes(
    actual_buffer: bytes | bytearray | memoryview,
    regions: Sequence[CanaryRegionSlice],
    *,
    seed: int = 0xE701174C0DE5AFEA,
    context_label: str = "kernel",
) -> CanaryAuditReport:
    """Verify that every registered `CanaryRegionSlice` matches its exact SplitMix64 fingerprint."""
    mv = memoryview(actual_buffer)
    total_len = len(mv)
    witnesses: list[CanaryCorruptionWitness] = []
    reasons: list[str] = []
    checked_bytes = 0

    for reg in regions:
        end = reg.byte_offset + reg.byte_length
        if end > total_len:
            reasons.append(
                f"[Evolith-Canary-03] Canary region `{reg.region_name}` [{reg.byte_offset}, {end}) "
                f"exceeds buffer size {total_len} B "
                "| invalid test harness slice bounds "
                "| Fix: allocate backing buffer >= max canary region end."
            )
            continue
        expected = build_canary_pattern(reg.byte_length, seed=seed, base_offset=reg.byte_offset)
        actual = mv[reg.byte_offset : end].tobytes()
        checked_bytes += reg.byte_length
        if actual != expected:
            first_diff = next(i for i in range(reg.byte_length) if actual[i] != expected[i])
            corrupted_count = sum(1 for a, b in zip(actual, expected, strict=True) if a != b)
            exp_hex = expected[first_diff : min(first_diff + 8, reg.byte_length)].hex()
            act_hex = actual[first_diff : min(first_diff + 8, reg.byte_length)].hex()
            wit = CanaryCorruptionWitness(
                region_name=reg.region_name,
                relative_byte_offset=first_diff,
                absolute_byte_offset=reg.byte_offset + first_diff,
                corrupted_byte_count=corrupted_count,
                expected_hex_prefix=exp_hex,
                actual_hex_prefix=act_hex,
            )
            witnesses.append(wit)
            reasons.append(wit.format_diagnostic(context_label=context_label))

    return CanaryAuditReport(
        passed=(len(reasons) == 0),
        checked_regions=len(regions),
        checked_canary_bytes=checked_bytes,
        witnesses=tuple(witnesses),
        reasons=tuple(reasons),
    )


def generate_adversarial_shape_suite(
    op_family: AdversarialOpFamily,
    *,
    tile_m: int = 128,
    max_head_dim: int = 96,
) -> tuple[AdversarialShapeCase, ...]:
    """Generate deterministic rag-tile and padded-stride edge cases for `op_family`."""
    if op_family == AdversarialOpFamily.MOE_GROUPED_GEMM:
        return (
            AdversarialShapeCase(
                case_id="moe_rag_group_tail_71_57",
                op_family=op_family,
                bug_archetype="DeepGEMM non-multiple-of-BLOCK_M group tail overwrite into next expert",
                params={"group_rows": (72, 71, 0, 129), "tile_m": tile_m, "n": 256, "k": 512},
                tail_slack_rows=tile_m,
            ),
            AdversarialShapeCase(
                case_id="moe_single_token_and_empty_experts",
                op_family=op_family,
                bug_archetype="Zero-row and 1-row expert groups with unaligned contiguous layout",
                params={"group_rows": (0, 1, 127, 0, 7), "tile_m": tile_m, "n": 256, "k": 256},
                tail_slack_rows=tile_m,
            ),
        )
    if op_family == AdversarialOpFamily.PAGED_KV_APPEND_ROPE:
        head_dim = max(16, max_head_dim - 16)
        return (
            AdversarialShapeCase(
                case_id="kv_append_rotary_equals_headdim_below_cap",
                op_family=op_family,
                bug_archetype="FA-3 append_kv rotary_dim == head_dim < kHeadDim neighbor-head overwrite",
                params={
                    "batch_size": 3,
                    "num_kv_heads": 4,
                    "head_dim": head_dim,
                    "rotary_dim": head_dim,
                    "max_head_dim": max_head_dim,
                    "page_size": 16,
                },
                tail_slack_rows=16,
            ),
            AdversarialShapeCase(
                case_id="kv_paged_zero_col_empty_table",
                op_family=op_family,
                bug_archetype="FA-4 #3165 varlen paged KV with zero-column page_table (num_pages=0)",
                params={
                    "batch_size": 2,
                    "q_lens": (0, 0),
                    "page_table_shape": (2, 0),
                    "head_dim": head_dim,
                    "page_size": 64,
                },
                tail_slack_rows=0,
            ),
        )
    if op_family == AdversarialOpFamily.ONLINE_SOFTMAX_OR_NORM:
        return (
            AdversarialShapeCase(
                case_id="reduction_prime_rag_cols_129_2049",
                op_family=op_family,
                bug_archetype="Unmasked prologue/epilogue vectorization tail on prime column widths",
                params={"rows": 5, "cols_list": (1, 17, 127, 129, 2049), "block_n": 128},
                tail_slack_rows=4,
            ),
            AdversarialShapeCase(
                case_id="reduction_wide_row_past_65536",
                op_family=op_family,
                bug_archetype="Liger #1525 multi-block softmax width > 65536",
                params={"rows": 2, "cols_list": (65537,), "block_n": 1024},
                tail_slack_rows=2,
            ),
        )
    return (
        AdversarialShapeCase(
            case_id="mla_mixed_decode_and_rag_chunk_129",
            op_family=AdversarialOpFamily.MLA_OR_VARLEN_ATTN,
            bug_archetype="Mixed 1-token decode + 129-token rag chunked prefill in single varlen step",
            params={
                "q_lens": (1, 129, 1, 63),
                "kv_lens": (17, 2049, 4097, 63),
                "d_nope": 448,
                "d_rope": 64,
            },
            tail_slack_rows=32,
        ),
    )


def generate_numerical_pathology_cases(*, block_size: int = 128) -> tuple[NumericalPathologyCase, ...]:
    """Generate deterministic numerical edge vectors catching `-inf - (-inf) = NaN` & overflow."""
    if block_size < 4:
        raise ValueError(f"block_size must be >= 4, got {block_size}")
    neg_inf = -math.inf
    return (
        NumericalPathologyCase(
            case_id="first_tile_all_neg_inf_then_valid",
            kind=NumericalPathologyKind.ALL_NEG_INF_FIRST_TILE,
            block_size=block_size,
            values=(*([neg_inf] * block_size), *([0.25, -0.5, 1.0, 0.0] * (block_size // 4))),
            allow_all_masked_zero_or_neg_inf=False,
            description=(
                "First tile is 100% `-inf` followed by finite values; catches online softmax "
                "`exp(m_old - m_new)` computing `exp(-inf - (-inf)) = NaN` (Liger #1660)."
            ),
        ),
        NumericalPathologyCase(
            case_id="full_row_all_neg_inf",
            kind=NumericalPathologyKind.ALL_NEG_INF_FULL_ROW,
            block_size=block_size,
            values=tuple([neg_inf] * block_size),
            allow_all_masked_zero_or_neg_inf=True,
            description="Entire masked row is `-inf`; must never emit `NaN`.",
        ),
        NumericalPathologyCase(
            case_id="single_finite_token_among_neg_inf",
            kind=NumericalPathologyKind.SINGLE_FINITE_AMONG_NEG_INF,
            block_size=block_size,
            values=(*([neg_inf] * (block_size - 1)), -12.5, *([neg_inf] * block_size)),
            allow_all_masked_zero_or_neg_inf=False,
            description="Single unmasked negative logit surrounded by `-inf` across two tiles.",
        ),
        NumericalPathologyCase(
            case_id="zero_variance_all_zeros_row",
            kind=NumericalPathologyKind.ZERO_VARIANCE_ROW,
            block_size=block_size,
            values=tuple([0.0] * block_size),
            allow_all_masked_zero_or_neg_inf=False,
            description="All-zero activation row checking RMSNorm `rsqrt(var + eps)` finiteness.",
        ),
        NumericalPathologyCase(
            case_id="fp8_e4m3_max_finite_448_alternating",
            kind=NumericalPathologyKind.FP8_E4M3_SATURATION_EDGE,
            block_size=block_size,
            values=tuple(448.0 if i % 2 == 0 else -448.0 for i in range(block_size)),
            allow_all_masked_zero_or_neg_inf=False,
            description="Alternating ±448.0 (FP8 E4M3 max finite) checking FP16/FP32 sum-of-squares overflow.",
        ),
        NumericalPathologyCase(
            case_id="nvfp4_e2m1_max_finite_6_subnormal_mix",
            kind=NumericalPathologyKind.NVFP4_E2M1_SATURATION_EDGE,
            block_size=block_size,
            values=tuple(6.0 if i % 3 == 0 else (2.0**-14 if i % 3 == 1 else -6.0) for i in range(block_size)),
            allow_all_masked_zero_or_neg_inf=False,
            description="NVFP4 E2M1 ±6.0 mixed with FP16 subnormals checking block-scale division-by-zero.",
        ),
    )


def evaluate_numerical_pathology_outputs(
    case: NumericalPathologyCase,
    outputs: Sequence[float],
) -> tuple[bool, str | None]:
    """Check outputs produced for `case` for illegal `NaN` or unexpected `Inf` propagation."""
    nan_indices = [idx for idx, val in enumerate(outputs) if math.isnan(val)]
    if nan_indices:
        return (
            False,
            f"[Evolith-Canary-02] Numerical pathology `{case.case_id}` ({case.kind.value}) produced "
            f"{len(nan_indices)} `NaN` output(s) (first at index {nan_indices[0]}) "
            "| `-inf - (-inf)` online max update or `0/0` block-scale division poisoned reduction "
            "| Fix: guard `-inf` accumulator initialization (`m_old == -inf ? 0.0 : exp(m_old - m_new)`).",
        )
    if not case.allow_all_masked_zero_or_neg_inf:
        inf_indices = [idx for idx, val in enumerate(outputs) if math.isinf(val)]
        if inf_indices:
            return (
                False,
                f"[Evolith-Canary-02] Numerical pathology `{case.case_id}` ({case.kind.value}) produced "
                f"{len(inf_indices)} `Inf` output(s) (first at index {inf_indices[0]}) "
                "| intermediate FP16/BF16 accumulator overflowed finite range "
                "| Fix: accumulate reductions and squares in FP32 before downcast.",
            )
    return True, None


def run_torch_canary_row_audit(
    kernel_fn: Callable[[Any], None],
    *,
    valid_rows: int,
    row_elements: int,
    leading_canary_rows: int = 8,
    trailing_canary_rows: int = 64,
    dtype_name: str = "bfloat16",
    device: str = "cuda",
    seed: int = 0xE701174C0DE5AFEA,
    context_label: str = "kernel",
) -> CanaryAuditReport:
    """Execute `kernel_fn(valid_slice_tensor)` inside a SplitMix64 canary-guarded GPU/CPU arena.

    Allocates `(leading_canary_rows + valid_rows + trailing_canary_rows, row_elements)`, fills
    the entire backing storage with deterministic SplitMix64 canary bytes, passes ONLY the
    middle `valid_rows` view `arena[leading_canary_rows : leading_canary_rows + valid_rows]`
    (whose underlying device pointer sits directly adjacent to leading & trailing canary rows!),
    synchronizes, and verifies both 100% bit-exact redzone preservation and output finiteness.
    """
    import torch

    dtype = getattr(torch, dtype_name)
    total_rows = leading_canary_rows + valid_rows + trailing_canary_rows
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    row_bytes = row_elements * elem_bytes
    total_bytes = total_rows * row_bytes

    canary_host = build_canary_pattern(total_bytes, seed=seed, base_offset=0)
    raw_u8 = torch.frombuffer(bytearray(canary_host), dtype=torch.uint8).to(device=device)
    arena = raw_u8.view(dtype).view(total_rows, row_elements)
    valid_view = arena[leading_canary_rows : leading_canary_rows + valid_rows]

    kernel_fn(valid_view)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    after_bytes = raw_u8.detach().cpu().numpy().tobytes()
    regions: list[CanaryRegionSlice] = []
    if leading_canary_rows > 0:
        regions.append(
            CanaryRegionSlice(
                region_name=f"leading_rows[0:{leading_canary_rows}]",
                byte_offset=0,
                byte_length=leading_canary_rows * row_bytes,
            )
        )
    if trailing_canary_rows > 0:
        regions.append(
            CanaryRegionSlice(
                region_name=f"trailing_rows[{leading_canary_rows + valid_rows}:{total_rows}]",
                byte_offset=(leading_canary_rows + valid_rows) * row_bytes,
                byte_length=trailing_canary_rows * row_bytes,
            )
        )

    base_report = verify_canary_bytes(
        after_bytes,
        regions,
        seed=seed,
        context_label=context_label,
    )
    non_finite = 0
    reasons = list(base_report.reasons)
    if valid_rows > 0 and valid_view.is_floating_point():
        non_finite = int((~torch.isfinite(valid_view)).sum().item())
        if non_finite > 0:
            reasons.append(
                f"[Evolith-Canary-02] `{context_label}` emitted {non_finite} non-finite (`NaN`/`Inf`) "
                f"element(s) inside valid slice `({valid_rows}, {row_elements})` "
                "| numerical overflow or unmasked `-inf` propagation "
                "| Fix: accumulate in FP32 and guard masked lanes."
            )
    return CanaryAuditReport(
        passed=(len(reasons) == 0),
        checked_regions=base_report.checked_regions,
        checked_canary_bytes=base_report.checked_canary_bytes,
        non_finite_output_elements=non_finite,
        witnesses=base_report.witnesses,
        reasons=tuple(reasons),
    )
