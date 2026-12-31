"""Deterministic Triton / CUDA Compilation Artifact & Reduction-Layout Auto-Extractor (`[Evolith-Drift-04]`).

Bridges Round-6 / Round-7 kernel evolution trials directly into Evolith's Lachesis-grade
admission gates (`evaluate_hot_prescreen`, `diagnose_parity_report`) without relying on
hand-authored or candidate-self-reported metadata:

1. **Triton AST Reduction & Schedule Extractor (`extract_triton_kernel_reduction_spec`)**:
   - Parses `@triton.jit` + `@triton.autotune` Python source (resolving module-level `tl` / `constexpr` /
     `Config` aliases, `CONFIGS` lists & list comprehensions, `.sum()` tensor methods, `Tuple`/`NamedExpr`
     assignments, and caller-to-helper argument dtype propagation across transitive `@triton.jit` callees).
   - Fails closed when `> 1` uncalled `@triton.jit` roots exist without an explicit `kernel_name`
     (ignoring self-recursive edges so dead self-calls cannot hide a kernel from root detection).
2. **Compiled PTX Cache Discovery (`discover_compiled_ptx_artifact`)**:
   - Collects ALL matching `.ptx` specializations (including every `@triton.autotune` variant)
     from a `.ptx` file or Triton cache/build directory, disambiguating `.entry` names while
     preserving `.param` identifiers intact for `allowed_output_params` confinement.
3. **AST-vs-PTX Cross-Validation, Sealed `gate_payload` & Trusted ABI Confinement (`build_triton_evolution_audit_bundle`)**:
   - Cross-checks AST `uses_fp_atomic_add` and `accumulate_dtype` against compiled PTX per `.entry`
     (global/generic FP `atom.*`/`red.*`/`cp.reduce.async.bulk`, narrow MMA accumulators, and
     per-entry half-only arithmetic), failing closed whenever PTX contradicts AST claims.
   - Resolves `trusted_output_arg_names` EXCLUSIVELY against the frozen incumbent ABI signature
     (requiring `cand_rt == inc_rt`, 1-to-1 non-aggregate PTX `.param` arity, and exact positional
     correspondence to block `.param` name-spoofing and `tl.constexpr` shift attacks).
   - Seals `"kernel_audit_passed"` and `"kernel_audit_violations"` directly inside `gate_payload`
     so downstream admission gates (`evaluate_hot_prescreen`, `diagnose_parity_report`,
     `evaluate_candidate`) reject failed audit bundles unconditionally.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path

from evolith.formal.ptx_safety import (
    PtxModuleSignature,
    format_canonical_output_param_grant,
    inspect_ptx_module_signature,
)
from evolith.formal.triton_audit.ast_spec import (
    CompiledPtxArtifact,
    TritonKernelReductionSpec,
)

_TRITON_LEGACY_SPEC_RE = re.compile(r"^0d[0-9cde_]*$")
_NUMBERED_PARAM_SUFFIX_RE = re.compile(r"(?:^|_)param_(\d+)$")
_INTERNAL_AUTOTUNE_SUFFIX_RE = re.compile(r"^(?P<base>.+)__autotune_spec_(?P<idx>[1-9]\d*)$")


def _consume_itanium_source_name(symbol: str, pos: int) -> tuple[str, int] | None:
    """Parse an Itanium `<source-name>` (`<positive-length><identifier>`) starting at `pos`."""
    n = len(symbol)
    if pos >= n or not symbol[pos].isdigit() or symbol[pos] == "0":
        return None
    start = pos
    while pos < n and symbol[pos].isdigit():
        pos += 1
    seg_len = int(symbol[start:pos])
    if seg_len <= 0 or pos + seg_len > n:
        return None
    seg = symbol[pos : pos + seg_len]
    if not all(c.isalnum() or c in "_$" for c in seg):
        return None
    return seg, pos + seg_len


def _step_itanium_token(symbol: str, idx: int, depth: int) -> tuple[int, int] | None:
    """Advance one token in an Itanium C++ ABI `<type>` / `<template-arg>`, tracking `... E` scope depth."""
    n = len(symbol)
    ch = symbol[idx]
    if ch == "E":
        if depth <= 0:
            return None
        return idx + 1, depth - 1
    if ch in ("I", "N", "J", "X", "F", "Z"):
        return idx + 1, depth + 1
    if ch == "D":
        if idx + 1 >= n:
            return None
        nxt = symbol[idx + 1]
        if nxt in ("t", "T"):
            return idx + 2, depth + 1
        if nxt == "v":
            j = idx + 2
            if j < n and symbol[j].isdigit():
                while j < n and symbol[j].isdigit():
                    j += 1
                if j >= n or symbol[j] != "_":
                    return None
                return j + 1, depth
            if j < n and symbol[j] == "_":
                return j + 1, depth
            return j, depth
        if nxt == "F":
            j = idx + 2
            start = j
            while j < n and symbol[j].isdigit():
                j += 1
            if j == start or j >= n:
                return None
            if symbol[j] == "_" or symbol[j].isalpha():
                return j + 1, depth
            return None
        return idx + 2, depth
    if ch == "S":
        if idx + 1 >= n:
            return None
        nxt = symbol[idx + 1]
        if nxt in "tasbiod_":
            return idx + 2, depth
        j = idx + 1
        while j < n and (symbol[j].isdigit() or ("A" <= symbol[j] <= "Z")):
            j += 1
        if j == idx + 1 or j >= n or symbol[j] != "_":
            return None
        return j + 1, depth
    if ch == "T":
        j = idx + 1
        while j < n and symbol[j].isdigit():
            j += 1
        if j >= n or symbol[j] != "_":
            return None
        return j + 1, depth
    if ch == "A":
        j = idx + 1
        if j < n and symbol[j].isdigit():
            while j < n and symbol[j].isdigit():
                j += 1
            if j >= n or symbol[j] != "_":
                return None
            return j + 1, depth
        if j < n and symbol[j] == "_":
            return j + 1, depth
        return j, depth
    if ch == "L":
        j = idx + 1
        if j >= n:
            return None
        if symbol[j : j + 2] == "_Z":
            return j, depth + 1
        if symbol[j] == "N":
            after_n = _skip_itanium_e_scope(symbol, j)
            if after_n is None:
                return None
            j = after_n
        elif symbol[j].isdigit():
            after_id = _consume_itanium_source_name(symbol, j)
            if after_id is None:
                return None
            j = after_id[1]
            if j < n and symbol[j] == "I":
                after_tpl = _skip_itanium_e_scope(symbol, j)
                if after_tpl is None:
                    return None
                j = after_tpl
        elif symbol[j] == "S":
            st = _step_itanium_token(symbol, j, depth)
            if st is None:
                return None
            j = st[0]
        elif symbol[j : j + 2] == "Dn":
            j += 2
        else:
            j += 1
        end_lit = symbol.find("E", j)
        if end_lit < 0:
            return None
        if not all(c.isalnum() or c in "_-" for c in symbol[j:end_lit]):
            return None
        return end_lit + 1, depth
    if ch == "f" and symbol[idx : idx + 2] == "fp":
        j = idx + 2
        while j < n and symbol[j] in "rVK":
            j += 1
        while j < n and symbol[j].isdigit():
            j += 1
        if j >= n or symbol[j] != "_":
            return None
        return j + 1, depth
    if ch.isdigit():
        res = _consume_itanium_source_name(symbol, idx)
        if res is None:
            return None
        return res[1], depth
    if not (ch.isalnum() or ch in "_$"):
        return None
    return idx + 1, depth


def _skip_itanium_e_scope(symbol: str, pos: int) -> int | None:
    """Advance past a balanced `... E` Itanium scope (`I...E`, `N...E`, etc.), or None if malformed."""
    n = len(symbol)
    if pos >= n:
        return None
    st = _step_itanium_token(symbol, pos, 0)
    if st is None or st[1] != 1:
        return None
    idx, depth = st
    while idx < n and depth > 0:
        st = _step_itanium_token(symbol, idx, depth)
        if st is None:
            return None
        idx, depth = st
    return idx if depth == 0 else None


def _validate_itanium_bare_function_tail(symbol: str, pos: int) -> bool:
    """Verify `<bare-function-type>` tail has >=1 token and balanced `... E` scopes with no extra `E`."""
    n = len(symbol)
    if pos >= n:
        return False
    idx = pos
    depth = 0
    while idx < n:
        st = _step_itanium_token(symbol, idx, depth)
        if st is None:
            return False
        idx, depth = st
    return depth == 0


def _demangle_itanium_kernel_basename(symbol: str) -> str | None:
    """Extract the exact unqualified function identifier from an Itanium C++ ABI `_Z...` `.entry` symbol."""
    if not symbol.startswith("_Z") or len(symbol) < 4:
        return None
    n = len(symbol)
    if symbol.startswith("_ZN"):
        pos = 3
        while pos < n and symbol[pos] in "rVK":
            pos += 1
        segments: list[str] = []
        if pos < n and symbol[pos : pos + 2] == "St":
            segments.append("std")
            pos += 2
        while pos < n and symbol[pos] != "E":
            if symbol[pos] == "S" and not segments:
                st = _step_itanium_token(symbol, pos, 0)
                if st is None or st[1] != 0:
                    return None
                segments.append("<subst>")
                pos = st[0]
                if pos < n and symbol[pos] == "I":
                    after_tpl = _skip_itanium_e_scope(symbol, pos)
                    if after_tpl is None:
                        return None
                    pos = after_tpl
                continue
            src = _consume_itanium_source_name(symbol, pos)
            if src is None:
                return None
            seg, pos = src
            segments.append(seg)
            if pos < n and symbol[pos] == "I":
                after_tpl = _skip_itanium_e_scope(symbol, pos)
                if after_tpl is None:
                    return None
                pos = after_tpl
        if pos >= n or symbol[pos] != "E" or not segments or segments[-1] == "<subst>":
            return None
        pos += 1
        while pos < n and symbol[pos] in "rVKRO":
            pos += 1
        if not _validate_itanium_bare_function_tail(symbol, pos):
            return None
        return segments[-1]

    src = _consume_itanium_source_name(symbol, 2)
    if src is None:
        return None
    fn_name, pos = src
    if pos < n and symbol[pos] == "I":
        after_tpl = _skip_itanium_e_scope(symbol, pos)
        if after_tpl is None:
            return None
        pos = after_tpl
    if not _validate_itanium_bare_function_tail(symbol, pos):
        return None
    return fn_name


def _strip_internal_autotune_suffix(
    entry_name: str,
    *,
    allow_internal_autotune_suffix: bool,
) -> str | None:
    if "__autotune_spec_" not in entry_name:
        return entry_name
    if not allow_internal_autotune_suffix:
        return None
    m = _INTERNAL_AUTOTUNE_SUFFIX_RE.fullmatch(entry_name)
    if m is None or "__autotune_spec_" in m.group("base"):
        return None
    return m.group("base")


def _entry_name_matches_kernel(
    entry_name: str,
    kernel_name: str,
    *,
    allow_internal_autotune_suffix: bool = False,
) -> bool:
    if not entry_name or not kernel_name:
        return False
    base_entry = _strip_internal_autotune_suffix(
        entry_name,
        allow_internal_autotune_suffix=allow_internal_autotune_suffix,
    )
    if base_entry is None:
        return False
    if base_entry == kernel_name:
        return True
    prefix = f"{kernel_name}_"
    if base_entry.startswith(prefix):
        suffix = base_entry[len(prefix) :]
        if _TRITON_LEGACY_SPEC_RE.fullmatch(suffix) is not None:
            return True
    return _demangle_itanium_kernel_basename(base_entry) == kernel_name


def discover_compiled_ptx_artifact(
    artifact_path: Path,
    *,
    kernel_name: str | None = None,
) -> CompiledPtxArtifact:
    """Discover and validate compiled `.ptx` file(s) from a path or Triton cache directory."""
    if not artifact_path.exists():
        raise ValueError(
            f"[Evolith-Drift-04] Compiled PTX artifact path `{artifact_path}` does not exist "
            "| missing compiled PTX artifact "
            "| Fix: compile the candidate kernel and pass a valid `.ptx` file or Triton cache directory."
        )

    if artifact_path.is_file():
        candidate_files = [artifact_path]
    else:
        candidate_files = sorted(p for p in artifact_path.rglob("*.ptx") if p.is_file())

    if not candidate_files:
        raise ValueError(
            f"[Evolith-Drift-04] Directory `{artifact_path}` contains zero `.ptx` files "
            "| empty Triton/CUDA build cache cannot certify PTX safety "
            "| Fix: ensure `.ptx` emission is enabled in the kernel build/cache directory."
        )

    matched_files: list[Path] = []
    matched_texts: list[str] = []
    all_seen_entries: list[str] = []
    for pf in candidate_files:
        txt = pf.read_text(encoding="utf-8", errors="replace")
        if not txt.strip():
            raise ValueError(
                f"[Evolith-Drift-04] Compiled PTX file `{pf.name}` is empty "
                "| blank `.ptx` artifact fails closed | Fix: remove truncated `.ptx` files."
            )
        sig = inspect_ptx_module_signature(txt)
        if not sig.entry_params:
            raise ValueError(
                f"[Evolith-Drift-04] Compiled PTX file `{pf.name}` contains zero `.entry` kernels "
                "| header-only or comment-only `.ptx` files cannot satisfy PTX safety or write confinement (`PR #156` P0-3) "
                "| Fix: emit complete `.ptx` modules containing `.entry` kernel definitions."
            )
        entries = list(sig.entry_params)
        reserved_entries = [en for en in entries if "__autotune_spec_" in en]
        if reserved_entries:
            raise ValueError(
                f"[Evolith-Drift-04] Compiled PTX file `{pf.name}` contains reserved internal "
                f"disambiguation suffix `__autotune_spec_` in `.entry` {reserved_entries} "
                "| external `.ptx` artifacts cannot forge internal multi-specialization tags "
                "| Fix: emit unmodified compiler `.entry` identifiers without `__autotune_spec_`."
            )
        all_seen_entries.extend(entries)
        if kernel_name is None:
            matched_files.append(pf)
            matched_texts.append(txt)
        else:
            matching_entries = [en for en in entries if _entry_name_matches_kernel(en, kernel_name)]
            if matching_entries:
                unrelated = [
                    en for en in entries if not _entry_name_matches_kernel(en, kernel_name)
                ]
                if unrelated:
                    raise ValueError(
                        f"[Evolith-Drift-04] Compiled PTX file `{pf.name}` mixes target kernel `{kernel_name}` "
                        f"with unrelated `.entry` kernel(s) {unrelated} "
                        "| mixed `.entry` modules could smuggle unverified or name-colliding kernels into a single artifact "
                        "| Fix: emit dedicated `.ptx` modules containing only `.entry` specializations for `kernel_name`."
                    )
                matched_files.append(pf)
                matched_texts.append(txt)

    if not matched_files:
        raise ValueError(
            f"[Evolith-Drift-04] Zero `.ptx` files under `{artifact_path}` match `kernel_name={kernel_name!r}` "
            f"(discovered `.entry` kernels: {sorted(set(all_seen_entries))}) "
            "| decoy or unrelated `.ptx` artifacts cannot certify the candidate kernel "
            "| Fix: compile and supply the `.ptx` corresponding to `kernel_name`."
        )

    # Disambiguate duplicate `.entry <name>(` headers across multiple autotune specialization `.ptx` files
    # WITHOUT renaming `.param` identifiers (since `_extract_ptx_kernels` scopes `.param` names per `.entry`,
    # preserving exact compatibility with `XEngineRSITask.allowed_output_params`, `PR #158` Finding #8):
    disambiguated_chunks: list[str] = []
    seen_entry_counts: dict[str, int] = {}
    hasher = hashlib.sha256()
    for pf, txt in zip(matched_files, matched_texts, strict=True):
        raw_bytes = txt.encode("utf-8")
        hasher.update(pf.name.encode("utf-8") + b"\0" + raw_bytes + b"\0")
        sig_single = inspect_ptx_module_signature(txt)
        chunk = txt
        if len(matched_files) > 1:
            for en in sig_single.entry_params:
                idx = seen_entry_counts.get(en, 0)
                seen_entry_counts[en] = idx + 1
                if idx > 0:
                    suffixed = f"{en}__autotune_spec_{idx}"
                    chunk = re.sub(
                        rf"(\.entry\s+){re.escape(en)}(\s*\()",
                        rf"\g<1>{suffixed}\2",
                        chunk,
                    )
        disambiguated_chunks.append(chunk)

    combined_ptx = "\n\n".join(disambiguated_chunks)
    combined_sig = inspect_ptx_module_signature(combined_ptx)
    return CompiledPtxArtifact(
        ptx_files=tuple(p.name for p in matched_files),
        combined_ptx_source=combined_ptx,
        ptx_sha256=hasher.hexdigest(),
        signature=combined_sig,
    )


def _is_triton_trailing_scratch_param(param_name: str) -> bool:
    return param_name in {"global_scratch", "profile_scratch"} or param_name.endswith(
        ("_global_scratch", "_profile_scratch")
    )


def _strip_triton_trailing_scratch_params(params: tuple[str, ...]) -> tuple[str, ...]:
    end = len(params)
    while end > 0 and _is_triton_trailing_scratch_param(params[end - 1]):
        end -= 1
    return params[:end]


def _resolve_trusted_output_params_from_incumbent_abi(
    *,
    incumbent_spec: TritonKernelReductionSpec,
    candidate_spec: TritonKernelReductionSpec,
    ptx_sig: PtxModuleSignature | None,
    trusted_allowed_output_params: Sequence[str] | None,
    trusted_output_arg_names: Sequence[str] | None,
    violations: list[str],
    allow_internal_autotune_suffix: bool = False,
) -> tuple[str, ...] | None:
    """Resolve canonical writable PTX `.param` names strictly from trusted task config / frozen incumbent ABI."""
    resolved: set[str] = set()
    if trusted_allowed_output_params is not None:
        for p in trusted_allowed_output_params:
            if not isinstance(p, str) or not p.strip():
                violations.append(
                    "[Evolith-PTX-13] `trusted_allowed_output_params` contains an empty/non-string entry "
                    "| malformed trusted write-confinement whitelist "
                    "| Fix: pass non-empty PTX `.param` grants."
                )
            else:
                resolved.add(format_canonical_output_param_grant(p))

    if trusted_output_arg_names is not None:
        if not trusted_output_arg_names:
            violations.append(
                "[Evolith-PTX-13] `trusted_output_arg_names` is empty "
                "| empty output argument list authorizes zero global writes "
                "| Fix: specify the incumbent's writable pointer argument name(s) (e.g. `('out_ptr',)`)."
            )
        if incumbent_spec.has_varargs_or_kwargs or candidate_spec.has_varargs_or_kwargs:
            violations.append(
                "[Evolith-Drift-04] `@triton.jit` kernel uses `*args` or `**kwargs` under `trusted_output_arg_names` "
                "| variadic signatures make positional ABI `.param` mapping ambiguous "
                "| Fix: declare explicit positional parameters or pass `trusted_allowed_output_params`."
            )
            return tuple(sorted(resolved))
        if (
            incumbent_spec.unrecognized_param_annotations
            or candidate_spec.unrecognized_param_annotations
        ):
            bad_anns = sorted(
                set(incumbent_spec.unrecognized_param_annotations)
                | set(candidate_spec.unrecognized_param_annotations)
            )
            violations.append(
                f"[Evolith-Drift-04] Unrecognized parameter annotation(s) on {bad_anns} under `trusted_output_arg_names` "
                "| opaque annotations could alias `tl.constexpr` and shift compiled PTX `.param` indices "
                "| Fix: annotate compile-time constants explicitly with `tl.constexpr` and omit opaque runtime annotations."
            )
            return tuple(sorted(resolved))

        inc_rt = incumbent_spec.runtime_params
        cand_rt = candidate_spec.runtime_params
        if cand_rt != inc_rt:
            violations.append(
                f"[Evolith-Drift-04] Candidate `{candidate_spec.kernel_name}` mutated runtime ABI parameter list "
                f"(incumbent={list(inc_rt)}, candidate={list(cand_rt)}) "
                "| inserting, deleting, renaming, or reordering runtime parameters shifts positional PTX `.param` grants "
                "| Fix: preserve the exact frozen incumbent runtime parameter tuple in `@triton.jit`."
            )
            return tuple(sorted(resolved))

        inc_rt_set = set(inc_rt)
        abi_positions_to_bind: list[tuple[int, str]] = []
        abi_intact = True
        for arg_raw in trusted_output_arg_names:
            arg_name = str(arg_raw).strip()
            if arg_name not in inc_rt_set:
                violations.append(
                    f"[Evolith-Drift-04] Trusted output argument `{arg_name}` is not a runtime parameter "
                    f"of frozen incumbent `{incumbent_spec.kernel_name}` ({list(inc_rt)}) "
                    "| output write-set grants must bind to the frozen incumbent ABI signature "
                    "| Fix: pass exact runtime pointer parameter names from the incumbent kernel."
                )
                abi_intact = False
                continue
            abi_positions_to_bind.append((inc_rt.index(arg_name), arg_name))

        if abi_intact and abi_positions_to_bind and ptx_sig is not None and ptx_sig.entry_params:
            valid_out_positions = {pos for pos, _ in abi_positions_to_bind}
            entry_grants: set[str] = set()
            ptx_abi_valid = True

            for en, raw_e_params in ptx_sig.entry_params.items():
                en_base = _strip_internal_autotune_suffix(
                    en,
                    allow_internal_autotune_suffix=allow_internal_autotune_suffix,
                )
                if en_base is None or not _entry_name_matches_kernel(
                    en,
                    candidate_spec.kernel_name,
                    allow_internal_autotune_suffix=allow_internal_autotune_suffix,
                ):
                    violations.append(
                        f"[Evolith-Drift-04] Compiled PTX contains unrelated `.entry {en}` while binding "
                        f"ABI output parameters for `{candidate_spec.kernel_name}` "
                        "| unrelated `.entry` definitions cannot share module-wide output parameter grants "
                        "| Fix: supply compiled `.ptx` containing only `.entry` specializations of the candidate kernel."
                    )
                    ptx_abi_valid = False
                    continue
                if len(set(raw_e_params)) != len(raw_e_params):
                    violations.append(
                        f"[Evolith-Drift-04] Compiled PTX `.entry {en}` contains duplicate `.param` names `{list(raw_e_params)}` "
                        "| duplicate PTX parameter identifiers make write-confinement binding ambiguous "
                        "| Fix: emit unique `.param` identifiers per ABI slot."
                    )
                    ptx_abi_valid = False
                    continue

                agg_params = set(ptx_sig.entry_aggregate_params.get(en, ()))
                user_e_params = _strip_triton_trailing_scratch_params(raw_e_params)
                if len(user_e_params) != len(inc_rt):
                    violations.append(
                        f"[Evolith-Drift-04] Compiled PTX `.entry {en}` user `.param` count ({len(user_e_params)}: "
                        f"{list(user_e_params)}) != frozen incumbent runtime parameter count ({len(inc_rt)}: {list(inc_rt)}) "
                        "| elided `stride == 1` constants or packed struct `.param` layouts shift positional indices "
                        "| Fix: pass explicit `trusted_allowed_output_params` matching the compiled `.entry` `.param` names."
                    )
                    ptx_abi_valid = False
                    continue

                entry_prefixes = (f"{en}_", f"{en_base}_")
                all_source_aligned = all(
                    p_tok == inc_rt[j] or any(p_tok == f"{ep}{inc_rt[j]}" for ep in entry_prefixes)
                    for j, p_tok in enumerate(user_e_params)
                )
                for idx, p_name in enumerate(user_e_params):
                    if not all_source_aligned:
                        m_num = _NUMBERED_PARAM_SUFFIX_RE.search(p_name)
                        if m_num is not None and int(m_num.group(1)) != idx:
                            violations.append(
                                f"[Evolith-Drift-04] Compiled PTX `.entry {en}` places numbered `.param {p_name}` "
                                f"at index {idx} != expected ABI index {int(m_num.group(1))} "
                                "| reordered `_param_<N>` identifiers cannot redirect positional output grants "
                                "| Fix: keep PTX `.entry` parameter positions aligned 1-to-1 with the incumbent signature."
                            )
                            ptx_abi_valid = False

                    matched_src: str | None = None
                    if p_name in inc_rt_set:
                        matched_src = p_name
                    else:
                        for ep in entry_prefixes:
                            if p_name.startswith(ep) and p_name[len(ep) :] in inc_rt_set:
                                matched_src = p_name[len(ep) :]
                                break
                    if matched_src is not None and inc_rt[idx] != matched_src:
                        exp_idx = inc_rt.index(matched_src)
                        violations.append(
                            f"[Evolith-Drift-04] Compiled PTX `.entry {en}` places `.param {p_name}` at index "
                            f"{idx} != incumbent ABI index {exp_idx} "
                            "| PTX `.param` name spoofing at a mismatched positional slot would authorize writes to a caller input argument "
                            "| Fix: keep PTX `.entry` parameter positions aligned 1-to-1 with the incumbent signature."
                        )
                        ptx_abi_valid = False

                for pos_idx, _arg_name in abi_positions_to_bind:
                    target_param = user_e_params[pos_idx]
                    if target_param in agg_params:
                        violations.append(
                            f"[Evolith-Drift-04] Compiled PTX `.entry {en}` `.param {target_param}` is an aggregate byte-array struct "
                            "| mapping a scalar pointer grant onto an aggregate struct could over-authorize sibling input fields "
                            "| Fix: pass explicit struct-field `trusted_allowed_output_params` (e.g. `('params+8',)`)."
                        )
                        ptx_abi_valid = False
                        continue
                    entry_grants.add(format_canonical_output_param_grant(target_param))

            if ptx_abi_valid and entry_grants:
                for en, raw_e_params in ptx_sig.entry_params.items():
                    for idx, p_name in enumerate(raw_e_params):
                        canon_p = format_canonical_output_param_grant(p_name)
                        if idx not in valid_out_positions and canon_p in entry_grants:
                            violations.append(
                                f"[Evolith-Drift-04] Compiled PTX `.entry {en}` non-output ABI slot {idx} "
                                f"(`{p_name}`) collides with resolved output parameter grant `{canon_p}` "
                                "| cross-entry parameter-name collision could authorize writes to a read-only input slot "
                                "| Fix: use distinct parameter names per `.entry` ABI slot."
                            )
                            ptx_abi_valid = False

            if ptx_abi_valid:
                resolved.update(entry_grants)
            else:
                resolved.clear()
        elif not abi_intact:
            resolved.clear()

    if trusted_allowed_output_params is None and trusted_output_arg_names is None:
        return None
    return tuple(sorted(resolved))
