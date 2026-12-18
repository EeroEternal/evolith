"""Controller-owned, one-shot FA4 execution checks for frozen XEngine candidates."""

from collections.abc import Callable
import hashlib
import json
import math
from pathlib import Path
import re
import secrets
import struct

from evolith.formal.fa4 import verify_fa4_row_checks
from evolith.xengine.evokernels import PIN, WHEEL
from evolith.xengine.fa4_probe import challenge_inputs
from evolith.xengine.task import XEngineRSITask

Probe = Callable[[dict[str, object]], dict[str, object]]


def check_fa4_execution(
    task: XEngineRSITask, source_hash: str, probe: Probe | None, evidence: Path
) -> list[str]:
    spec = task.fa4_execution
    if spec is None:
        return []
    if probe is None or not re.fullmatch("[0-9a-f]{64}", source_hash):
        return [
            "[Evolith-TL-08] Missing live FA4 probe or source hash | no fresh evidence "
            "| Fix: verify the frozen archive through XEngineRemoteRunner."
        ]
    seed = secrets.token_hex(32)
    request = dict(
        seed=seed,
        source_hash=source_hash,
        image=task.image,
        wheel=WHEEL,
        pin=PIN,
        **spec.model_dump(),
    )
    receipt = dict(
        request=request,
        image=task.image,
        driver_sha256=hashlib.sha256(
            Path(__file__).with_name("fa4_probe.py").read_bytes()
        ).hexdigest(),
    )
    errors = []
    try:
        response = probe(request.copy())
        if (
            not isinstance(response, dict)
            or response.get("seed") != seed
            or response.get("source_hash") != source_hash
        ):
            raise ValueError("stale response or wrong archive")
        outputs = response.get("outputs")
        q, k, v = challenge_inputs(seed, spec.keys)
        if (
            not isinstance(outputs, list)
            or len(outputs) != len(q)
            or any(not isinstance(pair, list) or len(pair) != 2 for pair in outputs)
        ):
            raise ValueError("incomplete FA4 GPU output")
        scale_log2 = struct.unpack("f", struct.pack("f", 0.125 * math.log2(math.e)))[0]
        rows = [
            dict(
                query=query,
                keys=k,
                values=v,
                scale_log2=scale_log2,
                candidate_output=pair[0],
                candidate_lse=pair[1],
            )
            for query, pair in zip(q, outputs, strict=True)
        ]
        result = verify_fa4_row_checks(
            rows, output_dtype="fp16", max_reduction_depth=task.max_reduction_depth
        )
        errors.extend(result.violations)
        receipt.update(inputs_sha256=result.inputs_sha256, peak=result.max_bound_utilization)
        if result.passed:
            receipt["response"] = response
    except ValueError as exc:
        errors.append(
            f"[Evolith-TL-08] {exc} | FA4 execution unverified | Fix: rerun the frozen candidate."
        )
    receipt.update(passed=not errors, violations=errors)
    with (evidence / f"fa4-execution-{seed}.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, allow_nan=False, sort_keys=True)
    return errors
