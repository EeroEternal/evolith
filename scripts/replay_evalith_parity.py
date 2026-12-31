"""Offline differential check of Evalith and Evolith on archived Receipt v1 files."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path

from evalith.compare import evaluate_verdict
from evalith.schema import ReceiptV1

from evolith.core.evalith_receipt import (
    EvalithReceiptV1,
    adjudicate_evalith_receipt,
    load_evalith_receipt,
)


def replay(root: Path) -> dict[str, object]:
    groups: dict[tuple[str, ...], list[tuple[ReceiptV1, EvalithReceiptV1]]] = defaultdict(list)
    for path in sorted(root.glob("**/receipts/*.json")):
        raw = path.read_bytes()
        if json.loads(raw).get("schema_version") != "evalith.receipt.v1":
            continue
        local = load_evalith_receipt(path)
        external = ReceiptV1.model_validate_json(raw)
        fp = local.fingerprint
        key = (local.suite_id, fp.engine, fp.hardware, fp.model, str(fp.tp_size))
        groups[key].append((external, local))

    counts: Counter[str] = Counter()
    disagreements = []
    for runs in groups.values():
        runs.sort(key=lambda pair: (datetime.fromisoformat(pair[1].created_at_utc), pair[1].run_id))
        for (old, baseline), (new, candidate) in zip(runs, runs[1:]):
            independent = evaluate_verdict(new, incumbent=old).status.value
            admission = adjudicate_evalith_receipt(candidate, incumbent=baseline).status.value
            counts[f"{independent}/{admission}"] += 1
            if independent != admission:
                disagreements.append({
                    "incumbent": baseline.run_id,
                    "candidate": candidate.run_id,
                    "evalith": independent,
                    "evolith": admission,
                })
    if not counts:
        raise ValueError("No comparable Evalith Receipt v1 pairs")
    return {
        "receipts": sum(map(len, groups.values())),
        "pairs": sum(counts.values()),
        "evalith/evolith": dict(counts),
        "disagreements": disagreements,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("knowledge_packs"))
    result = replay(parser.parse_args().root)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(int(bool(result["disagreements"])))
