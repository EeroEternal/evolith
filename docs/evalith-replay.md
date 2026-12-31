# Comparing archived Evalith and Evolith judgments

Run the read-only comparison in an Evolith development environment with a
trusted Evalith checkout. The tested Evalith revision was `b449f65`.

```sh
PYTHONPATH=../evalith/src .venv/bin/python scripts/replay_evalith_parity.py knowledge_packs
```

The script reads Receipt v1 files in `receipts/` directories. It compares
chronologically adjacent runs within each suite, engine, hardware, model and
TP group using both projects' default policies. It exits nonzero on a status
difference, an invalid receipt or an empty comparison. The report lists
disagreements by run ID. Review the policy and evidence behind each difference
before changing a gate.

These pairs are diagnostic. Historical order does not establish the approved
incumbent. This check compares raw judgments only. It cannot certify promotion,
reconstruct missing evidence or modify the ledger. The production ingestion
path does not import Evalith. It separately checks XEngine eligibility and
requires a comparison baseline before admitting a candidate. Genesis validation
remains available for trusted historical ledger replay.

If either receipt includes a suite digest or protocol version, both sides
must carry the same nonempty value. Receipts without either field retain their
legacy contract hash. Gate case IDs and kinds must cover the incumbent's cases.
