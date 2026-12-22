"""Offline search and revision tracking. Only reviewed cards reach the proposer."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

UPSTREAM = "lxe/inference-optimization"
TREE_URL = f"https://api.github.com/repos/{UPSTREAM}/git/trees/main?recursive=1"
REVISION = "e6a8d73bf162e5d5bbd0a74477cf19b8baef6278"


@dataclass(frozen=True)
class Card:
    path: str
    phases: tuple[str, ...]
    probe: str
    stop: str
    cuda_only: bool = False

    @property
    def key(self) -> str:
        return Path(self.path).stem

    def describe(self) -> dict:
        return dict(
            **asdict(self), source=f"https://github.com/{UPSTREAM}/blob/{REVISION}/{self.path}"
        )


CARDS = (
    Card(
        "techniques/methodology/predict-confirm-kill-lever-budget.md",
        (),
        "Bound removable time on the measured critical path before building.",
        "Revise a claim above measured duration minus the physical floor.",
    ),
    Card(
        "techniques/methodology/retro-prediction-ledger-assumption-citations.md",
        (),
        "Compare previous public screen forecasts to paired output throughput.",
        "Do not extrapolate across baselines or workloads.",
    ),
    Card(
        "techniques/methodology/dead-end-map-of-killed-levers.md",
        (),
        "Check the rejected mechanism and specify which assumption changed.",
        "Defer unchanged proposals and respect existing strike limits.",
    ),
    Card(
        "techniques/methodology/aa-calibrated-keep-rule.md",
        (),
        "Replay matched incumbent pairs before interpreting a small gain.",
        "Treat gains inside observed A/A variation as unresolved.",
    ),
    Card(
        "techniques/methodology/ep-straggler-wait-disguised-as-nccl-allreduce.md",
        ("collectives", "moe_gemm"),
        "Compare aligned rank arrival spread and post-arrival time to a matched collective.",
        "Defer attribution without every rank, clock bounds and a matched reference.",
    ),
    Card(
        "techniques/methodology/speculation-upside-oracle.md",
        ("mla_swa_attn", "speculative"),
        "Price the ideal all-accepted draft using measured draft and verification costs.",
        "Defer if even that optimistic bound cannot beat ordinary decode.",
    ),
    Card(
        "techniques/launch-fusion/side-stream-graph-branches.md",
        ("launch_gap", "moe_gemm"),
        "Check branch independence, then compare serial and parallel traces by phase.",
        "Reject unsafe lifetimes or overlaps whose joins consume the saved time.",
        True,
    ),
    Card(
        "techniques/launch-fusion/cuda-graph-lifetime-safety-rules.md",
        ("launch_gap", "epilogue_norm"),
        "Compare eager and captured outputs after changing inputs and rolling back.",
        "Stop at the first stale buffer or mismatched output.",
        True,
    ),
)


def recommend(phases: dict[str, float], cuda: bool) -> list[Card]:
    def weight(card: Card) -> float:
        return max((phases.get(p, 0) for p in card.phases), default=0)

    eligible = [c for c in CARDS if weight(c) > 0 and (cuda or not c.cuda_only)]
    return sorted(eligible, key=weight, reverse=True)[:2]


def read_tree(path: Path | None) -> dict:
    with path.open("rb") if path is not None else urlopen(TREE_URL, timeout=20) as stream:
        body = stream.read(8_000_001)
    if len(body) > 8_000_000:
        raise ValueError("Upstream tree exceeds 8 MB")
    return json.loads(body)


def _sha(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{40}", value):
        raise ValueError("Expected a Git object id")
    return value


def latest(db: sqlite3.Connection) -> tuple[str, dict[str, str]]:
    row = db.execute(
        "SELECT revision,entries FROM snapshots ORDER BY rowid DESC LIMIT 1"
    ).fetchone()
    return (row[0], json.loads(row[1])) if row else ("", {})


def read_documents(revision: str, entries: dict[str, str], bundle: Path | None) -> dict[str, str]:
    url = f"https://codeload.github.com/{UPSTREAM}/zip/{revision}"
    with bundle.open("rb") if bundle else urlopen(url, timeout=60) as stream:
        raw = stream.read(16_000_001)
    if len(raw) > 16_000_000:
        raise ValueError("Upstream archive exceeds 16 MB")
    docs = {}
    remaining = 32_000_000
    with ZipFile(BytesIO(raw)) as archive:
        for path, blob in entries.items():
            member = archive.getinfo(f"inference-optimization-{revision}/{path}")
            if member.file_size > min(512_000, remaining):
                raise ValueError("Oversized technique document")
            data = archive.read(member)
            remaining -= len(data)
            # Git blob identity includes the object type and byte count.
            if (
                hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()
                != blob
            ):
                raise ValueError(f"Document differs from tree: {path}")
            docs[blob] = data.decode("utf-8")
    return docs


def sync(index: Path, tree: dict, *, bundle: Path | None = None, fetch: bool = False) -> dict:
    if (
        not isinstance(tree, dict)
        or tree.get("truncated") is not False
        or not isinstance(tree.get("tree"), list)
    ):
        raise ValueError("Incomplete upstream tree")
    revision = _sha(tree.get("sha"))
    entries = {}
    for obj in tree["tree"]:
        if not isinstance(obj, dict) or not isinstance(obj.get("path"), str):
            raise ValueError("Malformed upstream tree entry")
        path = obj["path"]
        if (
            not path.startswith("techniques/")
            or not path.endswith(".md")
            or path == "techniques/README.md"
        ):
            continue
        if (
            obj.get("type") != "blob"
            or not re.fullmatch(r"techniques/[a-z0-9-]{1,64}/[a-z0-9-]{1,160}\.md", path)
            or path in entries
        ):
            raise ValueError("Invalid or duplicate technique path")
        entries[path] = _sha(obj["sha"])
    if not entries:
        raise ValueError("Empty upstream index")
    index.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(index)
    try:
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS snapshots (revision TEXT NOT NULL, entries TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS documents (blob TEXT PRIMARY KEY, body TEXT NOT NULL)"
            )
            cached = {r[0] for r in db.execute("SELECT blob FROM documents")}
            missing = {p: b for p, b in entries.items() if b not in cached}
            docs = (
                read_documents(revision, missing, bundle) if missing and (bundle or fetch) else {}
            )
            db.execute("BEGIN IMMEDIATE")
            db.executemany("INSERT OR IGNORE INTO documents(blob,body) VALUES(?,?)", docs.items())
            previous, old = latest(db)
            encoded = json.dumps(entries, sort_keys=True)
            if db.execute(
                "SELECT 1 FROM snapshots WHERE revision=? AND entries<>?", (revision, encoded)
            ).fetchone():
                raise ValueError("Conflicting contents for existing revision")
            if previous != revision:
                db.execute(
                    "INSERT INTO snapshots(revision,entries) VALUES (?,?)", (revision, encoded)
                )
            return dict(
                revision=revision,
                previous=previous,
                total=len(entries),
                indexed=len(entries) - sum(b not in docs for b in missing.values()),
                added=sorted(entries.keys() - old.keys()),
                removed=sorted(old.keys() - entries.keys()),
                changed=sorted(p for p in entries.keys() & old.keys() if entries[p] != old[p]),
            )
    finally:
        db.close()


def search(index: Path, query: str, limit: int) -> list[dict]:
    records = {c.path: dict(**c.describe(), reviewed=True) for c in CARDS}
    bodies = {}
    if index.is_file():
        db = sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            revision, entries = latest(db)
            for path, blob in entries.items():
                key = path if revision == REVISION else f"{revision}/{path}"
                if key not in records:
                    records[key] = dict(
                        path=path,
                        blob=blob,
                        reviewed=False,
                        source=f"https://github.com/{UPSTREAM}/blob/{revision}/{path}",
                    )
                row = db.execute("SELECT body FROM documents WHERE blob=?", (blob,)).fetchone()
                if row:
                    bodies[key] = row[0].lower()
        finally:
            db.close()
    terms = set(re.findall("[a-z0-9]+", query.lower()))
    matches = []
    for key, record in records.items():
        title = " ".join(
            str(record.get(k, "")) for k in ("path", "probe", "stop", "phases")
        ).lower()
        body = bodies.get(key, "")
        if all(t in title or t in body for t in terms):
            score = sum(3 if t in title else 1 if t in body[:1200] else 0 for t in terms)
            matches.append((score, record))
    matches.sort(key=lambda pair: (-pair[0], not pair[1]["reviewed"], pair[1]["path"]))
    return [record for _, record in matches[:limit]]
