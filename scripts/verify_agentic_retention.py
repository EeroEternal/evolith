"""Check XEngine branch references inside an isolated DeepSeek-V4.1 test container."""

import argparse
import hashlib
import json
import secrets
import time
from urllib.request import Request, urlopen

import cbor2
from tokenizers import Tokenizer


def post(path, **body):
    request = Request(
        "http://127.0.0.1:8000" + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    branch = secrets.token_hex(12)
    text = branch + " cedar" * 1024
    tokenizer = Tokenizer.from_file("/weights/tokenizer.json")
    prompt = f"<｜begin▁of▁sentence｜><｜User｜>{text}<｜Assistant｜></think>"
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    usage = post(
        "/v1/chat/completions",
        model=args.model,
        messages=[dict(role="user", content=text)],
        enable_thinking=False,
        max_tokens=1,
        temperature=0,
    )["usage"]
    if usage["prompt_tokens"] != len(ids):
        raise RuntimeError(f"unexpected template length {usage}, expected {len(ids)}")
    parent = hashlib.sha256(cbor2.dumps("42", canonical=True)).digest()
    hashes = []
    for start in range(0, len(ids) - 127, 128):
        parent = hashlib.sha256(
            cbor2.dumps([parent, ids[start : start + 128], None], canonical=True)
        ).digest()
        hashes.append(parent[-8:].hex())
    if len(hashes) != 8:
        raise RuntimeError("expected eight complete APC blocks")

    def check(stage, suffix, blocks, expected, ttl=60000):
        summary = post(
            "/admin/kv/retention",
            op="branch_acquire" if blocks else "branch_release",
            branch_id=branch + suffix,
            block_hashes=blocks,
            ttl_ms=ttl,
        )
        print(json.dumps(dict(stage=stage, **summary)), flush=True)
        if (summary["active_branches"], summary["tracked_hashes"]) != expected:
            raise RuntimeError(f"expected {expected}")

    check("acquire", "a", hashes, (1, 8))
    check("fork", "b", hashes[:4], (2, 8))
    check("compact", "a", hashes[:2], (2, 4))
    check("release_sibling", "b", [], (1, 2))
    check("finish", "a", [], (0, 0))
    check("short_lease", "a", hashes, (1, 8), ttl=1000)
    time.sleep(1.5)
    check("expire_on_next_operation", "b", hashes[:1], (1, 1))
    check("cleanup", "b", [], (0, 0))


if __name__ == "__main__":
    main()
