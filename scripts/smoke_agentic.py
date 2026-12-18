"""Exercise the real Nebula image against a CPU-only XEngine protocol fixture."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class Fixture(BaseHTTPRequestHandler):
    def reply(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        if self.path == "/ready":
            self.reply({}, 503 if Path("/weights/draining").exists() else 200)
        elif self.path == "/v1/models":
            self.reply({"data": [{"id": "test-model", "owned_by": "xengine"}]})
        elif self.path == "/metrics":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"xengine:num_requests_waiting 2\n")
        else:
            self.reply({}, 404)

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if any(k in self.headers for k in ("Authorization", "Cookie", "X-Api-Key")):
            self.reply({}, 400)
        elif (
            self.path != "/v1/chat/completions"
            or data.get("model") != "test-model"
            or not data.get("tools")
        ):
            self.reply({}, 422)
        elif data["messages"][-1]["role"] == "user":
            call = {
                "id": "call-1",
                "type": "function",
                "function": {"name": "probe", "arguments": "{}"},
            }
            self.reply(
                {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {"role": "assistant", "tool_calls": [call]},
                        }
                    ]
                }
            )
        elif data["messages"][-1].get("tool_call_id") != "call-1":
            self.reply({}, 422)
        else:
            self.reply({"choices": [{"message": {"role": "assistant", "content": "fixture-ok"}}]})


def smoke(directory: Path):
    root = Path(__file__).resolve().parents[1]
    shutil.copyfile(__file__, directory / "fixture.py")
    override = directory / "fixture.yaml"
    override.write_text("""services:
  xengine:
    deploy: !reset null
    stop_grace_period: 2s
    command: ["python3", "/weights/fixture.py", "serve"]
    healthcheck:
      interval: 1s
      start_period: 5s
""")
    token = secrets.token_hex(32)
    env = dict(
        os.environ,
        NEBULA_TOKEN=token,
        NEBULA_IMAGE=os.environ["NEBULA_IMAGE"],
        XENGINE_IMAGE="rust:1.93.1-bookworm",
        MODEL_DIR=str(directory),
        MODEL_UID="test-model",
        WORLD_SIZE="1",
        GATEWAY_PORT="0",
        SHM_SIZE="64mb",
    )

    def compose(*args):
        cmd = [
            "docker",
            "compose",
            "-p",
            f"xe-smoke-{token[:10]}",
            "-f",
            str(root / "deploy/agentic/compose.yaml"),
            "-f",
            str(override),
            *args,
        ]
        return subprocess.check_output(cmd, env=env, text=True).strip()

    try:
        compose("up", "--pull", "never", "--wait", "--wait-timeout", "65")
        base = "http://" + compose("port", "nebula", "8081")

        def query(path, body=None, authenticated=True, branch="main", finish=False):
            req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
            if authenticated:
                req.add_header("Authorization", "Bearer " + token)
                req.add_header("X-Agent-Session-Id", "smoke")
                req.add_header("X-Agent-Branch-Id", branch)
                if finish:
                    req.add_header("X-Agent-Branch-Finish", "true")
                req.add_header("Cookie", "private=fixture")
            try:
                with urlopen(req, timeout=4) as response:
                    return response.status, response.read()
            except HTTPError as error:
                return error.code, error.read()

        def wait_for_model(expected):
            for _ in range(30):
                status, body = query("/v1/models")
                if status == 200 and (b"test-model" in body) == expected:
                    return
                time.sleep(0.5)
            raise RuntimeError(f"expected model presence={expected}")

        wait_for_model(True)
        payload = json.dumps(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "test"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "probe",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
            }
        ).encode()
        if query("/v1/chat/completions", payload, False)[0] != 401:
            raise RuntimeError("gateway accepted unauthenticated request")

        def hits():
            status, raw = query("/metrics")
            if status != 200:
                raise RuntimeError(f"metrics unavailable: {status}")
            return next(
                int(line.split()[1])
                for line in raw.splitlines()
                if line.startswith(b"nebula_router_tool_continuation_hit_total ")
            )

        path = "/v1/chat/completions"
        for finish in (False, True):
            status, body = query(path, payload)
            if status != 200:
                raise RuntimeError(f"tool request failed: {status}, {body!r}")
            turn = json.loads(payload)
            turn["messages"].extend(
                [
                    json.loads(body)["choices"][0]["message"],
                    {"role": "tool", "tool_call_id": "call-1", "content": "done"},
                ]
            )
            resume = json.dumps(turn).encode()
            start = hits()
            for branch, close, expected in [
                ("other", False, 0),
                ("main", finish, int(not finish)),
                ("main", False, int(not finish)),
            ]:
                status, body = query(path, resume, branch=branch, finish=close)
                if status != 200 or b"fixture-ok" not in body or hits() != start + expected:
                    raise RuntimeError(f"lease mismatch for {branch}, finish={close}: {status}")
        marker = directory / "draining"
        marker.touch()
        wait_for_model(False)
        if query("/v1/chat/completions", payload)[0] == 200:
            raise RuntimeError("request reached a draining replica")
        marker.unlink()
        wait_for_model(True)
        print(
            "PASS: auth, catalog, branch isolation, one-shot resume, branch finish, credential isolation, drain, recovery"
        )
    finally:
        compose("down", "--volumes")


if __name__ == "__main__":
    if sys.argv[1:] == ["serve"]:
        ThreadingHTTPServer(("0.0.0.0", 8000), Fixture).serve_forever()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            smoke(Path(tmp))
