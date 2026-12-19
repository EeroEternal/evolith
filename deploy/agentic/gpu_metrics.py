"""On-demand nvidia-smi GPU metrics exporter for the agentic Compose stack.

Reads GPU state per scrape; it does not keep a time-series store.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import re
import subprocess

MODEL_UID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
QUERY = "index,utilization.gpu,memory.used,memory.total,temperature.gpu"


def render_metrics(csv_text: str, model_uid: str, replica_id: int = 0) -> str:
    if not MODEL_UID_RE.fullmatch(model_uid):
        raise ValueError("MODEL_UID must be 1-63 lowercase letters, digits or hyphens")
    lines = [
        "# HELP nebula_node_gpu_engine_info GPU-to-engine assignment (1=assigned).",
        "# TYPE nebula_node_gpu_engine_info gauge",
        "# HELP nebula_node_gpu_utilization GPU compute utilization percentage.",
        "# TYPE nebula_node_gpu_utilization gauge",
        "# HELP nebula_node_gpu_memory_used_mb GPU memory used in MiB.",
        "# TYPE nebula_node_gpu_memory_used_mb gauge",
        "# HELP nebula_node_gpu_memory_total_mb GPU total memory in MiB.",
        "# TYPE nebula_node_gpu_memory_total_mb gauge",
        "# HELP nebula_node_gpu_temperature GPU temperature in Celsius.",
        "# TYPE nebula_node_gpu_temperature gauge",
    ]
    for row in csv_text.splitlines():
        parts = [part.strip() for part in row.split(",")]
        if len(parts) != 5:
            continue
        try:
            index = int(parts[0])
            util = float(parts[1])
            used_mb = float(parts[2])
            total_mb = float(parts[3])
            temp_c = float(parts[4])
        except ValueError:
            continue
        lines.extend(
            [
                f'nebula_node_gpu_engine_info{{gpu_index="{index}",'
                f'model_uid="{model_uid}",replica_id="{replica_id}"}} 1',
                f'nebula_node_gpu_utilization{{gpu_index="{index}"}} {util:g}',
                f'nebula_node_gpu_memory_used_mb{{gpu_index="{index}"}} {used_mb:g}',
                f'nebula_node_gpu_memory_total_mb{{gpu_index="{index}"}} {total_mb:g}',
                f'nebula_node_gpu_temperature{{gpu_index="{index}"}} {temp_c:g}',
            ]
        )
    return "\n".join(lines) + "\n"


def scrape_nvidia_smi() -> str:
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
        capture_output=True,
        check=True,
        text=True,
        timeout=5,
    )
    return result.stdout


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: str, content_type: str) -> None:
        encoded = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path == "/healthz":
            self._send(200, "ok\n", "text/plain; charset=utf-8")
            return
        if self.path != "/metrics":
            self._send(404, "not found\n", "text/plain; charset=utf-8")
            return
        model_uid = os.environ.get("MODEL_UID", "")
        try:
            body = render_metrics(scrape_nvidia_smi(), model_uid)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self._send(503, f"gpu metrics unavailable: {error}\n", "text/plain; charset=utf-8")
            return
        self._send(200, body, "text/plain; version=0.0.4; charset=utf-8")

    def log_message(self, format, *args):
        return


def main() -> None:
    port = int(os.environ.get("GPU_METRICS_PORT", "9101"))
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
