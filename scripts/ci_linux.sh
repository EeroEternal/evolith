#!/usr/bin/env bash
set -euo pipefail

# Run full evolith ruff + knowledge-pack + pytest CI gates on Linux ONLY (never on GitHub Actions or macOS).
#
# Execution modes:
#   - Direct on-Linux mode: When invoked directly on a Linux machine with `--local` (or with no
#     remote host configured), runs CI in-place inside the local checkout.
#   - Remote dispatch mode: When `--host` / `EVOLITH_CI_HOST` is configured (e.g. from macOS to an
#     intranet Linux machine), exports `.evolith_trusted_baseline.json` from local Git, syncs via
#     rsync+ssh (excluding `.git`), and runs CI on the target Linux host.
#
# Configuration precedence (highest to lowest):
#   1. CLI flags: --local | --host <user@host> --port <port> --dir <remote_dir> --ssh-opts <opts>
#   2. Environment variables: EVOLITH_CI_HOST, EVOLITH_CI_PORT, EVOLITH_CI_DIR, EVOLITH_CI_SSH_OPTS
#   3. Repo-local config: <repo>/.ci_linux.env (gitignored)
#   4. User config: ~/.config/evolith/ci_linux.env

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ENV_HOST="${EVOLITH_CI_HOST-}"
ENV_PORT="${EVOLITH_CI_PORT-}"
ENV_DIR="${EVOLITH_CI_DIR-}"
ENV_SSH_OPTS="${EVOLITH_CI_SSH_OPTS-}"

for cfg in "$HOME/.config/evolith/ci_linux.env" "$ROOT_DIR/.ci_linux.env"; do
  if [ -f "$cfg" ]; then
    # shellcheck disable=SC1090
    source "$cfg"
  fi
done

REMOTE_HOST="${ENV_HOST:-${EVOLITH_CI_HOST-}}"
REMOTE_PORT="${ENV_PORT:-${EVOLITH_CI_PORT:-22}}"
REMOTE_DIR="${ENV_DIR:-${EVOLITH_CI_DIR:-evolith-ci}}"
SSH_OPTS="${ENV_SSH_OPTS:-${EVOLITH_CI_SSH_OPTS:--o BatchMode=yes}}"
FORCE_LOCAL=0
QUIET_MODE=0
FORCE_SYNC=0
BASELINE_REF="origin/main"
REQUIRE_TRUSTED_BASELINE=0
VERIFY_RECEIPTS=1
VERIFY_PROMOTION_LEDGER=1
BASELINE_BUNDLE_FILE=""

usage() {
  cat <<'EOF'
Usage: ./scripts/ci_linux.sh [options]

Options:
  --local                     Run CI directly on the current machine (requires Linux; refused on macOS)
  --host <user@host>          Intranet Linux SSH target (or set EVOLITH_CI_HOST)
  --port <port>               SSH port (default: 22, or EVOLITH_CI_PORT)
  --dir <remote_dir>          Remote workspace directory (default: evolith-ci, or EVOLITH_CI_DIR)
  --ssh-opts <opts>           Extra ssh options (default: "-o BatchMode=yes", or EVOLITH_CI_SSH_OPTS)
  --baseline-ref <ref>        Git ref for trusted baseline bundle (default: origin/main; no HEAD fallback)
  --require-trusted-baseline  Fail CI if trusted baseline verification cannot load a valid baseline
  --verify-receipts           Verify SHA-256 and raw receipt parity for all archived runs (default: on)
  --verify-promotion-ledger   Verify promotion ledger & read-only benchmark_priors rebuild (default: on)
  --quiet                     Low-token agent mode: hide passing logs, expand full output only on failure
  --force-sync                Force re-running `uv pip install -e .[dev]` even if lockfile hash matches
  -h, --help                  Show this help message

Config files (optional, lowest precedence):
  ~/.config/evolith/ci_linux.env
  <repo>/.ci_linux.env
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --local)
      FORCE_LOCAL=1
      shift
      ;;
    --host)
      REMOTE_HOST="${2:?--host requires a value}"
      shift 2
      ;;
    --port)
      REMOTE_PORT="${2:?--port requires a value}"
      shift 2
      ;;
    --dir)
      REMOTE_DIR="${2:?--dir requires a value}"
      shift 2
      ;;
    --ssh-opts)
      SSH_OPTS="${2:?--ssh-opts requires a value}"
      shift 2
      ;;
    --baseline-ref)
      BASELINE_REF="${2:?--baseline-ref requires a value}"
      shift 2
      ;;
    --require-trusted-baseline)
      REQUIRE_TRUSTED_BASELINE=1
      shift
      ;;
    --verify-receipts)
      VERIFY_RECEIPTS=1
      shift
      ;;
    --verify-promotion-ledger)
      VERIFY_PROMOTION_LEDGER=1
      shift
      ;;
    --quiet)
      QUIET_MODE=1
      shift
      ;;
    --force-sync)
      FORCE_SYNC=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

cleanup_baseline_bundle() {
  if [ -n "$BASELINE_BUNDLE_FILE" ] && [ -f "$BASELINE_BUNDLE_FILE" ]; then
    rm -f "$BASELINE_BUNDLE_FILE"
  fi
}
trap cleanup_baseline_bundle EXIT

export_local_trusted_baseline() {
  local ref="$1"
  local out_file="$2"
  local py_bin="python3"
  if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    py_bin="$ROOT_DIR/.venv/bin/python"
  fi
  "$py_bin" - "$ROOT_DIR" "$ref" "$out_file" "$REQUIRE_TRUSTED_BASELINE" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path

repo = Path(sys.argv[1]).resolve()
req_ref = sys.argv[2]
out_path = Path(sys.argv[3])
require_trusted = sys.argv[4] == "1"

if require_trusted and req_ref.strip() in {"HEAD", "@"}:
    raise SystemExit(
        f"[Evolith-KDG-12-BASELINE] Refusing `{req_ref}` self-comparison under --require-trusted-baseline"
    )

def canon_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

def git_show(sha: str, rel: str):
    p = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:{rel}"], capture_output=True, check=False)
    return p.stdout if p.returncode == 0 else None

def git_ls_tree(sha: str, rel_dir: str):
    p = subprocess.run(["git", "-C", str(repo), "ls-tree", "--name-only", sha, f"{rel_dir}/"], capture_output=True, text=True, check=False)
    return sorted(ln.strip() for ln in p.stdout.splitlines() if ln.strip()) if p.returncode == 0 else []

rev = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", f"{req_ref}^{{commit}}"], capture_output=True, text=True, check=False)
if rev.returncode != 0:
    raise SystemExit(
        f"[Evolith-KDG-12-BASELINE] Refusing to fall back to HEAD self-comparison when trusted baseline ref `{req_ref}` is unavailable"
    )
commit_sha = rev.stdout.strip()

pack_names = {"ascend_950pr"}
kp = repo / "knowledge_packs"
if kp.is_dir():
    for d in kp.iterdir():
        if d.is_dir() and not d.name.startswith("."):
            pack_names.add(d.name)

packs = {}
for pname in sorted(pack_names):
    base = f"knowledge_packs/{pname}"
    p_bytes = git_show(commit_sha, f"{base}/benchmark_priors.json")
    r_bytes = git_show(commit_sha, f"{base}/experiments/runs_registry.json")
    l_bytes = git_show(commit_sha, f"{base}/ledger/promotions.jsonl")
    abba_raw = {}
    for rel_path in git_ls_tree(commit_sha, f"{base}/experiments"):
        fname = Path(rel_path).name
        if fname.endswith("_abba.json"):
            mb = git_show(commit_sha, rel_path)
            if mb is not None:
                abba_raw[fname] = mb.decode("utf-8")
    if p_bytes is None and r_bytes is None and l_bytes is None and not abba_raw:
        continue
    snap = {
        "pack_name": pname,
        "benchmark_priors_raw": json.loads(p_bytes.decode("utf-8")) if p_bytes is not None else None,
        "benchmark_priors_sha256": hashlib.sha256(p_bytes).hexdigest() if p_bytes is not None else None,
        "runs_registry_raw": json.loads(r_bytes.decode("utf-8")) if r_bytes is not None else None,
        "runs_registry_sha256": hashlib.sha256(r_bytes).hexdigest() if r_bytes is not None else None,
        "abba_manifests_raw": abba_raw,
        "ledger_lines": [ln.strip() for ln in l_bytes.decode("utf-8").splitlines() if ln.strip()] if l_bytes is not None else [],
        "ledger_sha256": hashlib.sha256(l_bytes).hexdigest() if l_bytes is not None else None,
    }
    snap["manifest_sha256"] = canon_sha(snap)
    packs[pname] = snap

bundle = {
    "schema_version": "evolith.trusted_baseline.v1",
    "baseline_ref": req_ref,
    "commit_sha": commit_sha,
    "packs": packs,
}
bundle["bundle_sha256"] = canon_sha(bundle)
out_path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY
}

run_step() {
  local label="$1"
  shift
  local t0 t1 dt
  t0="$(date +%s)"
  if [ "$QUIET_MODE" -eq 1 ]; then
    local log_file
    log_file="$(mktemp)"
    if "$@" >"$log_file" 2>&1; then
      t1="$(date +%s)"
      dt=$((t1 - t0))
      echo "[OK] $label (${dt}s)"
      rm -f "$log_file"
    else
      local rc=$?
      echo "[FAIL] $label (exit $rc)" >&2
      cat "$log_file" >&2
      rm -f "$log_file"
      return "$rc"
    fi
  else
    echo "--- $label"
    "$@"
  fi
}

sync_venv_if_needed() {
  local stamp_file=".venv/.deps_sha256"
  local current_hash
  current_hash="$(cat pyproject.toml uv.lock 2>/dev/null | sha256sum | awk '{print $1}')"
  if [ ! -x .venv/bin/python ]; then
    run_step "uv venv --python 3.12 .venv" uv venv --python 3.12 .venv
  fi
  if [ "$FORCE_SYNC" -eq 1 ] || [ ! -f "$stamp_file" ] || [ "$(cat "$stamp_file" 2>/dev/null || true)" != "$current_hash" ]; then
    run_step "uv pip install -e .[dev]" uv pip install -q --python .venv/bin/python -e ".[dev]"
    printf '%s\n' "$current_hash" >"$stamp_file"
  elif [ "$QUIET_MODE" -eq 1 ]; then
    echo "[SKIP] uv pip install -e .[dev] (lockfile hash unchanged)"
  fi
}

run_ci_steps() {
  local work_dir="$1"
  export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
  cd "$work_dir"

  sync_venv_if_needed
  BASELINE_BUNDLE_FILE="$(mktemp "${TMPDIR:-/tmp}/evolith_ci_baseline.XXXXXX.json")"
  export EVOLITH_TRUSTED_BASELINE_PATH="$BASELINE_BUNDLE_FILE"
  export EVOLITH_TRUSTED_BASELINE_ROOT="$PWD"
  export EVOLITH_BASELINE_GIT_REF="$BASELINE_REF"
  export EVOLITH_REQUIRE_TRUSTED_BASELINE="1"

  run_step "export trusted baseline ($BASELINE_REF)" export_local_trusted_baseline "$BASELINE_REF" "$BASELINE_BUNDLE_FILE"
  run_step "evolith knowledge rebuild --check" .venv/bin/evolith knowledge rebuild --check

  local verify_args=(--baseline-path "$BASELINE_BUNDLE_FILE")
  if [ "$REQUIRE_TRUSTED_BASELINE" -eq 1 ]; then
    verify_args+=(--require-trusted-baseline)
  fi
  if [ "$VERIFY_RECEIPTS" -eq 1 ]; then
    verify_args+=(--verify-receipts)
  else
    verify_args+=(--no-verify-receipts)
  fi
  if [ "$VERIFY_PROMOTION_LEDGER" -eq 1 ]; then
    verify_args+=(--verify-promotion-ledger)
  else
    verify_args+=(--no-verify-promotion-ledger)
  fi
  run_step "evolith knowledge verify" .venv/bin/evolith knowledge verify "${verify_args[@]}"
  run_step "Starport checks" bash tests/starport-ci.sh
  run_step "ruff check src/ tests/" .venv/bin/ruff check src/ tests/
  run_step "mypy src/evolith" .venv/bin/mypy

  local workers="${EVOLITH_CI_PYTEST_WORKERS:-}"
  if [ -z "$workers" ]; then
    local ncpu
    ncpu="$(nproc 2>/dev/null || echo 4)"
    workers=$(( ncpu > 8 ? 8 : ncpu ))
  fi
  if [ "$workers" != "0" ] && .venv/bin/python -c "import xdist" >/dev/null 2>&1; then
    run_step "pytest -q -n $workers --dist worksteal" .venv/bin/pytest -q --tb=short -n "$workers" --dist worksteal
  else
    run_step "pytest -q" .venv/bin/pytest -q --tb=short
  fi
}

HOST_OS="$(uname -s)"

if [ "$FORCE_LOCAL" -eq 1 ] || [ -z "$REMOTE_HOST" ]; then
  if [ "$HOST_OS" != "Linux" ]; then
    echo "Error: Refusing to run evolith CI locally on $HOST_OS (macOS does not run CI)." >&2
    echo "Run ./scripts/ci_linux.sh directly on your intranet Linux machine, or configure EVOLITH_CI_HOST." >&2
    exit 2
  fi
  echo "==> Running evolith CI directly on Linux host ($(hostname))"
  run_ci_steps "$ROOT_DIR"
  exit 0
fi

BASELINE_BUNDLE_FILE="$(mktemp "${TMPDIR:-/tmp}/evolith_ci_baseline.XXXXXX.json")"
export_local_trusted_baseline "$BASELINE_REF" "$BASELINE_BUNDLE_FILE"

if [ "$QUIET_MODE" -eq 0 ]; then
  echo "==> Syncing $ROOT_DIR -> $REMOTE_HOST:$REMOTE_DIR (port $REMOTE_PORT)"
fi
rsync -az --delete \
  --exclude '/.git/' \
  --exclude '/.venv/' \
  --exclude '/venv/' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '__pycache__/' \
  --exclude '/dist/' \
  --exclude '/build/' \
  --exclude '*.egg-info/' \
  --exclude '/.evolith/' \
  --exclude '*.db' \
  --exclude '*.sqlite*' \
  --exclude '/targets/' \
  --exclude '/results/' \
  --exclude '/workloads/' \
  --exclude '/cache/' \
  --exclude '/.worktrees/' \
  --exclude '/.ci_linux.env' \
  --exclude '/.evolith_trusted_baseline.json' \
  -e "ssh -p $REMOTE_PORT $SSH_OPTS" \
  "$ROOT_DIR/" "$REMOTE_HOST:$REMOTE_DIR/"
rsync -az -e "ssh -p $REMOTE_PORT $SSH_OPTS" \
  "$BASELINE_BUNDLE_FILE" "$REMOTE_HOST:$REMOTE_DIR/.evolith_trusted_baseline.json"

if [ "$QUIET_MODE" -eq 0 ]; then
  echo "==> Running Linux knowledge + ruff + pytest CI on $REMOTE_HOST"
fi
# shellcheck disable=SC2086
ssh -p "$REMOTE_PORT" $SSH_OPTS "$REMOTE_HOST" bash -s -- \
  "$REMOTE_DIR" "${EVOLITH_CI_PYTEST_WORKERS:-}" "$QUIET_MODE" "$FORCE_SYNC" \
  "$REQUIRE_TRUSTED_BASELINE" "$VERIFY_RECEIPTS" "$VERIFY_PROMOTION_LEDGER" <<'EOF'
set -euo pipefail
if [ "$(uname -s)" != "Linux" ]; then
  echo "Error: Target CI host must be Linux, got $(uname -s)" >&2
  exit 2
fi
REMOTE_DIR="${1/#\~/$HOME}"
WORKERS="${2:-}"
QUIET_MODE="${3:-0}"
FORCE_SYNC="${4:-0}"
REQUIRE_TRUSTED_BASELINE="${5:-1}"
VERIFY_RECEIPTS="${6:-1}"
VERIFY_PROMOTION_LEDGER="${7:-1}"
if [ -z "$WORKERS" ]; then
  NCPU="$(nproc 2>/dev/null || echo 4)"
  WORKERS=$(( NCPU > 8 ? 8 : NCPU ))
fi
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
cd "$REMOTE_DIR"

REMOTE_BUNDLE="$PWD/.evolith_trusted_baseline.json"
trap 'rm -f "$REMOTE_BUNDLE"' EXIT
export EVOLITH_TRUSTED_BASELINE_PATH="$REMOTE_BUNDLE"
export EVOLITH_TRUSTED_BASELINE_ROOT="$PWD"
export EVOLITH_REQUIRE_TRUSTED_BASELINE="1"

run_step() {
  local label="$1"
  shift
  local t0 t1 dt
  t0="$(date +%s)"
  if [ "$QUIET_MODE" -eq 1 ]; then
    local log_file
    log_file="$(mktemp)"
    if "$@" >"$log_file" 2>&1; then
      t1="$(date +%s)"
      dt=$((t1 - t0))
      echo "[OK] $label (${dt}s)"
      rm -f "$log_file"
    else
      local rc=$?
      echo "[FAIL] $label (exit $rc)" >&2
      cat "$log_file" >&2
      rm -f "$log_file"
      return "$rc"
    fi
  else
    echo "--- $label"
    "$@"
  fi
}

STAMP_FILE=".venv/.deps_sha256"
CURRENT_HASH="$(cat pyproject.toml uv.lock 2>/dev/null | sha256sum | awk '{print $1}')"
if [ ! -x .venv/bin/python ]; then
  run_step "uv venv --python 3.12 .venv" uv venv --python 3.12 .venv
fi
if [ "$FORCE_SYNC" -eq 1 ] || [ ! -f "$STAMP_FILE" ] || [ "$(cat "$STAMP_FILE" 2>/dev/null || true)" != "$CURRENT_HASH" ]; then
  run_step "uv pip install -e .[dev]" uv pip install -q --python .venv/bin/python -e ".[dev]"
  printf '%s\n' "$CURRENT_HASH" >"$STAMP_FILE"
elif [ "$QUIET_MODE" -eq 1 ]; then
  echo "[SKIP] uv pip install -e .[dev] (lockfile hash unchanged)"
fi

run_step "evolith knowledge rebuild --check" .venv/bin/evolith knowledge rebuild --check
VERIFY_ARGS=(--baseline-path "$REMOTE_BUNDLE" --require-trusted-baseline)
if [ "$VERIFY_RECEIPTS" -eq 1 ]; then
  VERIFY_ARGS+=(--verify-receipts)
else
  VERIFY_ARGS+=(--no-verify-receipts)
fi
if [ "$VERIFY_PROMOTION_LEDGER" -eq 1 ]; then
  VERIFY_ARGS+=(--verify-promotion-ledger)
else
  VERIFY_ARGS+=(--no-verify-promotion-ledger)
fi
run_step "evolith knowledge verify" .venv/bin/evolith knowledge verify "${VERIFY_ARGS[@]}"
run_step "Starport checks" bash tests/starport-ci.sh
run_step "ruff check src/ tests/" .venv/bin/ruff check src/ tests/
run_step "mypy src/evolith" .venv/bin/mypy

if [ "$WORKERS" != "0" ] && .venv/bin/python -c "import xdist" >/dev/null 2>&1; then
  run_step "pytest -q -n $WORKERS --dist worksteal" .venv/bin/pytest -q --tb=short -n "$WORKERS" --dist worksteal
else
  run_step "pytest -q" .venv/bin/pytest -q --tb=short
fi
EOF
