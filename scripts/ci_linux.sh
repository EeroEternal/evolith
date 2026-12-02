#!/usr/bin/env bash
set -euo pipefail

# Run full evolith ruff + pytest CI gates on Linux ONLY (never on GitHub Actions or macOS).
#
# Execution modes:
#   - Direct on-Linux mode: When invoked directly on a Linux machine with `--local` (or with no
#     remote host configured), runs CI in-place inside the local checkout.
#   - Remote dispatch mode: When `--host` / `EVOLITH_CI_HOST` is configured (e.g. from macOS to an
#     intranet Linux machine), syncs via rsync+ssh and runs CI on the target Linux host.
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

usage() {
  cat <<'EOF'
Usage: ./scripts/ci_linux.sh [options]

Options:
  --local              Run CI directly on the current machine (requires Linux; refused on macOS)
  --host <user@host>   Intranet Linux SSH target (or set EVOLITH_CI_HOST)
  --port <port>        SSH port (default: 22, or EVOLITH_CI_PORT)
  --dir <remote_dir>   Remote workspace directory (default: evolith-ci, or EVOLITH_CI_DIR)
  --ssh-opts <opts>    Extra ssh options (default: "-o BatchMode=yes", or EVOLITH_CI_SSH_OPTS)
  -h, --help           Show this help message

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

run_ci_steps() {
  local work_dir="$1"
  export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
  cd "$work_dir"

  if [ ! -x .venv/bin/python ]; then
    echo "--- creating Python 3.12 .venv with uv"
    uv venv --python 3.12 .venv
  fi
  echo "--- syncing evolith[dev] into .venv"
  uv pip install --python .venv/bin/python -e ".[dev]"

  echo "--- ruff check src/ tests/"
  .venv/bin/ruff check src/ tests/

  local workers="${EVOLITH_CI_PYTEST_WORKERS:-}"
  if [ -z "$workers" ]; then
    local ncpu
    ncpu="$(nproc 2>/dev/null || echo 4)"
    workers=$(( ncpu > 8 ? 8 : ncpu ))
  fi
  if [ "$workers" != "0" ] && .venv/bin/python -c "import xdist" >/dev/null 2>&1; then
    echo "--- pytest -q -n $workers --dist worksteal"
    .venv/bin/pytest -q -n "$workers" --dist worksteal
  else
    echo "--- pytest -q"
    .venv/bin/pytest -q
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

echo "==> Syncing $ROOT_DIR -> $REMOTE_HOST:$REMOTE_DIR (port $REMOTE_PORT)"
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
  -e "ssh -p $REMOTE_PORT $SSH_OPTS" \
  "$ROOT_DIR/" "$REMOTE_HOST:$REMOTE_DIR/"

echo "==> Running Linux ruff + pytest CI on $REMOTE_HOST"
# shellcheck disable=SC2086
ssh -p "$REMOTE_PORT" $SSH_OPTS "$REMOTE_HOST" bash -s -- "$REMOTE_DIR" "${EVOLITH_CI_PYTEST_WORKERS:-}" <<'EOF'
set -euo pipefail
if [ "$(uname -s)" != "Linux" ]; then
  echo "Error: Target CI host must be Linux, got $(uname -s)" >&2
  exit 2
fi
REMOTE_DIR="${1/#\~/$HOME}"
WORKERS="${2:-}"
if [ -z "$WORKERS" ]; then
  NCPU="$(nproc 2>/dev/null || echo 4)"
  WORKERS=$(( NCPU > 8 ? 8 : NCPU ))
fi
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
cd "$REMOTE_DIR"

if [ ! -x .venv/bin/python ]; then
  echo "--- creating Python 3.12 .venv with uv"
  uv venv --python 3.12 .venv
fi
echo "--- syncing evolith[dev] into .venv"
uv pip install --python .venv/bin/python -e ".[dev]"

echo "--- ruff check src/ tests/"
.venv/bin/ruff check src/ tests/

if [ "$WORKERS" != "0" ] && .venv/bin/python -c "import xdist" >/dev/null 2>&1; then
  echo "--- pytest -q -n $WORKERS --dist worksteal"
  .venv/bin/pytest -q -n "$WORKERS" --dist worksteal
else
  echo "--- pytest -q"
  .venv/bin/pytest -q
fi
EOF
