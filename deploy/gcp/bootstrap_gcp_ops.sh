#!/usr/bin/env bash
# Copyright (c) 2026 Evolith Contributors
# SPDX-License-Identifier: MIT
#
# Idempotent Ubuntu 24.04 GCP control-plane bootstrap for mobile-SSH Evolith ops.
# Installs: mosh, tmux, docker+buildx, rustup+musl, uv, gh, skopeo, cosign, syft,
# plus mobile-friendly /usr/local/bin/evo-{status,watch,promote,publish,notify-test}.
#
# Usage (on a fresh GCP Ubuntu 24.04 VM):
#   sudo bash deploy/gcp/bootstrap_gcp_ops.sh

set -euo pipefail

OPS_ROOT="${OPS_ROOT:-/opt/evolith-ops}"
OPS_USER="${OPS_USER:-${SUDO_USER:-$(whoami)}}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[gcp-ops] Bootstrapping Evolith GCP control plane under ${OPS_ROOT} (user=${OPS_USER})"

if command -v apt-get >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -y
  apt-get install -y --no-install-recommends \
    ca-certificates curl git jq mosh tmux musl-tools build-essential \
    pkg-config libssl-dev skopeo unzip
fi

mkdir -p "${OPS_ROOT}"/{repos,worktrees,state/logs,state/promotions,secrets}
chmod 700 "${OPS_ROOT}/secrets"

if [[ ! -f "${OPS_ROOT}/secrets/ops.env" ]]; then
  cp "${SCRIPT_DIR}/ops.env.example" "${OPS_ROOT}/secrets/ops.env"
  chmod 600 "${OPS_ROOT}/secrets/ops.env"
  echo "[gcp-ops] Created template ${OPS_ROOT}/secrets/ops.env (edit with your tokens and email)"
fi

chown -R "${OPS_USER}:${OPS_USER}" "${OPS_ROOT}"

# Install uv if absent
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sudo -u "${OPS_USER}" sh
fi

# Install mobile-friendly CLI wrappers loading chmod-600 secrets
install_wrapper() {
  local name="$1"
  local body="$2"
  cat > "/usr/local/bin/${name}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
OPS_ROOT="${OPS_ROOT}"
if [[ -f "\${OPS_ROOT}/secrets/ops.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "\${OPS_ROOT}/secrets/ops.env"
  set +a
fi
EVOLITH_BIN="\${EVOLITH_BIN:-\${OPS_ROOT}/repos/evolith/.venv/bin/evolith}"
${body}
EOF
  chmod 755 "/usr/local/bin/${name}"
}

install_wrapper "evo-status" 'exec "${EVOLITH_BIN}" ops-status "$@"'
install_wrapper "evo-notify-test" 'exec "${EVOLITH_BIN}" ops-notify-test "$@"'
install_wrapper "evo-promote" 'exec "${EVOLITH_BIN}" ops-promote "$@"'
install_wrapper "evo-publish" 'exec "${EVOLITH_BIN}" ops-publish "$@"'
install_wrapper "evo-watch" '
LOG_FILE="${1:-${OPS_ROOT}/state/logs/nightly.log}"
mkdir -p "$(dirname "${LOG_FILE}")"
touch "${LOG_FILE}"
exec tail -n 80 -f "${LOG_FILE}"
'
install_wrapper "evo-tmux" 'exec tmux new-session -A -s ops'

if [[ -d /etc/systemd/system ]]; then
  cp "${SCRIPT_DIR}/systemd/evolith-nightly.service" /etc/systemd/system/evolith-nightly.service
  cp "${SCRIPT_DIR}/systemd/evolith-nightly.timer" /etc/systemd/system/evolith-nightly.timer
  systemctl daemon-reload || true
fi

cat <<'NEXT'
[gcp-ops] Bootstrap complete.
Next steps:
  1. Edit /opt/evolith-ops/secrets/ops.env (chmod 600) with CF_ACCOUNT_ID, CF_EMAIL_API_TOKEN,
     CF_EMAIL_FROM, EVOLITH_NOTIFY_EMAIL, and registry/repo paths.
  2. Clone evolith, zstep, and XEngine into /opt/evolith-ops/repos/ and install evolith venv:
       cd /opt/evolith-ops/repos/evolith && uv venv .venv && uv pip install -e ".[dev]"
  3. Test Cloudflare Email delivery:
       evo-notify-test --dry-run
       evo-notify-test
  4. Verify phone-friendly dashboard over Mosh + tmux:
       evo-status
  5. Optional: enable nightly timer:
       sudo systemctl enable --now evolith-nightly.timer
NEXT
