# GCP Mobile-SSH Operations & Public Docker Release Workflow

This guide sets up a lightweight **GCP Linux VM** as an always-on control plane for:
1. Running `evolith` campaigns against remote GPU/NPU clusters (SM120, Ascend 910C/950DT, PPU-ZW810E);
2. Automatically promoting `ACCEPTED` winners into isolated `XEngine` branches, running local Linux CI (`./scripts/ci_linux.sh --local --quiet`, never GitHub Actions), and opening PRs;
3. Building and publishing license-compliant public Docker images (`sm120`, `ascend`, and MIT-only `sail-overlay`) with explicit confirmation;
4. Checking status and approving releases comfortably from a mobile phone over **Mosh + tmux** with **Cloudflare Email Service** notifications.

---

## 1. Provision GCP Control-Plane VM

Recommended VM:
- Region: `asia-east1` (low latency to Asia clusters & fast direct push to GHCR / Docker Hub)
- Machine type: `e2-standard-8` (8 vCPU, 32 GiB RAM, 200 GiB Balanced PD, Ubuntu 24.04 LTS)
- Network security:
  - Prefer **Tailscale** (or GCP IAP TCP forwarding) and keep public TCP `22` closed;
  - Enforce key-only SSH (`PasswordAuthentication no`);
  - If using `mosh` over Tailscale, UDP ports `60000-61000` work automatically inside the tailnet.

Bootstrap the VM:

```bash
sudo bash deploy/gcp/bootstrap_gcp_ops.sh
```

---

## 2. Configure Cloudflare Email Service Notifications

1. In the Cloudflare dashboard, enable **Email Service** on a domain you control and verify the sender address (e.g., `evolith-ops@yourdomain.example`).
2. Create a scoped Cloudflare API token with **Email Sending: Edit** permission only.
3. Put credentials strictly in `/opt/evolith-ops/secrets/ops.env` (`chmod 600`, never committed to git):

```bash
CF_ACCOUNT_ID="<your-account-id>"
CF_EMAIL_API_TOKEN="<your-email-sending-token>"
CF_EMAIL_FROM="evolith-ops@yourdomain.example"
EVOLITH_NOTIFY_EMAIL="<your-email-address>"
```

Verify delivery via the official REST endpoint (`POST /client/v4/accounts/{account_id}/email/sending/send`):

```bash
evo-notify-test --dry-run
evo-notify-test
```

---

## 3. Connect Remote GPU/NPU Compute Nodes Safely

- **Publicly reachable jump hosts** (e.g., Ascend 910C cluster): configure `~/.ssh/config` with `ProxyJump` and key-based auth (`chmod 600 ~/.ssh/config`).
- **Intranet VPN-gated clusters** (e.g., SM120 / PPU-ZW810E): establish an **outbound-only** reverse tunnel (`autossh` or Tailscale/WireGuard) from an intranet Linux bastion to the GCP VM so no inbound firewall rules are opened into the intranet.

---

## 4. Mobile Phone Workflow (Termius / Blink + Mosh + tmux)

Connect from your phone and attach to the persistent session:

```bash
mosh <user>@<gcp-tailscale-host> -- evo-tmux
```

Compact phone-width commands (`<= 54` columns):

```bash
# 1. Inspect repos, archive acceptance summary, and Cloudflare Email readiness
evo-status

# 2. Tail live nightly evolution / CI logs
evo-watch

# 3. Promote an ACCEPTED candidate into isolated XEngine branches, run Linux CI, open PRs, and email summary
evo-promote \
  --candidate-id <id> \
  --archive-path /opt/evolith-ops/state/xengine_archive.db \
  --xengine-repo /opt/evolith-ops/repos/XEngine \
  --run-ci --open-pr --notify

# 4. After reviewing & merging PRs and tagging vX.Y.Z on XEngine, dry-run then publish XEngine Docker image + email receipt
evo-publish \
  --repo /opt/evolith-ops/repos/XEngine \
  --engine xengine \
  --backend sm120 \
  --tag v1.6.2 \
  --registry ghcr.io/<org> \
  --base-image vllm/vllm-openai@sha256:<64-hex> \
  --notify

# Add `--push --confirm-publish --sign --sbom` after verifying the dry-run plan.
```

> **Public Image & License Boundary**: Public Docker images are built and published strictly from **`XEngine`** (`ghcr.io/<org>/xengine:<tag>-<backend>`). Public registries accept `--backend sm120`, `--backend ascend`, and MIT-only `--backend sail-overlay` (`FROM scratch`). Full vendor SAIL images (`Dockerfile.sail`) are rejected fail-closed by `XEngine/scripts/publish_release_image.py`.

## XEngine and Nebula deployment bundle

The XEngine publisher still builds and gates a single engine image. For the
two-service SM120 distribution, build the Nebula image separately in the
Nebula checkout with `scripts/build_cli_image.sh nebula:local`. Run its Linux
CI and validate the assembled gateway from the Evolith checkout with
`NEBULA_IMAGE=nebula:local python3 scripts/smoke_agentic.py`. This uses the
local `rust:1.93.1-bookworm` image as a CPU fixture, an isolated Compose
project, and an ephemeral port. It exercises routing only. Validate model
correctness, tool output and cache behavior on the target GPU separately.

For a release, obtain both immutable references from the approved registry
after each image has passed its own release process. Use the full SM120
runtime. The packager writes a new ZIP and refuses tag-only references.

```sh
python3 deploy/agentic/bundle.py \
  --xengine "$XENGINE_DIGEST_REF" --nebula "$NEBULA_DIGEST_REF" \
  --deployment dist/nebula/nebula-deployment.json \
  --output dist/agentic-sm120.zip
```

Omit `--deployment` for the generic template; pass the `evolith
export-nebula` manifest to carry profile `extra_args` and allowlisted
`XENGINE_*` env vars in a generated `compose.override.yaml`. The generated
`.env.example` prefills `MODEL_UID`, `WORLD_SIZE`, and DeepSeek-V4.1 tokenizer
mode; `MODEL_DIR` and `NEBULA_TOKEN` remain user-supplied. The bundle also
ships an optional `gpu-metrics` Compose profile (`--profile gpu-metrics`) for
on-demand `nvidia-smi` GPU metrics with model attribution.

The archive contains Compose configuration, an environment template,
deployment instructions and a checksum manifest. Image layers, model weights
and credentials stay outside the archive. Packaging does not check registry
availability, grant release approval or push artifacts.
