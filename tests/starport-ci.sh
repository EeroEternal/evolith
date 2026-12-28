#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for check in plan quality wave; do
    bash "tests/starport-$check.sh"
done
