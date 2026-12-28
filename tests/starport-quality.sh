#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
fixture='{"model":"test","case":"json","seed":1,"elapsed_ms":100,"ok":true,"fast":false,"calls":[{"http":200,"completion":3,"prompt":4,"finish":"stop","cached":0}]}'
pair(){ jq -c ".,(.fast=true | .elapsed_ms=75 | $1)" <<<"$fixture"; }
pair '.' | scripts/starport-quality | jq -e '.comparisons[0].median_saved_ms==25 and (.deployment_approved|not)'
pair '.ok=false' | scripts/starport-quality | jq -e '.comparisons[0].gap=="quality_or_transport_failure"'
pair '.calls[0].cached=1' | scripts/starport-quality | jq -e '.comparisons[0].gap=="cache_mismatch"'
if pair '.case="agent"' | scripts/starport-quality; then exit 1; fi
if pair '.fast=false' | scripts/starport-quality; then exit 1; fi
pair '.calls[0].cached=null' | scripts/starport-quality | jq -e '.comparisons[0].gap=="unreported_cache"'
