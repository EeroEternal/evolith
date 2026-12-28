#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
jq -nc 'range(1;61) as $i | {schema:"starport.v1",model:"test",gpu:"test",capacity:8,
    id:$i,pending:1,status:200,prompt:32,completion:8,
    replica:(if $i%2==1 then "a" else "b" end),
    elapsed_ms:(if $i%2==1 then 10 else 20 end)}' > "$dir/input"
scripts/starport-plan "$dir/archive" < "$dir/input" | jq -e '
  .target=="test" and .models[0].proposal.replica=="a" and (.deployment_approved|not)'
if scripts/starport-plan "$dir/archive" < "$dir/input"; then exit 1; fi
jq -c '.id+=60 | if .id==61 then .status=503 else . end' "$dir/input" |
    scripts/starport-plan "$dir/archive" | jq -e '.target==null and .models[0].gap=="failed_or_unmetered_requests"'
if jq -c '.id+=120 | .tenant="invalid"' "$dir/input" | scripts/starport-plan "$dir/archive"; then exit 1; fi
cmp "$dir/input" "$dir/archive/batch-0000000000000060/trace.jsonl"
