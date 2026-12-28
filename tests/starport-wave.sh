#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=$(mktemp -d)
trap 'rm -rf -- "$d"' EXIT
jq -n '
{schema:"starport.eval.v1",target:{replicas:1,model:"example"},
 agentx:{profile:"test",observe_audit:{parity_ok:true,schema_v1_valid:true,rows:2,
   status_200_rows:2,replicas_seen:["a"],observed_completion_tokens:8,observed_prompt_tokens:16},
 points:[1,2|{concurrency:.,error_rate:0,failed_turns:0,incomplete_streams:0,sessions_started:1,
 sessions_completed:1,total_turns:1,status_counts:{"200":1},total_completion_tokens:4,total_prompt_tokens:8,
 output_tok_s:(10*.),ttft_all_ms:{p95:(100*.)},ttft_cold_ms:{p95:(200*.)},interactivity_tok_s:{p50:20},
 xengine:[{num_preemptions_total:1,prefix_cache_evictions_total:0,prefix_cache_hits_total:0,
 prefix_cache_queries_total:2,spec_decode_num_draft_tokens_total:6,spec_decode_num_accepted_tokens_total:3,
 spec_decode_num_drafts_total:2,step_prefill_uncached_tokens_total:8,step_prefill_cached_tokens_total:0,
 step_decode_tokens_total:4,kv_before:0,kv_after:0,step_duration_seconds_total:1}]}]}}' >"$d/input"
plan() { scripts/starport-wave "$d/$1" "$d/$2" "$3" 10 "${4:-400}"; }
plan archive input 150 | jq -e '.starport.session_lanes==1 and .deployment_approved==false and
 .xengine.speculative.acceptance==0.5 and .xengine.memory.next=="screen_lower_max_running_requests"'
if plan archive input 150; then exit 1; fi
plan fast input 200 | jq -e '.starport.session_lanes==2'
plan cold input 200 300 | jq -e '.starport.session_lanes==1'
plan low input 50 | jq -e '.gap=="no_feasible_concurrency"'
jq '.agentx.points[0].failed_turns=1' "$d/input" >"$d/failure"
plan archive failure 150 | jq -e '.gap=="incomplete_or_unverified_sweep" and .starport==null'
jq '.agentx.points[0].xengine[0].num_preemptions_total=-1' "$d/input" >"$d/invalid"
if plan archive invalid 150; then exit 1; fi

plan boundary input 200 | jq -e '.xengine.speculative.next=="retain_and_measure_verification_cost"'
jq '.agentx.points[].xengine[0].spec_decode_num_accepted_tokens_total=2' "$d/input" >"$d/low-acceptance"
plan short low-acceptance 200 | jq -e '.xengine.speculative.next=="screen_shorter_draft"'
jq '.target.replicas=2 | .agentx.points[].xengine += [{"idle":true}]' "$d/input" >"$d/partial"
plan partial-archive partial 200 | jq -e '.gap=="partial_replica_coverage" and
 .observed.sweep_replicas==1 and .observed.session_lanes==2 and .starport==null and .xengine==null'
jq '.agentx.observe_audit.replicas_seen=[]' "$d/partial" >"$d/empty"
plan no-coverage empty 200 | jq -e '.gap=="incomplete_or_unverified_sweep"'
jq '.agentx.points[].xengine=[{"idle":true}]' "$d/input" >"$d/inactive"
if plan inactive-archive inactive 200; then exit 1; fi
jq '.target.replicas=2 | .agentx.observe_audit.replicas_seen=["a","b"] |
    .agentx.points[] |= (del(.xengine) + {theoretical_prefix_hit_rate:0.8,observed_cache_hit_rate:0.72})' "$d/input" >"$d/near"
plan near-archive near 200 | jq -e '.starport.affinity=="retain"'
jq '.agentx.points[].observed_cache_hit_rate=0.71' "$d/near" >"$d/far"
plan far-archive far 200 | jq -e '.starport.affinity=="screen_credit_0_1_2"'
