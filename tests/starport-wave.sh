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

jq '.agentx.points[].xengine[] |= with_entries(select(.key|test("^(spec_decode|prefix_cache)_")|not))' "$d/input" >"$d/no-groups"
plan no-groups-plan no-groups 200 | jq -e '.xengine.speculative.gap=="speculative_metrics_unavailable" and
 .xengine.memory.apc_metrics_complete==false and .xengine.execution.step_seconds_per_output_token>0'
for key in prefix_cache_hits_total spec_decode_num_drafts_total step_decode_tokens_total; do
    jq --arg key "$key" 'del(.agentx.points[0].xengine[0][$key])' "$d/input" >"$d/broken"
    if plan broken-plan broken 200; then exit 1; fi
done

jq '.agentx.points[0].replica_requests={"a":1} | .agentx.points[1].replica_requests={"b":1}' "$d/near" >"$d/limited"
plan limited-plan limited 200 | jq -e '.gap=="partial_replica_coverage" and .observed.point_requests=={"b":1}'
jq '.agentx.points[1].replica_requests={"b":2}' "$d/limited" >"$d/overcount"
plan overcount-plan overcount 200 | jq -e '.gap=="incomplete_or_unverified_sweep"'
mkdir "$d/samples"
echo '[{"samples":10,"max_MiB":4096}]' >"$d/samples/memory.json"
echo '{"samples":10,"kv_max":0.51,"running_max":4,"waiting_max":2}' >"$d/samples/0.kv.json"
echo '{"prefill_steps":2,"decode_steps":8,"step_ms":2000}' >"$d/samples/0.steps.json"
scripts/starport-wave "$d/bound" "$d/input" 200 10 400 "$d/samples" |
    jq -e '.samples.sampled_kv_max==0.51 and .samples.sampled_gpu_max_MiB==4096 and .samples.decode_steps==8'
sed -i 's/2000/1990/' "$d/samples/0.steps.json"
if scripts/starport-wave "$d/unbound" "$d/input" 200 10 400 "$d/samples"; then exit 1; fi

sed -i 's/1990/2000/' "$d/samples/0.steps.json"
echo '[{"samples":10,"max_MiB":4096},{"samples":10,"max_MiB":512}]' >"$d/samples/memory.json"
cp "$d/samples/0.kv.json" "$d/samples/1.kv.json"
echo '{"prefill_steps":0,"decode_steps":0,"step_ms":0}' >"$d/samples/1.steps.json"
scripts/starport-wave "$d/idle" "$d/partial" 200 10 400 "$d/samples" |
    jq -e '.gap=="partial_replica_coverage" and .samples.decode_steps==8 and .starport==null'
for field in prefill_steps decode_steps step_ms; do
    jq -n --arg field "$field" '{prefill_steps:0,decode_steps:0,step_ms:0} | .[$field]=1' >"$d/samples/1.steps.json"
    if scripts/starport-wave "$d/bad-$field" "$d/partial" 200 10 400 "$d/samples" 2>"$d/error"; then exit 1; fi
    grep -q 'mismatched step interval' "$d/error"
done

mkdir "$d/pairs"
cp "$d/samples/"{0.steps.json,0.kv.json,memory.json} "$d/pairs/"
for seed in 10 11; do
    for step in 32 64; do
        jq --argjson seed "$seed" --argjson step "$step" '
          .target.hardware="test" | .target.label=($step|tostring) | .agentx.seed=$seed |
          .agentx.points[] |= (.replica_requests={a:1}|.xengine[0].num_preemptions_total=0|.output_tok_s+=$step)
        ' "$d/input" >"$d/receipt"
        scripts/starport-wave "$d/search" "$d/receipt" 200 10 400 "$d/pairs" >/dev/null
        jq -n --arg id "$(sha256sum <"$d/receipt"|cut -d" " -f1)" --argjson step "$step" \
          '{id:$id,settings:{step:$step,draft:3,pressure:false}}' >>"$d/runs"
    done
done
jq -s '{steps:[32,64,96],runs:.}' "$d/runs" >"$d/campaign"
scripts/starport-next "$d/search" "$d/campaign" |
    jq -e '.reference.step==64 and .candidate.step==96 and .deployment_approved==false'
jq 'del(.runs[-1])' "$d/campaign" >"$d/unpaired"
if scripts/starport-next "$d/search" "$d/unpaired"; then exit 1; fi
jq '.runs[1].settings.step=32' "$d/campaign" >"$d/mismatched"
if scripts/starport-next "$d/search" "$d/mismatched"; then exit 1; fi
jq '.steps=[32,64]' "$d/campaign" >"$d/exhausted"
scripts/starport-next "$d/search" "$d/exhausted" | jq -e '.gap=="neighborhood_exhausted" and .candidate==null'
jq '.batch_thresholds=[2,4,5]' "$d/campaign" >"$d/adaptive"
scripts/starport-next "$d/search" "$d/adaptive" | jq -e '.candidate.high_batch=={threshold:4,tokens:2} and .deployment_approved==false'
jq '(.runs[]|select(.settings.step==64)).settings.high_batch={threshold:4,tokens:2}' "$d/adaptive" >"$d/history"
scripts/starport-next "$d/search" "$d/history" | jq -e '.candidate.high_batch=={threshold:2,tokens:2}'
jq '.runs[0].settings.high_batch={threshold:4,tokens:3}' "$d/adaptive" >"$d/bad_width"
if scripts/starport-next "$d/search" "$d/bad_width";then exit 1;fi
jq '.spec_mixed_grid=[16,48,64]' "$d/campaign" >"$d/mixed"
scripts/starport-next "$d/search" "$d/mixed" | jq -e '.candidate.spec_mixed_tokens==16 and .candidate.step==64'
jq '(.runs[] | select(.settings.step==64)).settings.spec_mixed_tokens=48' "$d/mixed" >"$d/capped"
scripts/starport-next "$d/search" "$d/capped" | jq -e '.candidate.spec_mixed_tokens==64'
for change in '.runs[0].settings.spec_mixed_tokens=48' '.runs[0].settings.spec_mixed_tokens=20' \
    '.runs[0].settings.spec_mixed_tokens=[16]' '.spec_mixed_grid=[16,16]' '.spec_mixed_grid=[0,16]' \
    '.spec_mixed_grid=[256]' '.spec_mix_grid=[16]' '.steps=64'; do
    jq "$change" "$d/mixed" >"$d/invalid"
    if scripts/starport-next "$d/search" "$d/invalid" 2>"$d/error";then exit 1;fi
    grep -q "invalid search bounds or receipt identifiers" "$d/error"
done
id=$(jq -r '.runs[0].id' "$d/campaign")
sed -i 's/"output_tok_s": [0-9]*/"output_tok_s": 999/' "$d/search/wave-$id/plan.json"
if scripts/starport-next "$d/search" "$d/campaign"; then exit 1; fi

mkdir "$d/double"
cp "$d/pairs/"* "$d/double/"
cp "$d/pairs/0.kv.json" "$d/double/1.kv.json"
cp "$d/pairs/0.steps.json" "$d/double/1.steps.json"
for seed in 10 11; do
    for n in 1 2; do
        jq --argjson n "$n" --argjson seed "$seed" '
          .target |= (.replicas=$n | .hardware=(($n|tostring)+"xtest")) |
          .agentx.seed=$seed | .agentx.observe_audit.replicas_seen=["a","b"][:$n] |
          .agentx.points=[.agentx.points[0] |
            .replica_requests=(if $n==1 then {a:2} else {a:1,b:1} end) |
            .total_turns=2 | .status_counts={"200":2} | .total_completion_tokens=8 | .total_prompt_tokens=16 |
            .xengine[0] |= (.num_preemptions_total=0 | .step_duration_seconds_total=2) |
            .xengine |= [.[] as $x | range($n) | $x] | .output_tok_s *= $n]
        ' "$d/input" >"$d/scale"
        samples="$d/pairs"
        if ((n==2)); then samples="$d/double"; fi
        scripts/starport-wave "$d/search" "$d/scale" 200 10 400 "$samples" >/dev/null
        jq -n --arg id "$(sha256sum <"$d/scale"|cut -d" " -f1)" \
          '{id:$id,settings:{step:32,draft:3,pressure:false}}' >>"$d/grid"
    done
done
jq -s '{steps:[32],runs:.,capacity:{hardware_per_replica:"test",replicas:[1,2,3],lanes:[1,2]}}' "$d/grid" >"$d/bounds"
scripts/starport-next "$d/search" "$d/bounds" |
    jq -e '.reference.replicas==2 and .candidate.replicas==3 and .candidate.lanes==1 and .deployment_approved==false'
jq '.capacity.replicas=[1,2]' "$d/bounds" >"$d/lanes"
scripts/starport-next "$d/search" "$d/lanes" | jq -e '.candidate.lanes==2 and .candidate.replicas==2'
for change in 'del(.capacity)' '.capacity.replicas=[1]' '.capacity.lanes=[2]' '.capacity.hardware_per_replica="other"' '.capacity.lanes=[1,1]'; do
    jq "$change" "$d/bounds" >"$d/invalid"
    if scripts/starport-next "$d/search" "$d/invalid"; then exit 1; fi
done
jq '.runs[].settings.pressure_ties=true |
  .capacity.replicas=[1,2] | .capacity.lanes=[1]' "$d/bounds" >"$d/ties"
scripts/starport-next "$d/search" "$d/ties" |
    jq -e '.reference.pressure_ties and .candidate.pressure==false and (.candidate|has("pressure_ties")|not)'
for change in '.runs[0].settings.pressure=true' '.runs[0].settings.pressure_ties=false';do
    jq "$change" "$d/ties" >"$d/bad-ties"
    if scripts/starport-next "$d/search" "$d/bad-ties";then exit 1;fi
done
jq '.pressure_thresholds=[30,40,55]' "$d/ties" >"$d/thresholds"
scripts/starport-next "$d/search" "$d/thresholds" |
    jq -e '.candidate.pressure_at_percent==30 and .candidate.pressure_ties and .candidate.pressure==false'
jq '.runs[].settings.pressure_at_percent=40' "$d/thresholds" >"$d/conditional"
scripts/starport-next "$d/search" "$d/conditional" | jq -e '.candidate.pressure_at_percent==30'
for change in '.pressure_thresholds=[40,100]' '.pressure_thresholds=[40,40]' '.pressure_thresholds=[30]' \
    'del(.runs[0].settings.pressure_ties)' '.runs[0].settings.pressure_at_percent=null' '.runs[0].settings.pressure_at_percent=[40]';do
    jq "$change" "$d/conditional" >"$d/invalid"
    if scripts/starport-next "$d/search" "$d/invalid";then exit 1;fi
done
