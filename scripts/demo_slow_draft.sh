#!/usr/bin/env bash
# Demo: slow-draft fallback and draft-slot recovery.
#
# Prereq: the service is running with a single draft slot, e.g.
#   docker compose up --build        # compose sets MAX_CONCURRENT_DRAFTS=1
#
# What you should see:
#   1) fast draft    -> every round drafts and verifies ("ok")
#   2) slow draft    -> every round overruns the wait limit ("timeout"),
#                       the target model appends one greedy token per round,
#                       tokens/stop_reason still identical to /v1/greedy-decode
#   3) two concurrent requests with MAX_CONCURRENT_DRAFTS=1:
#                       A holds the only slot, B falls back
#                       ("quota_exhausted"); once A finishes, C drafts
#                       normally again ("ok") -- the slot was handed back
#                       only after A's draft calls actually ended.
set -euo pipefail

BASE="${BASE_URL:-http://127.0.0.1:8000}"
show='import json,sys
d=json.load(sys.stdin)
print("tokens:", d["token_ids"])
print("stop:", d["stop_reason"],
      " target_calls:", d["num_target_model_calls"],
      " draft_calls:", d["num_draft_model_calls"],
      " verified:", d["total_verified_positions"])
print("statuses:", [r["draft_status"] for r in d["rounds"]])'

echo '=== 1) fast draft: every round verifies drafted candidates ==='
curl -s -X POST "$BASE/v1/speculative-decode" \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":16,"max_positions_per_round":4}' \
  | python3 -c "$show"

echo
echo '=== 2) slow draft (300ms) vs wait limit (50ms): timeout fallback ==='
curl -s -X POST "$BASE/v1/speculative-decode" \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":16,"max_positions_per_round":4,"draft_timeout_ms":50,"simulated_draft_latency_ms":300}' \
  | python3 -c "$show"

echo
echo '--- greedy reference: tokens and stop_reason must match 1) and 2) ---'
curl -s -X POST "$BASE/v1/greedy-decode" \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":16}' \
  | python3 -c 'import json,sys
d=json.load(sys.stdin)
print("tokens:", d["token_ids"])
print("stop:", d["stop_reason"], " target_calls:", d["num_target_model_calls"])'

echo
echo '=== 3) quota exhaustion and recovery (needs MAX_CONCURRENT_DRAFTS=1) ==='
echo '--- A (background): slow draft, holds the only draft slot ---'
curl -s -X POST "$BASE/v1/speculative-decode" \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":16,"max_positions_per_round":4,"draft_timeout_ms":5000,"simulated_draft_latency_ms":200}' \
  > /tmp/demo_resp_a.json &
A_PID=$!
sleep 0.3

echo '--- B: no slot left -> quota_exhausted, one greedy token per round ---'
curl -s -X POST "$BASE/v1/speculative-decode" \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":16,"max_positions_per_round":4,"draft_timeout_ms":1000}' \
  | python3 -c "$show"

wait $A_PID
echo '--- A finished (drafted normally while holding the slot) ---'
python3 -c "$show" < /tmp/demo_resp_a.json

echo '--- C: slot recovered -> drafting works again ---'
curl -s -X POST "$BASE/v1/speculative-decode" \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":16,"max_positions_per_round":4,"draft_timeout_ms":1000}' \
  | python3 -c "$show"
