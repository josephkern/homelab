#!/usr/bin/env bash
set -euo pipefail

# Accuracy evals for a code model, run against the local OpenAI-compatible
# endpoint via lm-evaluation-harness. Defaults to the canonical code pass@1
# benchmarks; override via env vars below.
#
#   TARGET   backend base URL            (default http://localhost:8000)
#   MODEL    model id served at TARGET   (default first model reported by /v1/models)
#   TASKS    comma-separated lm-eval tasks (default humaneval,mbpp)
#   CONC     concurrent requests         (default 16)
#   LIMIT    per-task sample cap         (default unset = full task)
#
# HumanEval/MBPP execute model-generated code locally, hence HF_ALLOW_CODE_EVAL
# and --confirm_run_unsafe_code. Only run against models/endpoints you trust.

cd "$(dirname "$(readlink -f "$0")")"

TARGET=${TARGET:-http://localhost:8000}
TASKS=${TASKS:-humaneval,mbpp}
CONC=${CONC:-16}
MODEL=${MODEL:-$(curl -sf "$TARGET/v1/models" | jq -r '.data[0].id')}

[ -n "$MODEL" ] || { echo "Could not determine MODEL from $TARGET/v1/models" >&2; exit 1; }

limit_arg=()
[ -n "${LIMIT:-}" ] && limit_arg=(--limit "$LIMIT")

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

HF_ALLOW_CODE_EVAL=1 lm_eval \
  --model local-completions \
  --model_args "base_url=${TARGET}/v1/completions,model=${MODEL},num_concurrent=${CONC},tokenized_requests=False,tokenizer_backend=None,max_length=8192" \
  --tasks "$TASKS" \
  --confirm_run_unsafe_code \
  --output_path "$tmp" \
  "${limit_arg[@]}"

# Organize into data/<org>/<model>/eval_<tasks>_<UTC timestamp>.json
src=$(find "$tmp" -name 'results_*.json' | head -1)
ts=$(date -u +%Y%m%d-%H%M%S)
tasks_slug=${TASKS//,/+}
dest="data/$MODEL"
mkdir -p "$dest"
out="$dest/eval_${tasks_slug}_${ts}.json"
mv "$src" "$out"
echo "Moved eval results -> $out"

# Print the headline scores.
jq -r '.results | to_entries[] | "\(.key): \(.value | to_entries | map(select(.key|test("^(pass@1|acc|exact_match)"))) | map("\(.key)=\(.value)") | join(", "))"' "$out"
