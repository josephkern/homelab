#!/usr/bin/env bash
set -euo pipefail

# Accuracy evals for a general / reasoning model, run against the local
# OpenAI-compatible endpoint via lm-evaluation-harness. Defaults to the
# README's accuracy benchmarks; override via env vars below.
#
#   TARGET   backend base URL            (default http://localhost:8000)
#   MODEL    model id served at TARGET   (default first model reported by /v1/models)
#   TASKS    comma-separated lm-eval tasks (default gsm8k,mmlu)
#   CONC     concurrent requests         (default 16)
#   GEN_TOKS max generation tokens        (default 1024)
#   LIMIT    per-task sample cap         (default unset = full task)
#
# gsm8k is generative (grade-school math); mmlu is 57-subject multiple-choice
# scored by loglikelihood. Both go through /v1/completions, so the chat template
# and reasoning parser are bypassed and the model is scored as a raw few-shot
# completion. Neither task executes generated code, so the unsafe-code-exec
# flags from the coder eval are intentionally absent. NB: full mmlu is ~14k
# items and slow — set LIMIT while iterating on serving config.
#
# GEN_TOKS defaults to 1024 (not lm-eval's stock 256): this is a reasoning model
# whose chain-of-thought on gsm8k runs past 256 tokens, so the stock budget
# truncates it before the "#### <answer>" line and the score collapses. A higher
# budget roughly doubles the measured score. CAVEAT: even untruncated, standard
# 5-shot gsm8k still under-measures a reasoning model because it drifts from the
# terse few-shot answer format; treat gsm8k here as a floor, not its true
# capability. (max_gen_toks only affects generative tasks; mmlu ignores it.)

cd "$(dirname "$(readlink -f "$0")")"

TARGET=${TARGET:-http://localhost:8000}
TASKS=${TASKS:-gsm8k,mmlu}
CONC=${CONC:-16}
GEN_TOKS=${GEN_TOKS:-1024}
MODEL=${MODEL:-$(curl -sf "$TARGET/v1/models" | jq -r '.data[0].id')}

[ -n "$MODEL" ] || { echo "Could not determine MODEL from $TARGET/v1/models" >&2; exit 1; }

limit_arg=()
[ -n "${LIMIT:-}" ] && limit_arg=(--limit "$LIMIT")

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# A client-side tokenizer is required for mmlu's loglikelihood scoring (it
# computes context vs continuation lengths locally); the served model name is
# also the HF repo id, so it resolves from the local HF cache. Generative tasks
# (gsm8k) don't use it. Requests still go as text (tokenized_requests=False).
lm_eval \
  --model local-completions \
  --model_args "base_url=${TARGET}/v1/completions,model=${MODEL},num_concurrent=${CONC},tokenized_requests=False,tokenizer=${MODEL},tokenizer_backend=huggingface,max_length=8192" \
  --tasks "$TASKS" \
  --gen_kwargs "max_gen_toks=${GEN_TOKS}" \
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
