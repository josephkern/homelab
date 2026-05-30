#!/usr/bin/env bash
set -euo pipefail

# General-purpose guidellm throughput/latency runner for any model served on the
# local OpenAI-compatible endpoint. The workload shape is fully overridable via
# env vars, so the same script benchmarks chat-shaped, coder-shaped, or
# reasoning-shaped traffic — only the numbers change.
#
#   TARGET       backend URL                        (default http://localhost:8000)
#   PROMPT       mean prompt tokens                 (default 512)
#   OUTPUT       mean output tokens                 (default 256)
#   CONCURRENCY  comma-separated concurrency levels (default 1,4,8,16,32)
#   MAX_SECONDS  max seconds per level              (default 180)
#
# Shapes used so far:
#   chat:  PROMPT=512  OUTPUT=256   (general models)
#   coder: PROMPT=4096 OUTPUT=1024  (large code context, long generated code)
#
# Uses the `concurrent` profile (one stage per concurrency level) rather than
# the auto `sweep` profile. `sweep` ramps in-flight requests toward 512, which
# never drains within a stage for non-trivial outputs — every request gets
# cancelled at the time limit and the throughput numbers collapse to zero.
# Capping concurrency per stage lets requests actually complete. MAX_SECONDS
# must stay high (~180s) so each stage completes enough requests for stable
# stats; a single request can take tens of seconds at low concurrency, longer
# under load, and short windows finish too few to be meaningful.

cd "$(dirname "$(readlink -f "$0")")"

TARGET=${TARGET:-http://localhost:8000}
PROMPT=${PROMPT:-512}
OUTPUT=${OUTPUT:-256}
CONCURRENCY=${CONCURRENCY:-1,4,8,16,32}
# NB: not SECONDS — that is a reserved bash variable (shell uptime).
MAX_SECONDS=${MAX_SECONDS:-180}

# Synthetic shape spread around the means so each level mixes request sizes the
# way real traffic does.
data="prompt_tokens=${PROMPT},prompt_tokens_stdev=$((PROMPT/4)),prompt_tokens_min=512,prompt_tokens_max=$((PROMPT*2)),"
data+="output_tokens=${OUTPUT},output_tokens_stdev=$((OUTPUT/4)),output_tokens_min=64,output_tokens_max=$((OUTPUT*2))"

guidellm benchmark run \
  --target "$TARGET" \
  --profile concurrent \
  --rate "$CONCURRENCY" \
  --data "$data" \
  --max-seconds "$MAX_SECONDS"

# Organize outputs into data/<org>/<model>/<profile>_p<prompt>-o<output>_<UTC timestamp>.{json,csv}
model=$(jq -r '.benchmarks[0].config.backend.model' benchmarks.json)
profile=$(jq -r '.args.profile // "benchmark"' benchmarks.json)
ts=$(jq -r '.benchmarks[0].start_time | gmtime | strftime("%Y%m%d-%H%M%S")' benchmarks.json)
spec=$(jq -r '(.args.data // []) | join(" ")' benchmarks.json)

prompt=$(grep -oP 'prompt_tokens=\K[0-9]+' <<<"$spec" | head -1 \
  || jq -r '.benchmarks[0].metrics.prompt_token_count.successful.mean | round' benchmarks.json)
output=$(grep -oP 'output_tokens=\K[0-9]+' <<<"$spec" | head -1 \
  || jq -r '.benchmarks[0].metrics.output_token_count.successful.mean | round' benchmarks.json)

dest="data/$model"
base="${profile}_p${prompt}-o${output}_${ts}"
mkdir -p "$dest"
mv benchmarks.json "$dest/$base.json"
mv benchmarks.csv  "$dest/$base.csv"
echo "Moved benchmarks -> $dest/$base.{json,csv}"
