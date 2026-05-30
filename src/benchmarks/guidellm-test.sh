#!/usr/bin/env bash
set -euo pipefail

# Run from the script's own directory so outputs land next to data/.
cd "$(dirname "$(readlink -f "$0")")"

guidellm benchmark \
  --target "http://localhost:8000" \
  --scenario chat \
  --max-seconds 30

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
