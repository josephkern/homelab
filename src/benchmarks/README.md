# Benchmarks

Serve quantized LLMs on local hardware (NVIDIA GB10, Grace-Blackwell sm_121)
and benchmark them for **throughput** and **accuracy**. Built around vLLM
serving NVFP4 models from the RedHatAI ecosystem.

## Workflow

1. **Serve** a model with vLLM (see `../../bin/docker-vllm-*.sh`). Each script
   pins the vLLM image by digest and exposes the OpenAI-compatible API on
   `http://localhost:8000`.
2. **Benchmark** it with the runners below. Each one auto-organizes its output
   into `data/<org>/<model>/…` so results are keyed to the served model.
3. **Read** the results: every script prints headline numbers; the raw
   JSON/CSV under `data/` holds the full detail.

All runners default to `http://localhost:8000` and are overridable via env vars.

## Runners

### `guidellm-run.sh` — throughput / latency

Sweeps concurrency levels and reports tokens/sec and latency per level.

| Env | Default | Meaning |
|-----|---------|---------|
| `TARGET` | `http://localhost:8000` | backend URL |
| `PROMPT` | `512` | mean prompt tokens |
| `OUTPUT` | `256` | mean output tokens |
| `CONCURRENCY` | `1,4,8,16,32` | concurrency levels (one stage each) |
| `MAX_SECONDS` | `180` | seconds per level |

```bash
./guidellm-run.sh                          # chat shape (512/256)
PROMPT=4096 OUTPUT=1024 ./guidellm-run.sh   # coder shape (long context + output)
```

Uses guidellm's `concurrent` profile, **not** the auto `sweep` profile: `sweep`
ramps in-flight requests toward 512, which never drain within a stage for
non-trivial outputs — requests get cancelled at the time limit and throughput
collapses to zero. Capping concurrency per stage lets requests complete.
Output → `data/<org>/<model>/concurrent_p<P>-o<O>_<UTC>.{json,csv}`.

### `lm-eval-a35.sh` — accuracy (general / reasoning models)

Runs `gsm8k` (grade-school math, generative) + `mmlu` (57-subject
multiple-choice, loglikelihood) via lm-evaluation-harness.

| Env | Default | Meaning |
|-----|---------|---------|
| `TASKS` | `gsm8k,mmlu` | comma-separated lm-eval tasks |
| `MODEL` | first id from `/v1/models` | model id served at `TARGET` |
| `CONC` | `16` | concurrent requests |
| `GEN_TOKS` | `1024` | max generation tokens (generative tasks) |
| `LIMIT` | unset (full task) | per-task sample cap |

```bash
LIMIT=20 ./lm-eval-a35.sh    # quick smoke pass
./lm-eval-a35.sh             # full run (mmlu is ~14k items, slow)
```

Both tasks go through `/v1/completions`, so the chat template and reasoning
parser are bypassed (raw few-shot completion). A client-side tokenizer
(`tokenizer=${MODEL}`, resolved from the HF cache) is required for mmlu's
loglikelihood scoring. Output → `data/<org>/<model>/eval_<tasks>_<UTC>.json`.

> **Caveat — gsm8k on reasoning models.** `GEN_TOKS` defaults to 1024 instead
> of lm-eval's stock 256 because this model's chain-of-thought overruns 256
> tokens and gets truncated before the `#### <answer>` line, collapsing the
> score. Raising the budget roughly doubles it. Even so, 5-shot gsm8k
> under-measures a reasoning model (it drifts from the terse few-shot answer
> format), so treat the gsm8k number as a **floor**, not its true capability.
> `mmlu` (loglikelihood) is unaffected and is the more trustworthy number here.

### `lm-eval-coder.sh` — accuracy (code models)

Runs `humaneval` + `mbpp` (pass@1). These **execute model-generated code
locally** (`HF_ALLOW_CODE_EVAL=1`, `--confirm_run_unsafe_code`) — only run
against models/endpoints you trust. Same env knobs as above
(`TASKS` defaults to `humaneval,mbpp`).

## Data layout

```
data/<org>/<model>/
  concurrent_p<P>-o<O>_<UTC>.{json,csv}   # throughput (guidellm-run.sh)
  eval_<tasks>_<UTC>.json                 # accuracy (lm-eval-*.sh)
```

Keying by `<org>/<model>` keeps runs for different models — e.g. a BF16
baseline vs its NVFP4 quant — side by side for comparison.

---

## Background — Red Hat AI ecosystem

The harness above is the benchmarking slice of the wider Red Hat AI toolchain.
The rest is roadmap, not yet wired up here:

- `vLLM` — model serving (in use)
- `GuideLLM` — benchmarking & evaluation (in use, via `guidellm-run.sh`)
- `LLM Compressor` — quantization & sparsity
- `InstructLab` — fine-tuning with your data
- `Speculators` — speculative decoding

A natural progression through the full toolchain: **quantize → fine-tune →
benchmark → serve** — quantize a model with LLM Compressor, fine-tune it with
InstructLab, benchmark it here, serve it with vLLM.
