# Benchmarks

Benchmark & evaluate LLMs on local hardware.

## Tools & Workflow

- `guidellm` — benchmark & evaluate LLMs
- `lm-evaluation-harness` — accuracy evaluations

### Red Hat AI Ecosystem

- `vLLM` — model serving (already in use)
- `LLM Compressor` — quantization & sparsity
- `InstructLab` — fine-tuning with your data
- `GuideLLM` — benchmarking & evaluation (this tool)
- `Speculators` — speculative decoding

## Learning Path

A natural progression through the Red Hat AI toolchain:

1. **LLM Compressor** — Quantize a 7B from FP16 to NVFP4. Learn the compression pipeline.
2. **InstructLab** — Fine-tune that model on your data. Learn the fine-tuning loop.
3. **GuideLLM** — Benchmark the fine-tuned model. Learn evaluation.
4. **vLLM** — Serve it. Learn deployment.

This covers the full cycle: quantify → fine-tune → benchmark → serve.

## Tasks

### Accuracy

- `gsm8k` — Grade-school math word problems
- `mmlu` — General knowledge

### Throughput

- `benchmark_throughput` — tokens/sec, latency
