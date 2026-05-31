# Plan: Local NVFP4 quantization of Qwen3.6-27B

Goal: produce a `compressed-tensors` NVFP4 quant of `Qwen/Qwen3.6-27B` that we
control end-to-end (provenance, recipe, calibration) and that drops into the
existing `bin/docker-vllm-*.sh` serving pattern (`--quantization compressed-tensors`).
We do this because **no first-party (RedHatAI / NVIDIA) NVFP4 of Qwen3.6-27B
exists** — only unvetted community uploads — and `llm-compressor` is the same
tool/format RedHatAI uses for the 35B-A3B we already run.

## What the base model actually is (drives the whole recipe)

`Qwen/Qwen3.6-27B` is **not** a vanilla transformer. Confirmed from the model card:

- **Dense 27B**, BF16, ~28 GB on disk. (Fits the GB10's 128 GB easily for the
  quant run — this is the convenient half.)
- **Hybrid attention**: `16 × (3 × Gated DeltaNet → FFN) → (Gated Attention → FFN)`.
  Gated DeltaNet = **linear attention** (Qwen3-Next family). These layers must be
  **excluded** from quantization (`re:.*linear_attn.*`).
- **Multimodal** (vision tower / `Image-Text-to-Text`). The visual encoder must be
  **excluded** (`re:.*visual.*`).
- **MTP head** (multi-token prediction). MTP tensors are **not** loaded by the
  generation class and must be **copied through** post-quant.
- Native context **262K** (YaRN-extensible to ~1M).
- `model_type` ≈ `qwen3_5`; loader class **`Qwen3_5ForConditionalGeneration`**.

Implication: this is exactly the case the official llm-compressor
**Qwen3.5 NVFP4 VL example** covers — we follow that, not a generic recipe.

## Key decision: NVFP4A16 (weight-only) vs NVFP4 (W4A4)

| | NVFP4A16 (recommended first) | NVFP4 (W4A4) |
|---|---|---|
| What's 4-bit | weights only; activations bf16 | weights **and** activations |
| Calibration | **data-free** (none) | needs a calibration dataset |
| Matches official VL example | ✅ yes | ✅ (text qwen3_next example) |
| Matches RedHatAI 35B-A3B we run | no (that's W4A4) | ✅ yes |
| GB10 benefit | captures the **bandwidth/memory** win (weights are what we read per token — GB10 is bandwidth-bound) | adds FP4 **compute** speedup on top |
| Risk | low — no calibration, official recipe | higher — activation quant of a hybrid+VL model is the fiddly part |

**Recommendation:** ship **NVFP4A16 first** (data-free, official VL recipe,
lowest risk, drop-in). It already gets the dominant GB10 win. Treat **NVFP4 W4A4
as a follow-up** only if A16 accuracy is good and we want max throughput — and
gate it on a measured accuracy comparison, not assumption.

## Recipe (NVFP4A16, from the Qwen3.5 VL example)

```python
from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
# MTP passthrough helper, per the RedHatAI 35B-A3B creation script:
#   save_mtp_tensors_to_checkpoint(source_model=MODEL_ID, dest_dir=SAVE_DIR)

MODEL_ID = "Qwen/Qwen3.6-27B"
SAVE_DIR = "Qwen3.6-27B-Local-NVFP4"

model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype="auto")
processor = AutoProcessor.from_pretrained(MODEL_ID)

recipe = QuantizationModifier(
    targets="Linear",
    scheme="NVFP4A16",          # weight-only; data-free
    ignore=[
        "lm_head",
        "re:.*visual.*",        # vision tower stays bf16
        "re:.*linear_attn.*",   # Gated DeltaNet (linear attention) stays bf16
    ],
)

oneshot(model=model, recipe=recipe)   # no dataset for A16

model.save_pretrained(SAVE_DIR)       # compressed-tensors
processor.save_pretrained(SAVE_DIR)
# then copy MTP tensors the generation class didn't load:
save_mtp_tensors_to_checkpoint(source_model=MODEL_ID, dest_dir=SAVE_DIR)
```

For the **W4A4 follow-up**: `scheme="NVFP4"`, plus a calibration set
(`HuggingFaceH4/ultrachat_200k`, ~512 samples, `max_seq_length=2048`) passed to
`oneshot(dataset=..., num_calibration_samples=..., max_seq_length=...)`.
(`moe_calibrate_all_experts` from the qwen3_next example is **MoE-only** — N/A
here, the 27B is dense. Likewise the `mlp.gate` ignores are MoE-only — omit.)

## Environment / prerequisites

- New standalone uv project in this dir (mirror `src/benchmarks` layout):
  `pyproject.toml`, `uv.lock`, `.python-version`, `.venv`.
- Deps: a **recent** `llm-compressor` (the qwen3.5 / `Qwen3_5ForConditionalGeneration`
  examples landed in ≥0.8.x — pin latest), matching `transformers`, `torch`,
  `datasets` (only if doing W4A4), `compressed-tensors`.
- `HF_TOKEN` in repo-root `.env` (already used by the serving scripts); base
  model is gated → ensure access.
- Disk: ~28 GB base + ~16–18 GB output. Pre-download base via `uvx hf download`.
- Compute: data-free A16 is light (a forward pass over layers); W4A4 calibration
  is the slow part on the GB10 — budget time accordingly.

## Verification (success criteria — loop until met)

1. **Loads + serves**: clone `bin/docker-vllm-RedHatAI-Qwen3.6-35B-A3B-NVFP4.sh`
   to a `...-27B-Local-NVFP4.sh`, point at the local `SAVE_DIR`, keep
   `--quantization compressed-tensors`. Adjust parsers/flags for the 27B (it's
   dense, multimodal, MTP). Confirm clean boot in `docker logs`.
2. **Sanity**: a couple of chat completions return coherent output.
3. **Throughput**: `src/benchmarks/guidellm-run.sh` → lands in
   `data/Qwen3.6-27B-Local-NVFP4/`. Compare tok/s to the 35B-A3B baseline.
4. **Accuracy / recovery**: `src/benchmarks/lm-eval-a35.sh` (mmlu is the
   trustworthy number; treat gsm8k as a floor per its caveat). Compare the quant
   vs the BF16 base if we can fit/serve the base for a reference run — this is
   the actual "did quantization hold up" check, and the honest version of the
   recovery question that started this thread.

## Serving notes / gotchas to carry over

- **Spec-decode flag.** Use the official vLLM Qwen3.5/3.6 recipe form
  `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`
  (`num_speculative_tokens` 1–5). The 27B card's older
  `--speculative-algo NEXTN --speculative-num-steps 3` is superseded by this on
  current vLLM. Optional for first boot.
- **DeltaNet cudagraph gotcha:** the recipe warns of *"cuda graph capture size is
  larger than mamba cache size"* (vLLM manages the GDN recurrent state via its
  mamba cache). Fix by lowering `--max-cudagraph-capture-size` from its default 512.
- Keep the **ignore-list parity** between quant recipe and reality: visual tower
  and linear_attn stay bf16, so don't pass flags that assume a fully-quantized
  model.
- Drop `--moe-backend flashinfer_cutlass` — it's **MoE-specific** and the 27B is
  **dense**.
- `--language-model-only` is **endorsed by the official recipe** for text-only
  serving (skips the vision tower) — lower boot-risk than I'd feared; use it for
  benchmarking.

## Open questions / risks

- ~~Does our pinned **vLLM 0.22.0** support the `qwen3_5` Gated DeltaNet + NVFP4
  path?~~ **RESOLVED: yes (high confidence).** Qwen3-Next GDN landed in vLLM
  v0.10.2 (Sep 2025); 0.22.0's release notes ship Qwen3.5/3.6-specific GDN fixes
  (`GatedDeltaNet Marlin TP≥2 fix`, `GDN output-projection flatten`,
  `runai-streamer for Qwen3.5/MTP/Qwen3-VL`). Crucially, our recipe **ignores
  `linear_attn`**, so GDN runs in **bf16** — sidestepping the quantized-GDN
  Marlin/TP≥2 concern entirely (we're bf16 GDN at TP=1). Still **verify at first
  boot** — the NVFP4-compressed-tensors + bf16-GDN combo isn't proven until it runs.
- Will weight-only **A16** give enough speedup to be worth it over just running
  an existing first-party model, or do we need **W4A4** (and its calibration
  risk) to matter? Answer empirically in step 3.
- MTP passthrough: confirm `save_mtp_tensors_to_checkpoint` (or equivalent) is
  available in the llm-compressor version we pin.

## Step checklist

- [ ] Scaffold uv project (`uv init`-style) + pin deps (llm-compressor latest, transformers, torch, compressed-tensors).
- [ ] `hf download Qwen/Qwen3.6-27B` (verify gated access).
- [ ] Write `quantize.py` (NVFP4A16 recipe above + MTP passthrough).
- [ ] Run quant; confirm `SAVE_DIR` has compressed-tensors weights + processor + MTP tensors.
- [ ] Write `bin/docker-vllm-...-27B-Local-NVFP4.sh`; confirm boot on vLLM 0.22.0 (or bump image).
- [ ] Smoke test; then `guidellm-run.sh` + `lm-eval-a35.sh` into `data/Qwen3.6-27B-Local-NVFP4/`.
- [ ] Decide A16-vs-W4A4 based on measured speed + accuracy.
