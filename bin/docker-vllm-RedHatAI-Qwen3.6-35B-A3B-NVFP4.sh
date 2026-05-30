#!/usr/bin/bash
#
# Serve model with vLLM on NVIDIA GB10 (Grace-Blackwell, sm_121).
# Model can be downloaded prior via: `uvx hf download`
# Model will default download with hf token if not downloaded already.
# See: ~/.cache/huggingface
#

# Upstream vLLM v0.22.0 (CUDA 13.0, torch 2.11+cu130), pinned by digest for reproducibility.
# The release tag is already immutable; the digest makes it byte-exact.
# Blackwell kernels are built sm_120 (forward-compatible to the GB10's sm_121);
# FlashInfer JITs the FP4 MoE path for the device at runtime.
source ../.env
export VLLM_IMAGE="vllm/vllm-openai@sha256:0fec7ec5f3e6bc168e54899935fb0557da908a4832a1dbc88e2debcf2f889416"  # v0.22.0
export MODEL_DIR=RedHatAI/Qwen3.6-35B-A3B-NVFP4
export CONTAINER_NAME=VLLM22-QWEN36-35B-A3B-NVFP4

# 262144 = the model's full native context (256K). Lower it (e.g. 131072/65536) to raise
# the guaranteed concurrency floor; the KV pool size is set by --gpu-memory-utilization below.
export MAX_MODEL_LEN=262144

docker run -d --name "${CONTAINER_NAME}" \
	--gpus all \
	--ipc=host \
	-p 8000:8000 \
	-v ~/.cache/huggingface:/root/.cache/huggingface \
	--env "HF_TOKEN=$HF_TOKEN" \
	-e TOKENIZERS_PARALLELISM=false \
	"${VLLM_IMAGE}" \
		"${MODEL_DIR}" \
		--served-model-name "${MODEL_DIR}" \
		--quantization compressed-tensors \
		--tensor-parallel-size 1 \
		--max-model-len "${MAX_MODEL_LEN}" \
		--max-num-batched-tokens 4096 \
		--gpu-memory-utilization 0.60 \
		--kv-cache-dtype fp8_e4m3 \
		--moe-backend flashinfer_cutlass \
		--async-scheduling \
		--enable-prefix-caching \
		--enable-auto-tool-choice \
		--tool-call-parser qwen3_coder \
		--reasoning-parser qwen3
