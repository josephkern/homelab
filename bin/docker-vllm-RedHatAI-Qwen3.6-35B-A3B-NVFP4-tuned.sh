#!/usr/bin/bash
#
# A/B "B" variant of docker-vllm-RedHatAI-Qwen3.6-35B-A3B-NVFP4.sh.
# Same model + same pinned image; bundles the throughput-tuning changes derived
# from the DGX Spark vLLM recipe so it can be benchmarked head-to-head against
# the known-good baseline ("A"). Run ONE AT A TIME on port 8000:
#
#   docker stop VLLM22-QWEN36-35B-A3B-NVFP4 && docker rm $_   # stop A
#   ./docker-vllm-RedHatAI-Qwen3.6-35B-A3B-NVFP4-tuned.sh     # start B
#   docker logs -f VLLM22-QWEN36-35B-A3B-NVFP4-TUNED          # CONFIRM it booted
#   (cd ../src/benchmarks && ./guidellm-run.sh)               # sweep -> data/<-tuned>/
#
# --served-model-name carries a "-tuned" suffix so guidellm-run.sh files results
# under data/RedHatAI/Qwen3.6-35B-A3B-NVFP4-tuned/ — separate from baseline A.
#
# Differences vs baseline A:
#   --max-num-batched-tokens 16384  (was 4096; the "Mamba block_size" reason was
#                                    a misdiagnosis — card says Qwen3_5_moe,
#                                    standard-attention MoE, no SSM/Mamba)
#   --enable-chunked-prefill         overlap prefill/decode; lets prompts longer
#                                    than the batched-token budget prefill
#   --gpu-memory-utilization 0.82   (was 0.60) bigger KV pool -> more concurrency
#   --max-num-seqs 32                bound in-flight seqs to the KV pool
#   --speculative-config mtp,n=1     use the checkpoint's MTP head for decode
#   (removed) --async-scheduling     incompatible with MTP speculative decoding
#
# MAX_MODEL_LEN is held at A's 262144 so context is NOT a variable here. Test the
# context/concurrency tradeoff separately by lowering it (131072 / 65536).
#
# BOOT RISK on 0.22.0: --speculative-config is the flag most likely to need
# tweaking (method name / interaction with chunked-prefill). If the container
# exits on boot, check `docker logs`; as a fallback, comment out the
# --speculative-config line to isolate the prefill+memory wins from MTP.

source ../.env
export VLLM_IMAGE="vllm/vllm-openai@sha256:0fec7ec5f3e6bc168e54899935fb0557da908a4832a1dbc88e2debcf2f889416"  # v0.22.0
export MODEL_DIR=RedHatAI/Qwen3.6-35B-A3B-NVFP4
export SERVED_NAME=RedHatAI/Qwen3.6-35B-A3B-NVFP4-tuned
export CONTAINER_NAME=VLLM22-QWEN36-35B-A3B-NVFP4-TUNED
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
		--served-model-name "${SERVED_NAME}" \
		--quantization compressed-tensors \
		--tensor-parallel-size 1 \
		--max-model-len "${MAX_MODEL_LEN}" \
		--max-num-batched-tokens 16384 \
		--enable-chunked-prefill \
		--gpu-memory-utilization 0.82 \
		--max-num-seqs 32 \
		--kv-cache-dtype fp8_e4m3 \
		--moe-backend flashinfer_cutlass \
		--speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
		--enable-prefix-caching \
		--enable-auto-tool-choice \
		--tool-call-parser qwen3_coder \
		--reasoning-parser qwen3
