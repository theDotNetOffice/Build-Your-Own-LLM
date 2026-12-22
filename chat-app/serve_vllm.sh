#!/usr/bin/env bash
# Ep 16: serve our model with vLLM: Qwen3-4B-Instruct-2507 + our LoRA adapter from Ep 13.
#
# vLLM is a separate server made for one job: generating tokens fast for many users at once.
#   - continuous batching: new chats join the batch at every step, nobody waits for a whole answer
#   - PagedAttention: the KV cache is kept in small pages, so little GPU memory is wasted
#   - LoRA adapters are applied on top of the base model, so one server can serve several adapters
# Our FastAPI app (LLM_ENGINE=vllm) sits in front of it and keeps OUR keys, limits and system prompt.
#
# Needs: Linux, an NVIDIA GPU with 16 GB or more, and vLLM in its OWN environment
# (vLLM pins its own versions of torch, transformers and fastapi):
#     python -m venv vllm-env && vllm-env/bin/pip install vllm==0.35.0
# Run:
#     LLM_VLLM_API_KEY=<a long random key> ADAPTER_DIR=../projects/dotnet-office-ai/adapters/v2 ./serve_vllm.sh
set -euo pipefail

: "${LLM_VLLM_API_KEY:?Set LLM_VLLM_API_KEY: the key our API uses to talk to vLLM (never given to users)}"
MODEL="${LLM_BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
ADAPTER_DIR="${ADAPTER_DIR:-$(dirname "$0")/../projects/dotnet-office-ai/adapters/v2}"
VLLM="${VLLM_BIN:-vllm}"

if [ ! -f "$ADAPTER_DIR/adapter_config.json" ]; then
  echo "No adapter in $ADAPTER_DIR (adapter_config.json is missing). Train one in Ep 13 or set ADAPTER_DIR." >&2
  exit 1
fi

# --dtype half              16-bit numbers. A T4 has no bf16, so half (fp16) works on every GPU.
# --max-model-len 2048      the longest chat (prompt + answer); a shorter limit leaves more memory for the KV cache
# --gpu-memory-utilization  the share of GPU memory vLLM may take: weights first, the rest becomes KV cache pages
# --max-num-seqs            the most chats answered in one batch
# --enable-lora ...         our adapter, served under the name "dotnet-office" (rank 16 in Ep 13)
# VLLM_EXTRA_ARGS           anything else, for example --enforce-eager on a small GPU
# shellcheck disable=SC2086
exec "$VLLM" serve "$MODEL" \
  --host "${VLLM_HOST:-127.0.0.1}" --port "${VLLM_PORT:-8001}" \
  --dtype "${VLLM_DTYPE:-half}" \
  --max-model-len "${VLLM_MAX_MODEL_LEN:-2048}" \
  --gpu-memory-utilization "${VLLM_GPU_MEMORY:-0.90}" \
  --max-num-seqs "${VLLM_MAX_SEQS:-16}" \
  --enable-lora --max-lora-rank "${VLLM_MAX_LORA_RANK:-16}" \
  --lora-modules "dotnet-office=$ADAPTER_DIR" \
  --api-key "$LLM_VLLM_API_KEY" ${VLLM_EXTRA_ARGS:-}
