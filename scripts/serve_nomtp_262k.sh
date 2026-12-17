#!/usr/bin/env bash
# NemoChonk Nano on 4x RTX 3090, TP4: optimized no-MTP variant at full 262,144 context.
# Same stack as scripts/serve.sh (W8A16 Marlin trunk, INT8 KV/indexer, NVLink/PHB all-reduce,
# trimmed CUDA graphs) without MTP speculative decoding (e.g. for pure non-MTP temp 1.0).
# All four GPUs must be free.
set -euo pipefail

# ---- settings (override in the environment) ----
NEMO_HOME=${NEMO_HOME:-$HOME/nemochonk}
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}
GPUS=${GPUS:-0,1,2,3}
PORT=${PORT:-8000}
MAXLEN=${MAXLEN:-262144}
# -------------------------------------------------

export VLLM_CACHE_ROOT=$NEMO_HOME/cache
export TRITON_CACHE_DIR=$NEMO_HOME/cache/triton
export CUDA_VISIBLE_DEVICES=$GPUS
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256
export VLLM_NVLINK_PHB_ALLREDUCE=1
exec "$NEMO_HOME/venv/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name nemochonk-nano \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --dtype bfloat16 --quantization mistral_w8a16_mxfp4_routed_experts --kv-cache-dtype fp8_ds_mla \
  --tensor-parallel-size 4 --max-model-len "$MAXLEN" --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.99 \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]}' \
  --attention-config '{"sparse_mla_prefill_workspace_factor": 2}' \
  --override-generation-config '{"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}' \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --host 0.0.0.0 --port "$PORT" \
  "$@"
