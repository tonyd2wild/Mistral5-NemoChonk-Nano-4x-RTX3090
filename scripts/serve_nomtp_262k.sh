#!/usr/bin/env bash
# NemoChonk Nano on 4x RTX 3090, TP4: CUDA graphs, no MTP, full 262,144 context.
# KV pool 318,045 tokens (1.21x of one 262K request). About 107 tok/s single stream
# (measured at 131K; this 262K launch was verified to start, not benchmarked).
# All four GPUs must be free.
set -euo pipefail

# ---- settings (override in the environment) ----
NEMO_HOME=${NEMO_HOME:-$HOME/nemochonk}
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}
GPUS=${GPUS:-0,1,2,3}
PORT=${PORT:-8000}
MAXLEN=${MAXLEN:-262144}        # 131072 reproduces the benchmarked no-MTP run (KV pool 316,204)
# -------------------------------------------------

export VLLM_CACHE_ROOT=$NEMO_HOME/cache
export TRITON_CACHE_DIR=$NEMO_HOME/cache/triton
export CUDA_VISIBLE_DEVICES=$GPUS
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256
exec "$NEMO_HOME/venv/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name nemochonk-nano \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --dtype bfloat16 --quantization mistral_bf16_mxfp4_mxfp8_routed_experts --kv-cache-dtype bfloat16 \
  --tensor-parallel-size 4 --max-model-len "$MAXLEN" --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.96 \
  --attention-config '{"sparse_mla_prefill_workspace_factor": 2}' \
  --override-generation-config '{"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}' \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --host 0.0.0.0 --port "$PORT" \
  "$@"
