#!/usr/bin/env bash
# DEFAULT / RECOMMENDED. NemoChonk Nano on 4x RTX 3090, TP4 (sm_86):
# W8A16 Marlin trunk + MXFP4 Marlin experts + INT8 KV/indexer cache (fp8_ds_mla) +
# hierarchical NVLink/PHB all-reduce + MTP 3 + trimmed CUDA graphs + Vision ON.
# Full 262,144 context, KV pool 969,895 tokens (3.70x of 262K).
# All four GPUs must be free.
#
#   ./scripts/serve.sh                      # foreground
#   setsid nohup ./scripts/serve.sh > ~/nemochonk/logs/serve.log 2>&1 < /dev/null &
#   ./scripts/stop.sh
set -euo pipefail

# ---- settings (override in the environment) ----
NEMO_HOME=${NEMO_HOME:-$HOME/nemochonk}                                  # from install.sh
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}      # the downloaded weights
GPUS=${GPUS:-0,1,2,3}
PORT=${PORT:-8000}
MAXLEN=${MAXLEN:-262144}
# -------------------------------------------------

export VLLM_CACHE_ROOT=$NEMO_HOME/cache             # keep vLLM / Triton caches out of ~/.cache
export TRITON_CACHE_DIR=$NEMO_HOME/cache/triton
export CUDA_VISIBLE_DEVICES=$GPUS
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256        # trims 256 MiB off the profiling peak
export VLLM_NVLINK_PHB_ALLREDUCE=1                  # hierarchical NVLink + mapped-host TP4 all-reduce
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
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --host 0.0.0.0 --port "$PORT" \
  "$@"
