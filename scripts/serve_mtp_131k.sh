#!/usr/bin/env bash
# LEGACY BASELINE (superseded by scripts/serve.sh). Keeps BF16 trunk + BF16 KV at 131,072 context.
# For the default 262K + MTP 3 config (205-208 tok/s, 969,895 KV tokens), use ./scripts/serve.sh.
# All four GPUs must be free.
#
#   ./scripts/serve_mtp_131k.sh                      # foreground
#   setsid nohup ./scripts/serve_mtp_131k.sh > ~/nemochonk/logs/serve.log 2>&1 < /dev/null &
#   ./scripts/stop.sh
set -euo pipefail

# ---- settings (override in the environment) ----
NEMO_HOME=${NEMO_HOME:-$HOME/nemochonk}                                  # from install.sh
MODEL_DIR=${MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview}      # the downloaded weights
GPUS=${GPUS:-0,1,2,3}
PORT=${PORT:-8000}
# -------------------------------------------------

export VLLM_CACHE_ROOT=$NEMO_HOME/cache             # keep vLLM / Triton caches out of ~/.cache
export TRITON_CACHE_DIR=$NEMO_HOME/cache/triton
export CUDA_VISIBLE_DEVICES=$GPUS
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256        # trims 256 MiB off the profiling peak
exec "$NEMO_HOME/venv/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name nemochonk-nano \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --dtype bfloat16 --quantization mistral_bf16_mxfp4_mxfp8_routed_experts --kv-cache-dtype bfloat16 \
  --tensor-parallel-size 4 --max-model-len 131072 --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.96 \
  --attention-config '{"sparse_mla_prefill_workspace_factor": 2}' \
  --override-generation-config '{"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}' \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --host 0.0.0.0 --port "$PORT" \
  "$@"
