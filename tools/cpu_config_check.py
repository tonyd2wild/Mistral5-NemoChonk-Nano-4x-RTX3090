"""CPU-only: build the engine config for the planned launch and report what
vLLM resolves (quantization, cache dtype, block size, indexer dtype, MoE
backend inputs). Run with CUDA_VISIBLE_DEVICES=""."""
import json, sys, time, os
t0 = time.time()
from vllm.engine.arg_utils import EngineArgs

MODEL = os.environ.get("MODEL_DIR", os.path.expanduser("~/models/NemoChonk-Nano-95B-A7B-Preview"))
tp = int(sys.argv[1]) if len(sys.argv) > 1 else 4
spec = sys.argv[2] == "mtp" if len(sys.argv) > 2 else False
args = EngineArgs(
    model=MODEL,
    tokenizer_mode="mistral",
    config_format="mistral",
    load_format="mistral",
    quantization="mistral_bf16_mxfp4_mxfp8_routed_experts",
    kv_cache_dtype="bfloat16",
    tensor_parallel_size=tp,
    distributed_executor_backend="mp",
    dtype="bfloat16",
    max_model_len=262144,
    max_num_seqs=16,
    max_num_batched_tokens=8192,
    gpu_memory_utilization=0.92,
    enforce_eager=True,
    speculative_config={"method": "mtp", "num_speculative_tokens": 3} if spec else None,
)
cfg = args.create_engine_config()
mc = cfg.model_config
tc = mc.hf_text_config
print("arch", mc.architectures, "dtype", mc.dtype, "max_model_len", mc.max_model_len)
print("quantization", mc.quantization, type(cfg.quant_config).__name__,
      "min_cap", cfg.quant_config.get_min_capability() if cfg.quant_config else None)
print("cache_dtype", cfg.cache_config.cache_dtype, "block_size", cfg.cache_config.block_size)
for k in ("dsa_fp8_indexer", "index_kv_dtype", "dsa_fp8_kv_cache", "index_topk",
          "index_n_heads", "index_head_dim", "num_attention_heads", "num_key_value_heads",
          "head_dim", "hidden_act", "activation_tanh_clamp_scale", "n_routed_experts",
          "num_experts_per_tok", "moe_intermediate_size", "moe_latent_size",
          "num_residual_streams", "head_dtype", "max_position_embeddings"):
    print(f"  text.{k} =", getattr(tc, k, "<unset>"))
print("compilation mode", cfg.compilation_config.mode, "cudagraph", cfg.compilation_config.cudagraph_mode)
print("splitting_ops has indexer:", "vllm::sparse_attn_indexer" in (cfg.compilation_config.splitting_ops or []))
qc = getattr(mc.hf_config, "quantization_config", None)
print("hf quantization_config", json.dumps(qc)[:400] if qc else None)
if cfg.speculative_config is not None:
    sc = cfg.speculative_config
    print("spec", sc.method, sc.num_speculative_tokens,
          type(sc.draft_model_config.hf_config).__name__,
          "draft dsa_fp8_indexer", getattr(sc.draft_model_config.hf_text_config, "dsa_fp8_indexer", None))
from vllm.models.mistral.mistral_large5.nvidia.indexer import ml5_fp8_indexer, indexer_cache_row
print("ml5_fp8_indexer ->", ml5_fp8_indexer(tc), "cache row", indexer_cache_row(tc))
from vllm.v1.attention.backends.mla.indexer import _use_flattening
print("indexer flattening:", _use_flattening(cfg))
print("done %.1fs" % (time.time() - t0))
