# RTX 3090 (sm_86) patches

Against Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3` (see `BASE_COMMIT`). Each one applies cleanly to a pristine checkout; `00-all-sm8x.diff` is 01 to 04 together and is what `scripts/install.sh` applies. The DGX Spark patches (separate repo) touch the same lines, so use one set per source tree.

Why they are needed: the fork supports Hopper (sm_90) and Blackwell (sm_100/103) only. Ampere has no FP8 or FP4 tensor cores, and Triton's FP8 E4M3 type needs sm_89 or newer. So on the 3090 the routed experts run as W4A16 through Marlin, the trunk and KV cache stay BF16, and the sparse-attention indexer gets a BF16 path.

| Patch | Lines | What it changes |
|---|---|---|
| `01-sm8x-marlin-mxfp4-experts-clamped-relu2.diff` | +77 -1 | `mxfp4_routed_experts.py`: minimum capability 90 -> 80; on sm_8x the packed MXFP4 routed experts go to the generic `Mxfp4MoEMethod`, whose backend oracle picks Marlin (W4A16, BF16 activations). `fused_moe/activation.py`: adds the experts' tanh soft-clamped ReLU^2 (`CLAMPED_RELU2_NO_MUL`) to `apply_moe_activation`, as a Triton kernel with a torch fallback, rounded the same way as Humming's epilogue. Before this only the Humming backend had that activation. |
| `02-sm8x-sparse-mqa-capability.diff` | +3 -1 | `sparse_mqa.py`: the sparse-MQA attention backend accepts compute capability 8.x and runs its BF16 Triton kernels. |
| `03-sm8x-bf16-dsa-indexer.diff` | +620 -6 | New `model_executor/layers/sparse_attn_indexer_sm8x.py`: a BF16 DSA indexer (Triton K-cache write and gather, prefill logits, paged decode logits, then vLLM's own `_C` top-k). It replaces DeepGEMM's FP8 MQA logits, which are sm_90+ only. Dispatch in `sparse_attn_indexer.py` (DeepGEMM check and warmup skipped on sm_8x); in `v1/attention/backends/mla/indexer.py` no DeepGEMM schedule on sm_8x, MTP decode rows flattened, and the prefill gather budget set to `factor x max_model_len` rows (the default sized it at 2.5 GiB per GPU at 262K; now 128 MiB with factor 2); the Mistral indexer runs non-FP8 on sm_8x with a matching workspace budget. |
| `04-sm8x-bf16-kv-cache-default.diff` | +6 -1 | `models/config.py`: the `fp8_ds_mla` KV-cache default only applies on capability 8.9+, so sm_8x keeps a BF16 cache. |

Everything else the model uses already had a non-Hopper path on sm_86: the fused all-reduce + wide residual and SP residual turn off, the low-latency BF16 decay GEMM and the Cake GDP decode kernel turn off (FLA recurrent instead), and decode top-k picks the "persistent" kernel.

How they were checked before any GPU time (`tools/`): the engine config resolves on CPU for TP4 with and without MTP; the model builds on the meta device as TP rank 0 and the checkpoint headers (60,861 tensors) stream through `load_weights` with no shape errors; the new indexer kernels and the clamped ReLU^2 match torch references under `TRITON_INTERPRET=1` (indexer orchestration: 224/224 tokens equal brute-force top-k); and 114 Triton kernel variants compile for sm_86 with at most 43 KB of shared memory. On the GPUs every patched path ran first time; no further patches were needed.
