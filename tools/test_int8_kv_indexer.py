import torch
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_fp8_cache import FP8_ROW_BYTES, write_fp8_rows
from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
    triton_sparse_mqa_fwd,
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fp8_gather_bf16,
)
from vllm.model_executor.layers.sparse_attn_indexer_sm8x import (
    bf16_index_k_cache_write,
    int8_index_k_cache_write,
    bf16_index_k_gather,
    int8_index_k_gather,
    bf16_mqa_logits,
    bf16_paged_mqa_logits,
    int8_paged_mqa_logits,
)

dev = torch.device("cuda:0")
torch.manual_seed(42)

# 1. Sparse MQA INT8 KV test
num_pages, page_size = 8, 64
S = num_pages * page_size
k = torch.randn(S, 256, dtype=torch.bfloat16, device=dev)
v = torch.randn(S, 256, dtype=torch.bfloat16, device=dev)
slot_mapping = torch.arange(S, dtype=torch.int64, device=dev)

bf16_kv = torch.cat([k, v], dim=-1).view(S, 1, 512).contiguous()
int8_cache = torch.empty((num_pages, page_size, FP8_ROW_BYTES), dtype=torch.uint8, device=dev)
write_fp8_rows(k, v, int8_cache, slot_mapping, scale_floor=1e-6)
int8_kv = int8_cache.view(S, 1, FP8_ROW_BYTES)

q = torch.randn(4, 16, 256, dtype=torch.bfloat16, device=dev)
indices = torch.randint(0, S, (4, 1, 256), dtype=torch.int32, device=dev)
topk_len = torch.tensor([256, 200, 128, 64], dtype=torch.int32, device=dev)

out_bf16, _, _ = triton_sparse_mqa_fwd(q, bf16_kv, indices, sm_scale=256**-0.5, topk_length=topk_len)
out_int8, _, _ = triton_sparse_mqa_fp8_fwd(q, int8_kv, indices, sm_scale=256**-0.5, topk_length=topk_len)
mqa_err = (out_bf16 - out_int8).abs().max().item()
mqa_rel = ((out_bf16 - out_int8).float().norm() / out_bf16.float().norm()).item()

rows = torch.arange(S, dtype=torch.int32, device=dev)
gathered = triton_sparse_mqa_fp8_gather_bf16(int8_kv, rows)
gather_err = (gathered - bf16_kv).abs().max().item()
print(f"Sparse MQA INT8 vs BF16: max_err={mqa_err:.5f}, rel_l2={mqa_rel:.5f}, gather_max_err={gather_err:.5f}")
assert mqa_rel < 0.02 and gather_err < 0.05

# 2. Indexer INT8 K-cache test
D = 128
idx_k = torch.randn(S, D, dtype=torch.bfloat16, device=dev)
idx_q = torch.randn(4, 4, D, dtype=torch.bfloat16, device=dev)
idx_w = torch.randn(4, 4, dtype=torch.float32, device=dev)

idx_bf16_cache = torch.empty((num_pages, page_size, D), dtype=torch.bfloat16, device=dev)
idx_int8_cache = torch.empty((num_pages, page_size, D + 4), dtype=torch.uint8, device=dev)
bf16_index_k_cache_write(idx_k, idx_bf16_cache, slot_mapping)
int8_index_k_cache_write(idx_k, idx_int8_cache, slot_mapping)

# Gather test
bt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0)
cu = torch.tensor([0, S], dtype=torch.int32, device=dev)
g_bf16 = torch.empty((S, D), dtype=torch.bfloat16, device=dev)
g_int8 = torch.empty((S, D), dtype=torch.bfloat16, device=dev)
bf16_index_k_gather(idx_bf16_cache, g_bf16, bt, cu, 1, S)
int8_index_k_gather(idx_int8_cache, g_int8, bt, cu, 1, S)
idx_gather_err = (g_bf16 - g_int8).abs().max().item()

# Paged decode logits test
bt_dec = bt.repeat(4, 1)
row_ends = torch.tensor([S, 400, 250, 100], dtype=torch.int32, device=dev)
l_bf16 = bf16_paged_mqa_logits(idx_q, idx_w, idx_bf16_cache, bt_dec, row_ends, S, 82)
l_int8 = int8_paged_mqa_logits(idx_q, idx_w, idx_int8_cache, bt_dec, row_ends, S, 82)
mask = torch.arange(S, device=dev)[None, :] < row_ends[:, None]
diff = (l_bf16[mask] - l_int8[mask]).abs()
topk_b = l_bf16[0].topk(64).indices.tolist()
topk_i = l_int8[0].topk(64).indices.tolist()
overlap = len(set(topk_b) & set(topk_i))
print(f"Indexer INT8 vs BF16: gather_max_err={idx_gather_err:.5f}, logits_max_err={diff.max().item():.4f}, logits_mean_err={diff.mean().item():.4f}, top64_overlap={overlap}/64")
assert idx_gather_err < 0.05 and overlap >= 62
print("ALL INT8 KV + INDEXER TESTS PASSED!")
