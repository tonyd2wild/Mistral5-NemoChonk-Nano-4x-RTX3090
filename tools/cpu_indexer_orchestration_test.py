"""CPU check of the SM8x indexer orchestration (_prefill_topk, _decode_topk)
under TRITON_INTERPRET=1 with mocked chunk/decode metadata shaped like the
DSA indexer builder's (absolute token_start, gathered-space cu_seqlen_ks/ke,
query-sliced sub-chunks with skip_kv_gather, flattened MTP decode rows).
The GPU-only _C top-k kernels are replaced by torch references with the same
contracts. Every token's result is compared with a brute-force top-k."""
import os
os.environ["TRITON_INTERPRET"] = "1"
from types import SimpleNamespace
import numpy as np
import torch
import triton.language as tl
from triton.runtime import interpreter as _ti

_orig_dot = _ti.InterpreterBuilder.create_dot
def _dot_bf16_as_fp32(self, a, b, d, ip, mi):
    w = lambda x: _ti.TensorHandle((x.data.astype(np.uint32) << 16).view(np.float32), tl.float32) if x.dtype == tl.bfloat16 else x
    return _orig_dot(self, w(a), w(b), d, ip, mi)
_ti.InterpreterBuilder.create_dot = _dot_bf16_as_fp32

torch.manual_seed(1)
from vllm.model_executor.layers import sparse_attn_indexer_sm8x as sx
import vllm.v1.worker.workspace as ws
import vllm.v1.attention.backends.mla.indexer as idx
from vllm.model_executor.layers.indexer_topk import get_indexer_topk

class _WS:
    def get_simultaneous(self, *specs):
        # Garbage-filled, to catch reads of keys that were never gathered.
        return [torch.full(shape, 1e4, dtype=dt) if dt.is_floating_point else torch.zeros(shape, dtype=dt) for shape, dt in specs]
ws.current_workspace_manager = lambda: _WS()
idx.dense_logits_rows = lambda n, m=None: 7      # force several row windows
sx._num_sms = lambda d: 82

H, D, PAGE, TOPK = 4, 128, 16, 24
topk = get_indexer_topk("torch")
calls = {"prefill": 0}
def _ref_prefill(logits, row_starts, row_ends, out, k):
    calls["prefill"] += 1
    for r in range(logits.shape[0]):
        a, b = int(row_starts[r]), int(row_ends[r])
        n = min(k, b - a)
        out[r].fill_(-1)
        if n > 0:
            out[r, :n] = torch.topk(logits[r, a:b], n).indices.to(torch.int32)
topk.forward_prefill = _ref_prefill

# Requests: (context_len_before_step, new_tokens). A, B decode (MTP rows),
# C + D in one prefill chunk, E a long prefill split into two query slices.
reqs = {"A": (300, 3), "B": (40, 1), "C": (100, 50), "D": (0, 80), "E": (0, 90)}
num_pages = 64
perm = torch.randperm(num_pages)
used, pages, keys = 0, {}, {}
for name, (ctx, new) in reqs.items():
    L = ctx + new
    n = (L + PAGE - 1) // PAGE
    pages[name] = perm[used:used + n].to(torch.int32); used += n
    keys[name] = torch.randn(L, D).to(torch.bfloat16)
cache = torch.zeros(num_pages, PAGE, D, dtype=torch.bfloat16)
BT_W = 32
def bt_row(name):
    r = torch.zeros(BT_W, dtype=torch.int32); r[:len(pages[name])] = pages[name]; return r

# Prior context is already in the cache; this step's keys come via the op's write.
for name, (ctx, new) in reqs.items():
    for p in range(ctx):
        cache[pages[name][p // PAGE], p % PAGE] = keys[name][p]

order = ["A", "B", "C", "D", "E"]          # decodes first, as the batch is reordered
tok_owner, slots, k_new = [], [], []
for name in order:
    ctx, new = reqs[name]
    for p in range(ctx, ctx + new):
        tok_owner.append((name, p))
        slots.append(int(pages[name][p // PAGE]) * PAGE + p % PAGE)
        k_new.append(keys[name][p])
T = len(tok_owner)
q = torch.randn(T, H, D).to(torch.bfloat16)
w = (torch.randn(T, H) * 0.2).to(torch.bfloat16)
sx.bf16_index_k_cache_write(torch.stack(k_new), cache, torch.tensor(slots, dtype=torch.int64))

buf = torch.full((T, 2048), 7, dtype=torch.int32)
buf[:T] = -1

# Decode: flattened rows, one per token (A: 3 MTP rows, B: 1 row).
nd = 4
dec_seq = torch.tensor([p + 1 for _, p in tok_owner[:nd]], dtype=torch.int32)
decode = SimpleNamespace(seq_lens=dec_seq.unsqueeze(-1), block_table=torch.stack([bt_row(n) for n, _ in tok_owner[:nd]]),
                         global_seq_lens=None, requires_padding=False)

def chunk(names, q_slice=None, skip=False):
    cu = [0]
    for n in names: cu.append(cu[-1] + sum(reqs[n]))
    ks, ke, start = [], [], None
    for j, n in enumerate(names):
        ctx, new = reqs[n]
        for p in range(ctx, ctx + new):
            ks.append(cu[j]); ke.append(cu[j] + p + 1)
    first_tok = next(i for i, (n, _) in enumerate(tok_owner) if n == names[0])
    a, b = (0, len(ks)) if q_slice is None else q_slice
    return SimpleNamespace(
        block_table=torch.stack([bt_row(n) for n in names]), cu_seqlen_ks=torch.tensor(ks[a:b], dtype=torch.int32),
        cu_seqlen_ke=torch.tensor(ke[a:b], dtype=torch.int32), local_cu_seq_lens=torch.tensor(cu, dtype=torch.int32),
        local_total_seq_lens=cu[-1], max_local_total_seq_lens=cu[-1], max_seqlen_k=max(sum(reqs[n]) for n in names),
        token_start=first_tok + a, token_end=first_tok + b, num_reqs=len(names), skip_kv_gather=skip,
        pcp_deinterleave_idx=None)

prefill = SimpleNamespace(shardq_gather_indices=None, chunks=[
    chunk(["C", "D"]), chunk(["E"], (0, 37)), chunk(["E"], (37, 90), skip=True)])
md = SimpleNamespace(prefill=prefill, decode=decode, num_decodes=2, num_decode_tokens=nd,
                     max_seq_len=max(sum(v) for v in reqs.values()))

sx._prefill_topk(md, cache, q, w, TOPK, buf, "torch")
sx._decode_topk(md, cache, q, w, TOPK, 4096, buf, "torch")

bad = 0
for t, (name, p) in enumerate(tok_owner):
    sc = (torch.relu(q[t].float() @ keys[name][: p + 1].float().T) * w[t].float()[:, None]).sum(0)
    n = min(TOPK, p + 1)
    want = set(torch.topk(sc, n).indices.tolist())
    got = buf[t, :TOPK].tolist()
    ok = set(x for x in got if x >= 0) == want and got.count(-1) == TOPK - n and all(x == 7 for x in buf[t, TOPK:TOPK + 1].tolist()) is False
    ok = set(x for x in got if x >= 0) == want and got.count(-1) == TOPK - n
    if not ok:
        bad += 1
        if bad <= 5:
            print("MISMATCH token", t, name, p, sorted(want)[:8], sorted(x for x in got if x >= 0)[:8])
print("prefill top-k calls", calls["prefill"], "(row windows of 7)")
print(f"tokens checked {T}: decode rows {nd}, prefill rows {T - nd}; mismatches {bad}")
print("ALL PASS" if bad == 0 else "SOME FAILED")
