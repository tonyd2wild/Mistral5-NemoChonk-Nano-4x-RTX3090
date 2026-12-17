"""CPU check of the SM8x BF16 indexer kernels under TRITON_INTERPRET=1,
against torch references. Also the CLAMPED_RELU2_NO_MUL MoE activation."""
import os
os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import torch
import triton.language as tl
from triton.runtime import interpreter as _ti
torch.manual_seed(0)

# Triton's interpreter multiplies bf16 dot operands as their raw uint16 storage
# (interpreter.py create_dot converts only fp8). Widen bf16 to fp32 first, the
# exact value a bf16 tensor-core MMA multiplies with fp32 accumulation.
_orig_dot = _ti.InterpreterBuilder.create_dot
def _dot_bf16_as_fp32(self, a, b, d, input_precision, max_num_imprecise_acc):
    def widen(x):
        if x.dtype == tl.bfloat16:
            return _ti.TensorHandle((x.data.astype(np.uint32) << 16).view(np.float32), tl.float32)
        return x
    return _orig_dot(self, widen(a), widen(b), d, input_precision, max_num_imprecise_acc)
_ti.InterpreterBuilder.create_dot = _dot_bf16_as_fp32
# The interpreter's plain casts (cast_impl) narrow fp32 -> bf16 by truncation;
# the GPU's `.to(tl.bfloat16)` rounds to nearest even. Match the GPU.
_orig_convert = _ti._convert_float
def _convert_rtne(input, input_dtype, output_dtype, rounding_mode):
    if input_dtype == tl.float32 and output_dtype == tl.bfloat16:
        # Round to nearest even with carry into the exponent (finite inputs).
        bits = np.ascontiguousarray(input).view(np.uint32).astype(np.uint64)
        out = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        return out.reshape(np.shape(input))
    return _orig_convert(input, input_dtype, output_dtype, rounding_mode)
_ti._convert_float = _convert_rtne

from vllm.model_executor.layers import sparse_attn_indexer_sm8x as sx

H, D = 4, 128
ok = True

def check(name, cond, extra=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, extra)

for page in (16, 64):
    num_pages = 24
    # Strided paged cache, as a per-layer view of a packed allocation.
    backing = torch.zeros(num_pages, page, D + 64, dtype=torch.bfloat16)
    cache = backing[:, :, 32:32 + D]
    assert cache.stride(-1) == 1 and cache.stride(1) == D + 64
    seq_lens = [70, 5, 130]
    perm = torch.randperm(num_pages)
    tables, used = [], 0
    for L in seq_lens:
        n = (L + page - 1) // page
        tables.append(perm[used:used + n]); used += n
    width = max(len(t) for t in tables) + 2
    block_table = torch.zeros(len(seq_lens), width, dtype=torch.int32)
    for r, t in enumerate(tables):
        block_table[r, :len(t)] = t.to(torch.int32)
    keys = [torch.randn(L, D).to(torch.bfloat16) for L in seq_lens]

    # 1) cache write at slots (one PAD slot).
    ks_all, slots = [], []
    for r, L in enumerate(seq_lens):
        for p in range(L):
            ks_all.append(keys[r][p]); slots.append(int(block_table[r, p // page]) * page + p % page)
    k_in = torch.stack(ks_all)
    slots_t = torch.tensor(slots, dtype=torch.int64)
    slots_t[3] = -1
    sx.bf16_index_k_cache_write(k_in, cache, slots_t)
    ref = torch.zeros_like(cache)
    for i, s in enumerate(slots):
        if i == 3: continue
        ref[s // page, s % page] = k_in[i]
    check(f"[page {page}] cache write", torch.equal(cache, ref))
    check(f"[page {page}] cache write leaves padding untouched",
          torch.count_nonzero(backing[:, :, :32]) == 0 and torch.count_nonzero(backing[:, :, 32 + D:]) == 0)
    # Put the skipped key in too, for the rest of the test.
    s = slots[3]; cache[s // page, s % page] = k_in[3]

    # 2) gather of requests 0 and 2 (a chunk), contiguous.
    chunk_reqs = [0, 2]
    cu = torch.tensor([0, seq_lens[0], seq_lens[0] + seq_lens[2]], dtype=torch.int32)
    out = torch.empty(int(cu[-1]), D, dtype=torch.bfloat16)
    sx.bf16_index_k_gather(cache, out, block_table[chunk_reqs].contiguous(), cu, 2, max(seq_lens[0], seq_lens[2]))
    check(f"[page {page}] gather", torch.equal(out, torch.cat([keys[0], keys[2]])))

    # 3) prefill logits: last 40 tokens of req 0 and last 33 of req 2 (causal).
    rows_ks, rows_ke, owners = [], [], []
    for j, r in enumerate(chunk_reqs):
        L = seq_lens[r]; q_len = {0: 40, 2: 33}[r]
        for p in range(L - q_len, L):
            rows_ks.append(int(cu[j])); rows_ke.append(int(cu[j]) + p + 1); owners.append((r, p))
    R = len(rows_ks)
    q = torch.randn(R, H, D).to(torch.bfloat16)
    w = (torch.randn(R, H) * 0.1).to(torch.bfloat16)
    ksT = torch.tensor(rows_ks, dtype=torch.int32); keT = torch.tensor(rows_ke, dtype=torch.int32)
    logits = sx.bf16_mqa_logits(q, w, out, ksT, keT)
    s_ref = torch.relu(torch.einsum("rhd,nd->rhn", q.float(), out.float()))
    ref_l = (s_ref * w.float()[:, :, None]).sum(1)
    err = 0.0
    for i in range(R):
        a, b = rows_ks[i], rows_ke[i]
        err = max(err, (logits[i, a:b] - ref_l[i, a:b]).abs().max().item())
        # Masked columns inside computed tiles are -inf.
    check(f"[page {page}] prefill logits (max abs err {err:.2e})", err < 1e-2)
    # Top-k semantics: relative index j <-> key position ks + j of the request.
    i = R - 1
    a, b = rows_ks[i], rows_ke[i]
    top = torch.topk(logits[i, a:b], 16).indices
    rq, pos = owners[i]
    sc = (torch.relu(q[i].float() @ keys[rq][: pos + 1].float().T) * w[i].float()[:, None]).sum(0)
    check(f"[page {page}] prefill top-16 = request-relative positions",
          set(top.tolist()) == set(torch.topk(sc, 16).indices.tolist()))

    # 4) decode paged logits: one row per token, flattened MTP style
    # (request 2's last 4 tokens and request 1's last token).
    rows = [(2, 126), (2, 127), (2, 128), (2, 129), (1, 4)]
    Rd = len(rows)
    qd = torch.randn(Rd, H, D).to(torch.bfloat16)
    wd = (torch.randn(Rd, H) * 0.1).to(torch.bfloat16)
    bt_rows = torch.stack([block_table[r] for r, _ in rows]).contiguous()
    row_ends = torch.tensor([p + 1 for _, p in rows], dtype=torch.int32)
    W = 192
    for nsms in (1, 82):
        lg = sx.bf16_paged_mqa_logits(qd, wd, cache, bt_rows, row_ends, W, nsms)
        err = 0.0
        for i, (r, p) in enumerate(rows):
            sc = (torch.relu(qd[i].float() @ keys[r][: p + 1].float().T) * wd[i].float()[:, None]).sum(0)
            err = max(err, (lg[i, : p + 1] - sc).abs().max().item())
        check(f"[page {page}] decode paged logits, sms={nsms} (max abs err {err:.2e})", err < 1e-2)

# 5) CLAMPED_RELU2_NO_MUL activation (Triton kernel only runs on CUDA; the
# CPU path is the reference; run the Triton kernel through the interpreter).
from vllm.model_executor.layers.fused_moe import activation as act
# The interpreter does not implement libdevice (it patches tl / tl.math only):
# give the kernel a numpy tanh for this test.
class _InterpLibdevice:
    @staticmethod
    def tanh(x):
        h = x.handle
        return tl.core.tensor(_ti.TensorHandle(np.tanh(h.data).astype(h.data.dtype), h.dtype), x.type)
_real_tldevice = act.tldevice
act.tldevice = _InterpLibdevice
x = (torch.randn(37, 1024) * 20).to(torch.bfloat16)
out = torch.empty_like(x)
act._get_clamped_relu2_kernel()[(37, 1)](x, out, 1024, x.stride(0), out.stride(0), 16.0, 1 / 16.0, BLOCK=1024)
ref = act._clamped_relu2_reference(x, 16.0)
act.tldevice = _real_tldevice
_d = (out.float() - ref.float()).abs()
_i = _d.argmax()
print("worst x", x.flatten()[_i].item(), "out", out.flatten()[_i].item(), "ref", ref.flatten()[_i].item(),
      "n differing", int((_d > 0).sum()), "of", _d.numel())
check("clamped relu2 Triton == reference (bit exact)", torch.equal(out, ref),
      f"max abs {(out.float() - ref.float()).abs().max().item():.3e}")
# Same activation as the dense FFN of the model (mlp.py), up to bf16 rounding.
dense = (16.0 * torch.tanh(x.float() / 16.0)).relu().square().to(torch.bfloat16)
check("matches dense-FFN clamped relu2 within bf16 rounding",
      torch.allclose(ref.float(), dense.float(), rtol=2e-2, atol=1e-1))
cfg = act.ApplyMoEActivationConfig(activation_clamped_relu2_limit=16.0)
o2 = torch.empty_like(x)
act.apply_moe_activation(act.MoEActivation.CLAMPED_RELU2_NO_MUL, o2, x.clone(), activation_config=cfg)
check("apply_moe_activation(CLAMPED_RELU2_NO_MUL) CPU path", torch.equal(o2, ref))
print("ALL PASS" if ok else "SOME FAILED")
