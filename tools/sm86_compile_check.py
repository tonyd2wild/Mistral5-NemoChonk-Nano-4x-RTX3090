"""Offline Triton compile of the kernels the SM8x ML5 path launches, for
sm_86 (RTX 3090), on a machine without a usable GPU (CUDA_VISIBLE_DEVICES="").

Every Triton launch made by the real Python launchers (called with CPU tensors
of the deployment's per-rank shapes) is intercepted: instead of running, the
kernel is compiled with triton.compile(target=GPUTarget("cuda", 86, 32)) with
the launch's specialization, and its shared memory is checked against the
3090's 101376-byte opt-in limit. Autotuned kernels compile every config (the
autotuner drops configs that do not fit at run time; at least one must fit)."""
import collections, os, sys, traceback
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime import jit as tjit
from triton.runtime.autotuner import Autotuner, Heuristics

TARGET = GPUTarget("cuda", 86, 32)
SMEM_LIMIT = 101376
results = collections.OrderedDict()
OPTION_KEYS = {"num_warps", "num_stages", "num_ctas", "maxnreg", "enable_fp_fusion", "launch_cooperative_grid", "launch_pdl"}

def _sig(fn, args, kwargs):
    bound = dict(zip(fn.arg_names, args))
    bound.update({k: v for k, v in kwargs.items() if k not in OPTION_KEYS})
    params = {p.name: p for p in fn.params}
    sig, consts = {}, {}
    for name in fn.arg_names:
        p = params[name]
        if name not in bound:
            if p.default is not tjit.inspect.Parameter.empty if hasattr(tjit, "inspect") else False:
                v = p.default
            else:
                import inspect
                d = inspect.signature(fn.fn).parameters[name].default
                v = None if d is inspect.Parameter.empty else d
        else:
            v = bound[name]
        if p.is_constexpr or v is None:
            sig[name] = "constexpr"
            consts[name] = v
        elif isinstance(v, bool):
            sig[name] = "i1"
        else:
            sig[name] = tjit.mangle_type(v)
    return sig, consts

def compile_launch(fn, args, kwargs, tag=""):
    name = fn.__name__ + tag
    opts = {k: v for k, v in kwargs.items() if k in OPTION_KEYS and v is not None}
    try:
        sig, consts = _sig(fn, args, kwargs)
        k = triton.compile(ASTSource(fn, sig, consts), target=TARGET, options=opts)
        smem = k.metadata.shared
        key = (name, str(sorted((a, b) for a, b in consts.items() if not callable(b)))[:120], str(opts))
        results[key] = ("OK" if smem <= SMEM_LIMIT else "SMEM>LIMIT", smem, None)
    except Exception as e:
        msg = "".join(traceback.format_exception_only(type(e), e)).strip().splitlines()
        results[(name, "", str(opts))] = ("FAIL", None, " | ".join(m for m in msg if m.strip())[-400:])

def fake_run(self, *args, grid=None, warmup=False, **kwargs):
    compile_launch(self, args, kwargs)
    return None
tjit.JITFunction.run = fake_run

def fake_autotune_run(self, *args, **kwargs):
    nargs = dict(zip(self.arg_names, args))
    configs = self.configs
    try:
        if self.prune_configs_by or getattr(self, "early_config_prune", None):
            configs = self.prune_configs({**nargs, **kwargs})
    except Exception:
        pass
    for i, cfg in enumerate(configs):
        kw = dict(kwargs)
        kw.update(cfg.all_kwargs())
        fn = self.fn
        if isinstance(fn, Heuristics):
            for k, h in fn.values.items():
                kw[k] = h({**nargs, **kw})
            fn = fn.fn
        compile_launch(fn, args, kw, tag=f"[cfg{i}]")
    return None
Autotuner.run = fake_autotune_run

def section(title, f):
    try:
        f()
    except Exception as e:
        results[(f"<{title} driver>", "", "")] = ("DRIVER-ERR", None, repr(e)[:300])

# ---- 1) New SM8x indexer kernels (ML5 indexer: 4 heads x 128, BF16 cache) ----
from vllm.model_executor.layers import sparse_attn_indexer_sm8x as sx
def drive_indexer():
    T, N = 256, 4096
    k = torch.zeros(T, 128, dtype=torch.bfloat16)
    cache = torch.zeros(512, 64, 128, dtype=torch.bfloat16)
    sx.bf16_index_k_cache_write(k, cache, torch.zeros(T, dtype=torch.int64))
    sx.bf16_index_k_gather(cache, torch.zeros(N, 128, dtype=torch.bfloat16), torch.zeros(2, 64, dtype=torch.int32),
                           torch.tensor([0, 2048, 4096], dtype=torch.int32), 2, 2048)
    q = torch.zeros(T, 4, 128, dtype=torch.bfloat16); w = torch.zeros(T, 4, dtype=torch.bfloat16)
    ks = torch.zeros(T, dtype=torch.int32); ke = torch.full((T,), N, dtype=torch.int32)
    sx.bf16_mqa_logits(q, w, torch.zeros(N, 128, dtype=torch.bfloat16), ks, ke)
    for rows in (1, 16, 64):
        sx.bf16_paged_mqa_logits(q[:rows], w[:rows], cache, torch.zeros(rows, 64, dtype=torch.int32),
                                 torch.full((rows,), 4000, dtype=torch.int32), 4096, 82)
section("indexer", drive_indexer)

# ---- 2) Clamped ReLU^2 routed-expert activation ----
from vllm.model_executor.layers.fused_moe import activation as act
def drive_act():
    x = torch.zeros(64, 768, dtype=torch.bfloat16)
    act._get_clamped_relu2_kernel()[(64, 1)](x, torch.empty_like(x), 768, 768, 768, 16.0, 1 / 16.0, BLOCK=1024, num_warps=4)
section("activation", drive_act)

# ---- 3) Sparse MQA BF16 (16 heads / TP4 = 4 per rank, head 256, topk 2048) ----
import vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton as smt
def drive_sparse_mqa():
    smt.num_compute_units = lambda *a, **k: 82   # RTX 3090: 82 SMs
    for T in (1, 4, 16, 64, 2048):
        q = torch.zeros(T, 4, 256, dtype=torch.bfloat16)
        kv = torch.zeros(8192, 1, 512, dtype=torch.bfloat16)
        idx = torch.zeros(T, 1, 2048, dtype=torch.int32)
        tl_ = torch.full((T,), 2048, dtype=torch.int32)
        for splits in (None, 1):
            try:
                smt.triton_sparse_mqa_fwd(q, kv, idx, 0.0625, None, tl_, None, splits)
            except Exception as e:
                results[(f"<sparse_mqa T={T} splits={splits}>", "", "")] = ("DRIVER-ERR", None, repr(e)[:300])
section("sparse_mqa", drive_sparse_mqa)

# ---- 4) FLA gated delta rule (GDP expands Householder steps; K=128, V=64) ----
def drive_fla():
    import contextlib
    torch.accelerator.device_index = lambda *a, **k: contextlib.nullcontext()
    import vllm.third_party.flash_linear_attention.ops.index as fla_index
    def _h2d(data, device=None, dtype=None, out=None):
        t = torch.as_tensor(data, dtype=dtype)
        if out is not None:
            out[: t.numel()].copy_(t.reshape(-1)); return out[: t.numel()].view(t.shape)
        return t
    fla_index.async_tensor_h2d = _h2d
    from vllm.third_party.flash_linear_attention.ops import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    import inspect
    print("chunk_gated_delta_rule", inspect.signature(chunk_gated_delta_rule))
    print("fused_recurrent_gated_delta_rule", inspect.signature(fused_recurrent_gated_delta_rule))
    H, T = 8, 512
    q = torch.zeros(1, T, H, 128, dtype=torch.bfloat16); k = torch.zeros_like(q)
    v = torch.zeros(1, T, H, 64, dtype=torch.bfloat16)
    g = torch.zeros(1, T, H, dtype=torch.float32); beta = torch.zeros(1, T, H, dtype=torch.float32)
    h0 = torch.zeros(2, H, 128, 64, dtype=torch.float32)
    cu = torch.tensor([0, 200, T], dtype=torch.int32)
    try:
        chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, initial_state=h0, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
    except Exception as e:
        results[("<fla chunk driver>", "", "")] = ("DRIVER-ERR", None, "".join(traceback.format_exception(e)[-6:])[-900:])
    # Decode as GDP calls it: Householder steps per token, in-place states,
    # MTP (4 tokens per request, accepted counts), state slots per token.
    nh = 2
    for toks, acc in ((1, False), (4, True)):
        n = 2 * toks * nh
        sl = torch.zeros(2, toks * nh, dtype=torch.int32)
        try:
            fused_recurrent_gated_delta_rule(q=q[:, :n], k=k[:, :n], v=v[:, :n], g=g[:, :n], beta=beta[:, :n],
                initial_state=torch.zeros(16, H, 128, 64), inplace_final_state=True,
                cu_seqlens=torch.tensor([0, toks * nh, 2 * toks * nh], dtype=torch.int32),
                ssm_state_indices=sl, num_accepted_tokens=(torch.tensor([2 * nh, 3 * nh], dtype=torch.int32) if acc else None),
                use_qk_l2norm_in_kernel=True)
        except Exception as e:
            results[(f"<fla recurrent driver toks={toks}>", "", "")] = ("DRIVER-ERR", None, "".join(traceback.format_exception(e)[-6:])[-900:])
section("fla", drive_fla)

ok = fail = 0
for (name, consts, opts), (status, smem, err) in results.items():
    if status == "OK":
        ok += 1
    else:
        fail += 1
    print(f"{status:11s} smem={smem!s:>7} {name} {opts} {('ERR ' + err) if err else ''}")
print(f"compiled OK {ok}, problems {fail} (smem limit {SMEM_LIMIT})")
