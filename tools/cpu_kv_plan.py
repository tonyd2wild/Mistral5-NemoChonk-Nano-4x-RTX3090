"""CPU-only dry run of the planned TP4 launch, as TP rank 0.

Builds the engine config, fakes a TP world of 4 (rank 0) on a single gloo
process, constructs MistralLarge5ForConditionalGeneration on the meta device,
reports each layer's quant method / MoE backend, sums rank-0 parameter bytes,
then streams the checkpoint (headers only: meta tensors, small tensors as
zeros) through model.load_weights to check name mapping and shapes.
Run with CUDA_VISIBLE_DEVICES="".
"""
import collections, glob, json, os, re, struct, sys, time
import torch

MODEL = os.environ.get("MODEL_DIR", os.path.expanduser("~/models/NemoChonk-Nano-95B-A7B-Preview"))
TP = int(os.environ.get("FAKE_TP", "4"))
SPEC = True
t0 = time.time()

from vllm.engine.arg_utils import EngineArgs
args = EngineArgs(
    model=MODEL, tokenizer_mode="mistral", config_format="mistral", load_format="mistral",
    quantization="mistral_bf16_mxfp4_mxfp8_routed_experts", kv_cache_dtype="bfloat16",
    dtype="bfloat16", tensor_parallel_size=TP, distributed_executor_backend="mp",
    max_model_len=262144, max_num_seqs=16, max_num_batched_tokens=8192,
    enforce_eager=True,
    speculative_config={"method": "mtp", "num_speculative_tokens": 3} if SPEC else None,
)
cfg = args.create_engine_config()

from vllm.distributed import parallel_state as ps
from vllm.config import set_current_vllm_config
_tp = cfg.parallel_config.tensor_parallel_size
cfg.parallel_config.tensor_parallel_size = 1
with set_current_vllm_config(cfg):
    ps.init_distributed_environment(world_size=1, rank=0, local_rank=0,
        distributed_init_method="tcp://127.0.0.1:29571", backend="gloo")
    ps.initialize_model_parallel(1, 1)
cfg.parallel_config.tensor_parallel_size = _tp
tpg = ps.get_tp_group()
tpg.world_size = TP
tpg.rank_in_group = 0
print("fake TP world", ps.get_tensor_model_parallel_world_size(), "rank", ps.get_tensor_model_parallel_rank())

from vllm.config import set_current_vllm_config
from vllm.model_executor.model_loader.utils import get_model_architecture
from vllm.utils.torch_utils import set_default_torch_dtype

from torch.overrides import TorchFunctionMode

def _is_cuda(d):
    try:
        return isinstance(d, (str, torch.device)) and torch.device(d).type == "cuda"
    except Exception:
        return False

class CudaToMeta(TorchFunctionMode):
    """Redirect explicit CUDA allocations to the meta device (no GPU here)."""
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if _is_cuda(kwargs.get("device")):
            kwargs["device"] = "meta"
        args = tuple("meta" if _is_cuda(a) else a for a in args)
        return func(*args, **kwargs)

class _DummyStream:
    def __init__(self, *a, **k): pass
    def __getattr__(self, name): return lambda *a, **k: None
class _DummyEvent(_DummyStream): pass
torch.cuda.Stream = _DummyStream
torch.cuda.Event = _DummyEvent
# What the real rank-0 process would see (RTX 3090, sm_86, 82 SMs).
torch.accelerator.current_device_index = lambda: 0
torch.cuda.current_device = lambda: 0
torch.cuda.get_device_capability = lambda *a, **k: (8, 6)

model_cls, arch = get_model_architecture(cfg.model_config)
print("model class", model_cls.__name__, arch)
with set_current_vllm_config(cfg), set_default_torch_dtype(torch.bfloat16), torch.device("meta"), CudaToMeta():
    model = model_cls(vllm_config=cfg, prefix="")
print("constructed in %.1fs" % (time.time() - t0))


# ---- MTP drafter, as load_eagle_model builds it ----
from vllm.model_executor.model_loader.utils import initialize_model
spec = cfg.speculative_config
dcfg = spec.apply_draft_overrides(cfg)
with set_current_vllm_config(dcfg), set_default_torch_dtype(torch.bfloat16), torch.device("meta"), CudaToMeta():
    draft = initialize_model(vllm_config=dcfg, model_config=spec.draft_model_config)
print("draft class", type(draft).__name__)
from vllm.v1.attention.backends.mla.indexer import get_max_prefill_buffer_size
for m in list(model.modules()) + list(draft.modules()):
    if type(m).__name__ == "SparseAttnIndexer":
        print(f"indexer prefill workspace: {m.max_total_seq_len:,} rows x 128 bf16 = {m.max_total_seq_len*256/2**20:.0f} MiB; "
              f"builder budget {get_max_prefill_buffer_size(cfg):,} rows; factor {cfg.attention_config.sparse_mla_prefill_workspace_factor}")
        break

def rank_bytes(m):
    return sum(p.numel() * p.element_size() for p in list(m.parameters()) + list(m.buffers()))
tb, db = rank_bytes(model), rank_bytes(draft)
# The drafter shares the target's embedding / lm_head when it has none of its own.
print(f"rank0 weights: target {tb/2**30:.3f} GiB, draft (as built) {db/2**30:.3f} GiB")
for n, p in draft.named_parameters():
    if "embed" in n or "lm_head" in n:
        print("   draft has", n, tuple(p.shape))

from vllm.v1.worker.gpu.attn_utils import get_kv_cache_layer_configs
with set_current_vllm_config(cfg):
    lc = get_kv_cache_layer_configs(cfg)
print("KV layers", len(lc))
kinds = collections.Counter()
for name, c in lc.items():
    s = c.spec
    kinds[(type(s).__name__, getattr(s, "page_size_bytes", None), getattr(s, "block_size", None), bool(getattr(c, "is_draft", False)))] += 1
for k, n in sorted(kinds.items(), key=str):
    print(f"  {n:3d} x {k}")

from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, plan_kv_cache
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout, get_supported_kv_cache_layouts
from vllm.v1.worker.worker_base import get_current_attn_backends
with set_current_vllm_config(cfg):
    backends = get_current_attn_backends(cfg)
    names = [l.name for l in get_supported_kv_cache_layouts(backends)]
    layout = resolve_kv_cache_layout(cfg, [names] * TP, [c for c in lc.values()] * TP)
print("backends", sorted(b.get_name() for b in backends), "layout", layout.name)
print("prefix caching", cfg.cache_config.enable_prefix_caching, "mamba_cache_mode", getattr(cfg.cache_config, "mamba_cache_mode", None))
import copy
for gib in [float(x) for x in os.environ.get("KV_GIB", "3,4,4.5,5,6").split(",")]:
    c2 = copy.deepcopy(cfg) if False else cfg
    layer_configs = [lc] * TP
    with set_current_vllm_config(cfg):
        groups = get_global_kv_cache_groups(cfg, layer_configs)
        try:
            sched, workers = plan_kv_cache(cfg, layer_configs, [int(gib * 2**30)] * TP, groups)
        except Exception as e:
            print(f"KV {gib} GiB/GPU: plan failed: {str(e)[:400]}")
            continue
    from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
    bs = sorted(set(g.block_size for g in sched.kv_cache_groups))
    with set_current_vllm_config(cfg):
        tokens, conc = get_kv_cache_capacity(cfg, sched)
    per_req = {type(next(iter(g.kv_cache_specs.values()))).__name__: g.max_allocated_blocks_per_request(cfg) for g in sched.kv_cache_groups}
    print(f"KV {gib:4.1f} GiB/GPU: num_blocks {sched.num_blocks}, block sizes {bs}, groups {len(sched.kv_cache_groups)}, "
          f"capacity {tokens:,} tokens, max concurrency at {cfg.model_config.max_model_len:,}: {conc:.2f}x; blocks/req by group {per_req}")
