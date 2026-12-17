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
SPEC = os.environ.get("SPEC", "0") == "1"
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

# Quant methods and MoE backends.
qm = collections.Counter()
for name, mod in model.named_modules():
    q = getattr(mod, "quant_method", None)
    if q is None:
        continue
    extra = ""
    for attr in ("mxfp4_backend", "backend", "moe_backend", "experts_cls"):
        v = getattr(q, attr, None)
        if v is not None:
            extra += f" {attr}={getattr(v, '__name__', v)}"
    kern = getattr(q, "kernel", None)
    if kern is not None:
        extra += f" kernel={type(kern).__name__}"
    qm[(type(mod).__name__, type(q).__name__ + extra)] += 1
for (m, q), n in sorted(qm.items()):
    print(f"  {n:4d} x {m:34s} -> {q}")

# Attention backends.
ab = collections.Counter()
for name, mod in model.named_modules():
    if hasattr(mod, "get_attn_backend"):
        try:
            ab[(type(mod).__name__, mod.get_attn_backend().get_name())] += 1
        except Exception as e:
            ab[(type(mod).__name__, f"ERR {e}")] += 1
for (m, b), n in sorted(ab.items()):
    print(f"  attn {n:3d} x {m:28s} -> {b}")

for name, mod in model.named_modules():
    if type(mod).__name__ == "ClampedReLU2RoutedExperts":
        print("EXPERTS", name)
        for pn, pp in mod.named_parameters(recurse=False):
            print("   ", pn, tuple(pp.shape), pp.dtype)
        mc = mod.moe_config
        print("    moe_config hidden_dim", getattr(mc, "hidden_dim", None), "intermediate_size_per_partition",
              getattr(mc, "intermediate_size_per_partition", None), "num_experts", getattr(mc, "num_experts", None),
              "activation", getattr(mc, "activation", None))
        break
if os.environ.get("SHAPES_ONLY") == "1":
    sys.exit(0)

def cat(n):
    if ".experts." in n or n.endswith(("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")):
        return "routed_experts"
    if n.startswith(("vision", "patch_merger", "vision_language_adapter", "pre_mm")):
        return "vision"
    if "embed" in n or "lm_head" in n:
        return "embed+head"
    if "mtp" in n:
        return "mtp"
    return "trunk"
by = collections.Counter()
for n, p in list(model.named_parameters()) + list(model.named_buffers()):
    by[cat(n)] += p.numel() * p.element_size()
tot = sum(by.values())
for k, v in sorted(by.items(), key=lambda x: -x[1]):
    print(f"  rank0 {k:15s} {v/2**30:7.3f} GiB")
print(f"  rank0 TOTAL           {tot/2**30:7.3f} GiB")

# Weight-loading dry run over the checkpoint headers.
DT = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F16": torch.float16,
      "F8_E4M3": torch.float8_e4m3fn, "I32": torch.int32, "I64": torch.int64}
def weights():
    for f in sorted(glob.glob(os.path.join(MODEL, "consolidated-*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k == "__metadata__":
                continue
            dt = DT[v["dtype"]]
            shape = v["shape"]
            nbytes = v["data_offsets"][1] - v["data_offsets"][0]
            dev = "cpu" if (nbytes <= (4 << 20) or dt == torch.float32) else "meta"
            yield k, torch.zeros(shape, dtype=dt, device=dev)

from vllm.model_executor.model_loader.weight_utils import default_weight_loader
params = dict(model.named_parameters())
hits = collections.Counter()
def _wrap(name, orig):
    def loader(*a, **k):
        hits[name] += 1
        return orig(*a, **k)
    return loader
for n, p in params.items():
    orig = getattr(p, "weight_loader", default_weight_loader)
    p.weight_loader = _wrap(n, orig)
seen = collections.Counter()
def counted():
    for k, t in weights():
        seen["tensors"] += 1
        seen["bytes"] += t.numel() * t.element_size()
        yield k, t
with set_current_vllm_config(cfg), set_default_torch_dtype(torch.bfloat16), CudaToMeta():
    model.load_weights(counted())
missing = sorted(n for n in params if hits[n] == 0)
print("checkpoint tensors streamed", seen["tensors"], "GB", seen["bytes"] / 1e9)
print("params", len(params), "loaded", len(params) - len(missing), "never loaded", len(missing))
for n in missing[:60]:
    print("  NEVER LOADED", n, tuple(params[n].shape), params[n].dtype)
calls = collections.Counter()
for n, c in hits.items():
    calls[re.sub(r"\.\d+\.", ".N.", n)] += c
for k, c in sorted(calls.items())[:400]:
    pass
print("loader calls (sample):")
for k in [k for k in sorted(calls) if "experts" in k or "indexer" in k or "mtp" in k][:30]:
    print("  ", calls[k], k)
print("done %.1fs" % (time.time() - t0))
