# Mistral 5 Nano (NemoChonk 95B-A7B Preview) on 4x RTX 3090: vLLM TP4 with MTP

**Status: optimized default recipe (2026-12-17).** The default launch (`scripts/serve.sh`) serves full **262,144-token context with MTP 3 and vision enabled**, a **969,895-token KV pool (3.70x of 262K)**, **205–208 tok/s single-stream decode**, and **189 tok/s 4-user aggregate decode**, while passing the full quality bar (17/17 functional checks including vision, GSM8K-50 49/50, and needle-in-a-haystack at 100K and 250K).

Mistral's reference engine for [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) is a [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) targeting Hopper (`sm_90`) and Blackwell (`sm_100/103`) datacenter GPUs. Because Ampere (`sm_86`) lacks FP8 and FP4 tensor cores, this recipe:

1. Runs the MXFP4 routed experts through Marlin (`W4A16`, with the clamped ReLU^2 activation).
2. Quantizes the trunk linears and `lm_head` online at startup to per-channel INT8 Marlin (`uint8b128`, `mistral_w8a16_mxfp4_routed_experts`).
3. Replaces NCCL across the 2 NVLink pairs + PCIe bridge with a custom CUDA-graph-safe hierarchical NVLink + mapped pinned-host TP4 all-reduce (`VLLM_NVLINK_PHB_ALLREDUCE=1`).
4. Stores both the sparse-MQA KV cache (528 B/token) and sparse-attention indexer K cache (132 B/token) in per-128-group INT8 under `--kv-cache-dtype fp8_ds_mla`.
5. Eliminates the 2.27 GiB FP32 `prompt_logprob` sizing spike (`CHUNK_SIZE` 1024 -> 128) and trims CUDA graph capture sizes to free VRAM for 262K + MTP 3.

For the other platform, see [tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (one DGX Spark, GB10).

Unofficial community recipe. Not affiliated with Mistral AI or NVIDIA. This repo has no weights.

| | Optimized default (`scripts/serve.sh`) | Previous BF16 baseline (`serve_mtp_131k.sh`) |
|---|---|---|
| GPUs | 4x RTX 3090 24 GB, TP4 (NVLink pairs 0-1 and 2-3, PHB between pairs) | same |
| Context per request | **262,144** (with MTP 3 & Vision) | 131,072 (with MTP 3) |
| KV pool | **969,895 tokens (3.70x of 262K)** | 170,225 tokens (1.30x of 131K) |
| Memory footprint / GPU | 14.64 GiB weights+buffers, 0.54 GiB graphs, 0.43 GiB peak act | 15.24 GiB weights, 0.93 GiB graphs, 2.27 GiB peak act |
| Decode, 1 user (temp 0 / 0.3) | **205.4 / 207.7 tok/s** | 162.2 / 161.0 tok/s |
| Decode, 4 users (per-user / agg) | **143.5 / 189.2 tok/s** | 108.0 / 151.8 tok/s |
| 1,000-tok essay wall (t0 / t0.3 / t1.0) | **150.9 / 129.8 / 142.5 tok/s** | 114.2 / 118.7 / 94.1 tok/s |
| Cold prefill (8K / 32K) | **2,955–2,966 / 3,353–3,363 tok/s** | ~3.0K / ~3.0–3.3K tok/s |
| Time to first token (C1 / C4 short prompt) | 0.46–0.48 s / 1.6 s | 0.45 s / 1.46 s |
| MTP acceptance (3 draft tokens) | mean accepted length 2.30 to 2.46 | 2.30 to 2.38 |
| Long-context needle (100K / 250K, depth 0.5) | **PASS (30.6 s) / PASS (83.2 s)** | not run (262K did not fit w/ MTP) |
| Functional checks / GSM8K-50 | **17/17 (incl. vision) / 49 of 50 (21 s)** | 17/17 / 49 of 50 (22 s) |

## 1. The model

- **Mistral 5 Nano Preview** (NemoChonk family), jointly pretrained by Mistral and NVIDIA, released 2026-12-17. 95.2B total parameters, 6.7B active. 1,048,576-token native context. Text and image in, text out. Tool calling. Reasoning effort `low`, `high` or `max`.
- 72 sublayers: 32 GDP linear-attention layers, 8 sparse-MQA ("DSA") attention layers with one KV head and a top-2048 indexer, 28 MoE layers (512 routed experts, top 10, plus a shared expert, with latent down/up projections) and 4 dense FFN layers. One MTP layer used for 3 draft tokens. A 30-layer vision encoder. 262,144-token vocabulary.
- Checkpoint: [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), 63.3 GB (4 safetensors shards, `params.json`, `tekken.json`). The routed experts are packed MXFP4; the trunk and `lm_head` ship with BF16 values plus MXFP8 scales.
- License: Mistral 5 Ecosystem Open-Weight License, a modified MIT license (see `MODEL_LICENSE.md`).

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview
(cd ~/models/NemoChonk-Nano-95B-A7B-Preview && sha256sum -c /path/to/this/repo/scripts/weights.sha256)
```

## 2. Hardware and software (as tested)

| Item | Value |
|---|---|
| GPUs | 4x RTX 3090 24 GB, power limit 240 W each. NVLink pairs GPU0-1 (`NV3`) and GPU2-3 (`NV4`), PCIe host bridge (`PHB`) between the pairs |
| CPU / RAM | Ryzen 9 5900X (24 threads) / 31 GB |
| OS | Ubuntu 24.04.4 LTS, kernel 6.8.0-151-generic |
| Driver / CUDA | 580.196.07 / 13.0 (CUDA 13.0 wheels; `libnvrtc.so.13` bundled in venv) |
| Python env | uv venv, Python 3.12.3, torch 2.14.0 (CUDA 13.0 wheels), triton 3.8.0, flashinfer-python 0.7.6.post1, humming-kernels 0.1.20, mistral_common 2.0.0rc1, transformers 5.27.1 |
| Engine | Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, editable install on the precompiled kernels (`5443de9e975463966b139b7d0432f074b3f0cfc2`) + `patches/00-all-sm8x.diff` |

## 3. Install

```bash
git clone https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090.git
cd Mistral5-NemoChonk-Nano-4x-RTX3090
NEMO_HOME=~/nemochonk ./scripts/install.sh      # needs git and uv; about 15 GB with the uv cache
```

`install.sh` clones the fork into `$NEMO_HOME/src` at the pinned commit, applies `patches/00-all-sm8x.diff` (patches `01`..`08`), creates a uv venv (Python 3.12, torch 2.14.0), and installs the fork editable with `VLLM_USE_PRECOMPILED=1`. No CUDA extension compilation is needed: `_C` and `_moe_C` carry `sm_80`/`sm_86` SASS, and `NvlinkPhbAllReduce` compiles its small `sm_86` all-reduce CUBIN via the venv's `libnvrtc` at startup.

Key details handled by the recipe and scripts:

1. **SM8x support + optimizations (`patches/`).** MXFP4 Marlin experts + clamped ReLU^2 (`01`), sparse-MQA sm_8x capability (`02`), BF16 DSA indexer (`03`), safe BF16 fallback (`04`), reduced `prompt_logprob` chunk size (`05`), online W8A16 Marlin trunk + `lm_head` (`06`), hierarchical NVLink/PHB TP4 all-reduce (`07`), and per-128-group INT8 KV + indexer cache (`08`). See `patches/README.md`.
2. **`--dtype bfloat16 --quantization mistral_w8a16_mxfp4_routed_experts --kv-cache-dtype fp8_ds_mla`.** Quantizes 201 main trunk linears + 8 MTP linears (including `lm_head`) online to INT8 Marlin (skipping small/sensitive `w_decay_beta`, `conv1d`, `indexer`, and router `gate`), runs routed experts in MXFP4 Marlin, and stores KV/indexer caches as compact INT8 + FP32 group scales.
3. **`VLLM_NVLINK_PHB_ALLREDUCE=1`.** Activates `NVLINK_PHB` ahead of `PYNCCL` on TP4 groups with disjoint NVLink pairs bridged by PCIe, cutting `[4x3072]` all-reduce latency from `45.9 us` to `17.4 us` inside CUDA graphs.
4. **Writable caches.** `VLLM_CACHE_ROOT` and `TRITON_CACHE_DIR` point under `$NEMO_HOME/cache`.
5. **Memory headroom for 262K + MTP.** `CHUNK_SIZE=128` in `prompt_logprob.py`, `sparse_mla_prefill_workspace_factor: 2`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256`, trimmed `cudagraph_capture_sizes`, and `--gpu-memory-utilization 0.99`.
6. **All four GPUs must be free.**

## 4. Run

```bash
./scripts/serve.sh                   # DEFAULT: 262K context, MTP 3, W8A16 trunk, INT8 KV, NVLink/PHB AR (port 8000)
./scripts/serve_nomtp_262k.sh        # same optimized stack at 262K without MTP
./scripts/serve_mtp_131k.sh          # legacy BF16-trunk / BF16-KV 131K baseline
./scripts/serve_eager.sh             # eager, no MTP, 262K: debugging only (~14 tok/s)
./scripts/stop.sh
```

Variables at the top of each script: `NEMO_HOME`, `MODEL_DIR`, `GPUS` (default `0,1,2,3`), `PORT` (default `8000`), `MAXLEN` (default `262144` on `serve.sh` / `serve_nomtp_262k.sh`). Extra arguments pass directly to `vllm serve`. Startup loads weights + repacks W8A16 Marlin weights in ~123 s and finishes warmup in ~2.5 min total on an empty cache.

| Flag / Env | Why |
|---|---|
| `--tensor-parallel-size 4` | Splits weights across 4 GPUs: `14.64 GiB` loaded (including MTP + vision + INT8 buffers). |
| `--quantization mistral_w8a16_mxfp4_routed_experts` | Online W8A16 Marlin (`uint8b128`) on trunk + `lm_head` (`-1.10 GiB/GPU`, `lm_head` GEMM ~2.2x faster), MXFP4 Marlin on routed experts, vision/router/decay/conv1d/indexer unquantized. |
| `--kv-cache-dtype fp8_ds_mla` | On sm_86, uses 528-byte INT8 sparse-MQA rows (`K/V int8 + 4 fp32 scales`) and 132-byte INT8 indexer rows (`K int8 + 1 fp32 scale`): **969,895 KV tokens** at 262K. |
| `VLLM_NVLINK_PHB_ALLREDUCE=1` | Uses CUDA IPC over NVLink within pairs (`0<->1`, `2<->3`) and mapped POSIX shm pinned host across PHB for TP4 all-reduces up to 512 KiB. |
| `--compilation-config '{"cudagraph_capture_sizes": [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]}'` | Cuts graph capture from 18 s / 0.71 GiB to 7 s / 0.54 GiB. |
| `--max-model-len 262144 --gpu-memory-utilization 0.99 --max-num-batched-tokens 4096` | Fits **3.70x concurrent 262,144-token requests** alongside MTP 3 and Vision. |
| `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` | Uses the checkpoint's MTP layer for 3 speculative draft tokens. |
| `--attention-config '{"sparse_mla_prefill_workspace_factor": 2}'`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256` | Bounds indexer prefill workspace and profiling peak. |
| `--override-generation-config '{"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}'` | Mistral's recommended sampling defaults. |
| `--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice` | Reasoning in `message.reasoning`, OpenAI-style tool calls. |

Backends reported by the default config (`results/startup_lines.txt`, `phase3_fast.log`):
`Using ['NVLINK_PHB', 'PYNCCL']` on `tp:0`, `MarlinExperts [w=mxfp4]` x28, `OnlineInt8MarlinLinearMethod` x201 (+8 MTP), `MISTRAL_SPARSE_MQA [kv_cache=fp8_ds_mla]` x8 (+1 MTP), `DEEPSEEK_V32_INDEXER` x8 (+1 MTP, decode top-k `persistent`), `GDN_ATTN` x32 (`FLA`), vision `FLASH_ATTN` x30.

### Using it

OpenAI-compatible at `http://<host>:8000/v1`, model id `nemochonk-nano`. Through the Mistral tokenizer path, `reasoning_effort` accepts `low`, `high` and `max` only (`chat_template_kwargs` is rejected).

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemochonk-nano",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
  "reasoning_effort": "low"}'
```

## 5. Test harness (`eval/`)

All scripts talk to `$NANO_URL` (default `http://localhost:8000`) and use stdlib only, except `checks.py` (Pillow, for the vision test image).

| Script | What it measures |
|---|---|
| `checks.py` | 17 functional checks: chat (math, code, plain), 9 tool-calling cases, reasoning effort `none` (HTTP 400), `low`, `high`, `max`, and vision. |
| `gsm8k.py` + `gsm8k50.json` | First 50 GSM8K test items, temp 0, `reasoning_effort: low`, concurrency 8. |
| `bench_categories_mistral.py` | Real-prompt speed and auto-graded quality across 8 categories (coding, reasoning, JSON, HTML, prose, narrative, summary, format). |
| `bench.sh` | Runs C1 temp 0, C4 temp 0, and C1 temp 0.3 (`--per-cat 2 --max-tokens 600`) and reports MTP acceptance from the server log. |
| `prefill.py` | Cold prefill wall time at given token lengths (`max_tokens=1`). |
| `wall.py` | End-to-end 1,000-token essay throughput (including TTFT) at temp 0, 0.3, and 1.0. |
| `needle.py` | Long-context needle retrieval at target token length and depth. |
| `kl.py`, `quick.py` | Logit agreement comparison utility / single-request smoke check. |

```bash
NANO_URL=http://localhost:8000 python3 eval/checks.py
python3 eval/gsm8k.py eval/gsm8k50.json /tmp/gsm8k.json low
eval/bench.sh results/mine ~/nemochonk/logs/serve.log mtp
python3 eval/prefill.py 8192 32768
python3 eval/wall.py
python3 eval/needle.py 100000 0.5
python3 eval/needle.py 250000 0.5
```

Note on bench auto score: items scored below `1.00` (`0.812`–`0.925`) are long prose/narrative prompts cut off at the 600-token `bench.sh` cap while reasoning, not incorrect answers.

## 6. Results & ablation progression

All configs below run on 4x RTX 3090 (240 W limit), MTP 3 + Vision ON (`eval/bench.sh`: 16 prompts, 600-token cap, `reasoning_effort: low`), unless noted. Raw outputs are in `results/`.

### Final comparison (baseline 131K vs new default 262K)

| Metric | Eager no-MTP (`262K`) | Graphs no-MTP (`131K`) | BF16 MTP baseline (`serve_mtp_131k.sh`, `131K`) | **Optimized default (`serve.sh`, `262K`)** |
|---|---|---|---|---|
| KV pool (tokens) | 270,347 | 316,204 (318,045 @ 262K) | 170,225 (1.30x) | **969,895 (3.70x)** |
| Decode, 1 user, temp 0 | 14.2 | 107.2 | 162.2 | **205.4** |
| Decode, 1 user, temp 0.3 | - | - | 161.0 | **207.7** |
| Decode per user, 4 users | 13.9 | 80.0 | 108.0 | **143.5** |
| Aggregate, 4 users | 23.9 | 138.5 | 151.8 | **189.2** |
| End to end, 1,000-tok essay (t0 / t0.3 / t1.0) | - | 101.6 / 100.2 / 100.2 | 114.2 / 118.7 / 94.1 | **150.9 / 129.8 / 142.5** |
| TTFT median, 1 user / 4 users | 0.58 / 1.66 s | 0.51 / 1.59 s | 0.45 / 1.46 s | 0.46–0.48 s / 1.6 s |
| Cold prefill, 8K / 32K (tok/s) | - | - | ~3.0K / ~3.0–3.3K | **2,955–2,966 / 3,353–3,363** |
| MTP acceptance (C1 t0 / C4 t0 / C1 t0.3) | - | - | 2.36 / 2.30 / 2.38 | **2.41 / 2.30 / 2.46** |
| Needle 100K / 250K (depth 0.5) | - | - | - | **PASS (30.6 s) / PASS (83.2 s)** |
| GSM8K-50 (`effort: low`) | 49/50 (75 s) | - | 49/50 (22 s) | **49/50 (21 s)** |
| Functional checks | 17/17 | - | 17/17 | **17/17** |

### Step-by-step ablation (262K + MTP 3)

| Step | Change | KV pool (262K) | C1 t0 | C1 t0.3 | C4 agg |
|---|---|---|---|---|---|
| P1 | `prompt_logprob.py` `CHUNK_SIZE=128` | 415,534 (1.59x) | - | - | - |
| P2 | + W8A16 Marlin trunk & `lm_head` (`-1.10 GiB/GPU`) | 511,804 (1.95x) | 180.9 | 177.2 | 161.6 |
| P3 | + `NvlinkPhbAllReduce` (`VLLM_NVLINK_PHB_ALLREDUCE=1`) | 515,398 (1.97x) | **215.3** | **211.9** | 181.4 |
| P4 | + INT8 KV & indexer cache (`--kv-cache-dtype fp8_ds_mla`) | 939,318 (3.58x) | 208.6 | 200.4 | 180.0 |
| P5 (`serve.sh`) | + Trimmed CUDA graph sizes (`0.54 GiB`) + `gmu=0.99` | **969,895 (3.70x)** | 205.4 | 207.7 | **189.2** |

- Standalone `NvlinkPhbAllReduce` vs NCCL (73x CUDA-graphed): `[1x3072]` `31.5 -> 13.4 us`, `[4x3072]` `45.9 -> 17.4 us`, `[16x3072]` `93.9 -> 39.5 us`, `[64x3072]` `192.7 -> 128.1 us`.
- The one GSM8K miss across all configs (including BF16 and DGX Spark) is item 12 (`12` vs `13`).

## 7. Known limits

- **Reasoning cannot be switched off.** `reasoning_effort: "none"` returns HTTP 400: through the Mistral tokenizer path only `low`, `high` and `max` are accepted, and `chat_template_kwargs` is rejected.
- **First-use Triton JIT stalls.** A few prefill/decode Triton kernels (`BuildPrefillChunkMetadataKernel`, `_sparse_mqa_bf16_split_kernel`, `_int8_paged_mqa_logits_kernel`, `_sparse_mqa_merge_kernel`, `_bf16_mqa_logits_kernel`, `_sparse_mqa_fp8_final_kernel`) JIT-compile once per cached shape on the first request that exercises them.
- **MTP with sparse MQA rebuilds draft metadata eagerly** (vLLM logs `"cannot update draft decode metadata in place"`).
- **Not yet tested:** KL divergence vs a Hopper/Blackwell FP8 server (`eval/kl.py`), multi-image stress tests beyond the vision check, >4 concurrent streams.

## 8. Verification tools (`tools/`)

CPU-only checks (`CUDA_VISIBLE_DEVICES=""`): `cpu_config_check.py`, `cpu_cli_check.py`, `cpu_model_check.py`, `cpu_indexer_interp_test.py`, `cpu_indexer_orchestration_test.py`, `cpu_kv_plan.py`, `sm86_compile_check.py`, `fatbin_archs.py`, `header_sizes.py`.

GPU unit tests (4x / 1x RTX 3090):
- `test_nvlink_phb_ar.py`: verifies `NvlinkPhbAllReduce` eager, in-place, and 200 dynamic CUDA-graph replays across 4 GPUs plus latency vs channel count.
- `test_int8_kv_indexer.py`: verifies INT8 sparse-MQA forward/gather (`rel_l2=0.00938`) and INT8 indexer K-cache write/gather/paged decode logits (`top64_overlap=63/64`) against BF16 references.

## 9. Files

```
patches/BASE_COMMIT            fork commit the patches are made against
patches/00-all-sm8x.diff       01..08 together (applied by install.sh)
patches/01..08-*.diff          one change each (see patches/README.md)
scripts/install.sh             fork + patches + uv venv
scripts/serve.sh               DEFAULT: W8A16 + INT8 KV + NVLink/PHB AR + MTP 3 @ 262K
scripts/serve_nomtp_262k.sh    optimized 262K without MTP
scripts/serve_mtp_131k.sh      legacy BF16 trunk/KV 131K baseline
scripts/serve_eager.sh         debugging launch
scripts/stop.sh
scripts/weights.sha256         sha256 of the 4 weight shards and tekken.json
eval/                          test harness (section 5)
tools/                         CPU & GPU unit checks (section 8)
results/                       optimized_mtp3_262k/, graphs_mtp3_131k/, graphs_nomtp_131k/, eager_nomtp/, startup_lines.txt
```

## Credits

- [Mistral AI](https://mistral.ai) for Mistral 5 Nano and the [NemoChonk vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) (Apache-2.0); NVIDIA, Mistral's pretraining partner on this model.
- The [vLLM](https://github.com/vllm-project/vllm) project (Apache-2.0).
- [Marlin](https://github.com/IST-DASLab/marlin) (W4A16 & W8A16 on Ampere), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (GDP recurrence), [Triton](https://github.com/triton-lang/triton), [FlashInfer](https://github.com/flashinfer-ai/flashinfer).
- [GSM8K](https://github.com/openai/grade-school-math) (Cobbe et al., 2021) for the first 50 test items in `eval/gsm8k50.json`.

## License

Our patches, scripts and harness are Apache-2.0 (`LICENSE`), the same license as vLLM and Mistral's fork, since the patches modify that fork. See `NOTICE`. This repo contains no model weights; the weights are under the Mistral 5 Ecosystem Open-Weight License, reproduced in `MODEL_LICENSE.md`.
