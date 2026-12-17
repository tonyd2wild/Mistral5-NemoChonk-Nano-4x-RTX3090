# Mistral 5 Nano (NemoChonk 95B-A7B Preview) on 4x RTX 3090: vLLM TP4 with MTP

**Status: checkpoint (2026-12-17).** The model serves on four 3090s and passes our quality bar (17/17 functional checks, GSM8K-50 49/50). This repo is the working recipe, our patches to Mistral's vLLM fork, and the first measurements from a single test window.

Mistral's reference engine for [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) is a [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) that supports Hopper (sm_90) and Blackwell datacenter GPUs (sm_100/103) only. Ampere (sm_86) has no FP8 or FP4 tensor cores, so this recipe runs the MXFP4 experts through Marlin (W4A16), keeps the trunk and KV cache in BF16, and adds a BF16 path for the sparse-attention indexer. Tensor parallel 4, the model's own MTP layer for speculative decoding, reasoning, tool calling and vision on.

For the other platform, see [tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (one DGX Spark, GB10).

Unofficial community recipe. Not affiliated with Mistral AI or NVIDIA. This repo has no weights.

| | value |
|---|---|
| Scripts | `scripts/install.sh`, `scripts/serve_mtp_131k.sh` (recommended) |
| GPUs | 4x RTX 3090 24 GB, TP4 (NVLink pairs 0-1 and 2-3, PCIe between the pairs) |
| Context per request | 131,072 with MTP; 262,144 without MTP |
| KV pool | 170,225 tokens (MTP on, 131K); 318,045 tokens (MTP off, 262K) |
| Weights per GPU | 15.24 GiB with MTP, 14.75 GiB without |
| Decode, one user | **162 tok/s** (MTP 3, temp 0); 107 tok/s without MTP |
| Decode, four users | 108 tok/s per user, 152 tok/s aggregate |
| End to end, 1,000-token essay | 114 tok/s at temp 0, 119 at temp 0.3, 94 at temp 1.0 (MTP 3, including TTFT) |
| Cold prefill | about 3,000 to 3,300 tok/s (8K to 100K-token prompts; 100K in 30 s) |
| Time to first token, short prompt | 0.45 s |
| MTP acceptance (3 draft tokens) | mean accepted length 2.30 to 2.38 |
| Functional checks / GSM8K-50 | 17/17 / 49 of 50 |

## 1. The model

- **Mistral 5 Nano Preview** (NemoChonk family), jointly pretrained by Mistral and NVIDIA, released 2026-12-17 (model card changelog). 95.2B total parameters, 6.7B active. 1,048,576-token context. Text and image in, text out. Tool calling. Reasoning effort `low`, `high` or `max`.
- 72 sublayers: 32 GDP linear-attention layers, 8 sparse-MQA ("DSA") attention layers with one KV head and a top-2048 indexer, 28 MoE layers (512 routed experts, top 10, plus a shared expert, with latent down/up projections) and 4 dense FFN layers. One MTP layer used for 3 draft tokens. A 30-layer vision encoder. 262,144-token vocabulary.
- Checkpoint: [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), 63.3 GB (4 safetensors shards, `params.json`, `tekken.json`). The routed experts are packed MXFP4. Part of the trunk carries MXFP8 block scales (quantized at load on Hopper and Blackwell); the rest is BF16. On the 3090 the whole trunk is served from its BF16 values.
- The model card's hardware: 1x H100 or H200. License: Mistral 5 Ecosystem Open-Weight License, a modified MIT license (see `MODEL_LICENSE.md`).

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview
(cd ~/models/NemoChonk-Nano-95B-A7B-Preview && sha256sum -c /path/to/this/repo/scripts/weights.sha256)
```

## 2. Hardware and software (as tested)

| Item | Value |
|---|---|
| GPUs | 4x RTX 3090 24 GB, power limit 240 W each. NVLink pairs GPU0-1 (NV3) and GPU2-3 (NV4), PCIe host bridge (PHB) between the pairs |
| CPU / RAM | Ryzen 9 5900X (24 threads) / 31 GB. Loading never took host RAM below 19 GB available |
| OS | Ubuntu 24.04.4 LTS, kernel 6.8.0-151-generic |
| Driver / CUDA | 580.196.07 / 13.0. No system CUDA toolkit needed |
| Python env | uv venv, Python 3.12.3, torch 2.14.0 (CUDA 13.0 wheels), triton 3.8.0, flashinfer-python 0.7.6.post1, humming-kernels 0.1.20, mistral_common 2.0.0rc1, transformers 5.27.1 |
| Engine | Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, editable install on the precompiled kernels pinned by the model card (`5443de9e975463966b139b7d0432f074b3f0cfc2`) + `patches/` |

## 3. Install

```bash
git clone https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090.git
cd Mistral5-NemoChonk-Nano-4x-RTX3090
NEMO_HOME=~/nemochonk ./scripts/install.sh      # needs git and uv; about 15 GB with the uv cache
```

`install.sh` clones the fork into `$NEMO_HOME/src` at the pinned commit, applies `patches/00-all-sm8x.diff`, makes a uv venv (Python 3.12, torch 2.14.0) and installs the fork editable with `VLLM_USE_PRECOMPILED=1`. No GPU is used and nothing is compiled: the precompiled `_C` and `_moe_C` already carry sm_80 and sm_86 SASS, and the bundled FlashAttention 2 has sm_80 SASS (it runs on sm_86).

**Things the model card's install does not cover:**

1. **The patches.** Without them the fork refuses sm_86 at several points: the MoE quant config wants capability 90, sparse MQA wants major 9 or 10, the indexer needs DeepGEMM's FP8 kernels (sm_90+), and the KV cache defaults to FP8 (Triton has no FP8 E4M3 below sm_89). See `patches/README.md`.
2. **`--dtype bfloat16`.** The checkpoint has FP32 scale tensors, so `auto` infers FP32.
3. **`--quantization mistral_bf16_mxfp4_mxfp8_routed_experts --kv-cache-dtype bfloat16`.** BF16 trunk (the checkpoint's BF16 values) and BF16 KV cache, MXFP4 experts through Marlin.
4. **Writable caches.** Set `VLLM_CACHE_ROOT` and `TRITON_CACHE_DIR` (the serve scripts do). On our box `~/.cache/vllm` had root-owned folders left by Docker.
5. **Prefill indexer workspace.** At the default factor of 5 the indexer's prefill gather took 2.5 GiB per GPU at 262K. The patch budgets `factor x max_model_len` rows, and the scripts pass `--attention-config '{"sparse_mla_prefill_workspace_factor": 2}'` (128 MiB) and `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256`.
6. **All four GPUs must be free.**

## 4. Run

```bash
./scripts/serve_mtp_131k.sh          # recommended: MTP 3 + CUDA graphs, 131,072 context, port 8000
./scripts/serve_nomtp_262k.sh        # CUDA graphs, no MTP, full 262,144 context
./scripts/serve_eager.sh             # eager, no MTP, 262K: first light / debugging only (about 14 tok/s)
./scripts/stop.sh
```

Variables at the top of each script: `NEMO_HOME`, `MODEL_DIR`, `GPUS` (default `0,1,2,3`), `PORT` (default 8000). Extra arguments go to `vllm serve`. The first start takes about 3 minutes (Triton JIT and ptxas); weights load in about 50 to 70 s.

| Flag | Why |
|---|---|
| `--tensor-parallel-size 4` | One quarter of the model per card: about 14.75 GiB (routed experts 11.16, trunk 2.01, vision 0.83, embedding + lm_head shard 0.75), plus about 0.5 GiB for MTP. |
| `--dtype bfloat16 --quantization mistral_bf16_mxfp4_mxfp8_routed_experts --kv-cache-dtype bfloat16` | Section 3. |
| `--max-model-len 131072 --gpu-memory-utilization 0.96 --max-num-batched-tokens 4096` | The largest context that fits with MTP and CUDA graphs (section 7). |
| `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` | The checkpoint's own MTP layer, as the model card runs it. |
| `--attention-config '{"sparse_mla_prefill_workspace_factor": 2}'`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256` | Smaller indexer prefill workspace and profiling peak. |
| `--override-generation-config '{"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}'` | Mistral's recommended sampling as the server default. |
| `--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice` | Reasoning in `message.reasoning`, OpenAI-style tool calls. |

Backends the server reports: `MarlinExperts [w=mxfp4]` x28, `MISTRAL_SPARSE_MQA [kv_cache=bfloat16]` x8, `DEEPSEEK_V32_INDEXER` x8 (decode top-k "persistent"), `GDN_ATTN` x32 (FLA), vision `FLASH_ATTN` x30, all other linears unquantized BF16. Startup lines for every launch are in `results/startup_lines.txt`.

KV cache per token at TP4: 9 sparse-MQA layers (8 plus the MTP layer) at 1,024 bytes and 9 indexer caches at 256 bytes, about 91,400 tokens per GiB per GPU. The 32 GDP layers keep a fixed-size state per request.

### Using it

OpenAI-compatible at `http://<host>:8000/v1`, model id `nemochonk-nano`. Mistral recommends `temperature 1.0`, `top_p 1.0`, `min_p 0.005` (the scripts make these the server defaults) and setting `reasoning_effort` explicitly. Through the Mistral tokenizer path, `reasoning_effort` accepts `low`, `high` and `max` only, and `chat_template_kwargs` is rejected.

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemochonk-nano",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
  "reasoning_effort": "low"}'
```

## 5. Test harness (`eval/`)

All scripts talk to `$NANO_URL` (default `http://localhost:8000`) and use the standard library only, except `checks.py` (Pillow, for the vision test image).

| Script | What it measures |
|---|---|
| `checks.py` | 17 functional checks: chat (math, code, plain), 9 tool-calling cases (auto, forced function, `required`, two parallel calls, no tool needed, `tool_choice: none`, tool-result follow-up, streaming), reasoning effort `none` (must return HTTP 400), `low`, `high`, `max`, and vision (a generated image with shapes and text). |
| `gsm8k.py` + `gsm8k50.json` | The first 50 GSM8K test items, temp 0, `reasoning_effort: low`, 8 at a time. |
| `bench_categories_mistral.py` | Real-prompt speed and auto-graded quality: 8 categories (coding with hidden tests, reasoning, JSON, HTML, prose, narrative, summary, format), streaming. `--per-cat N` keeps N prompts per category. Sends `reasoning_effort` instead of `chat_template_kwargs`. |
| `bench.sh` | The speed runs behind section 6: C1 and C4 at temp 0, plus C1 at temp 0.3 with MTP; 2 prompts per category, 600-token cap. MTP acceptance from the server log. |
| `prefill.py` | Cold prefill: unique prompts of a given length, `max_tokens 1`, request wall time. |
| `wall.py` | End to end: one 1,000-token essay at temp 0, 0.3 and 1.0, tokens divided by wall time including TTFT. |
| `kl.py` + `kl_prompts50.json` | Logit agreement against a reference server (`gen`, `score`, `cmp`). Not run on the 3090 yet. |
| `needle.py` | Long-context retrieval: a code hidden at a given depth in N tokens of filler. Not run yet. |
| `quick.py` | One request, prints reasoning and content. |

```bash
NANO_URL=http://localhost:8000 python3 eval/checks.py
python3 eval/gsm8k.py eval/gsm8k50.json /tmp/gsm8k.json low
eval/bench.sh results/mine ~/nemochonk/logs/serve.log mtp     # the server's log file, for MTP acceptance
python3 eval/prefill.py 8192 32768 100000
python3 eval/wall.py
```

What the bench numbers mean:

- **Decode tok/s** = (completion tokens - 1) / (last token time - first token time), per request; the tables show the median over the prompts. Reasoning tokens count (`low` effort used 37 to 51 reasoning tokens on the bat-and-ball check).
- **TTFT** = time to the first streamed token, reasoning or content.
- **4-user aggregate** = all completion tokens in a batch of 4 different prompts divided by that batch's wall time; median over the batches.
- **MTP acceptance length** = 1 + accepted / (drafted / 3), from vLLM's `SpecDecoding metrics` log lines during the run.
- **Auto score** checks each answer where it can be checked. It is 0.812 to 0.938 here; every item below 1.00 is one of the longer prose and story prompts cut off at the 600-token cap while still reasoning.
- The summary prompts read five documents from a `bench-docs/` folder at the repo root. We do not ship any; without them the prompt says "(document missing)", which is how these runs were made.

## 6. Results

16 prompts (2 per category), 600-token cap, `reasoning_effort: low`, temp 0 unless noted. Raw logs: `results/`.

| | Eager, no MTP | CUDA graphs, no MTP | **CUDA graphs + MTP 3** |
|---|---|---|---|
| Script | `serve_eager.sh` | `serve_nomtp_262k.sh` with `MAXLEN=131072` | `serve_mtp_131k.sh` |
| Context | 262,144 | 131,072 | 131,072 |
| KV pool (tokens) | 270,347 | 316,204 (318,045 at 262K) | 170,225 |
| Decode, 1 user | 14.2 | 107.2 | **162.2** |
| Decode, 1 user, temp 0.3 | | | 161.0 |
| Decode per user, 4 users | 13.9 | 80.0 | 108.0 |
| Aggregate, 4 users | 23.9 | 138.5 | 151.8 |
| End to end, 1,000-token essay (temp 0 / 0.3 / 1.0) | | 101.6 / 100.2 / 100.2 | 114.2 / 118.7 / 94.1 |
| TTFT median, 1 user / 4 users | 0.58 / 1.66 s | 0.51 / 1.59 s | 0.45 / 1.46 s |
| Cold prefill, 8K / 32K / 100K tokens | | | 3,009-3,069 / 2,998-3,334 / 3,305-3,310 tok/s |
| MTP acceptance length (C1 / C4 / C1 temp 0.3) | | | 2.36 / 2.30 / 2.38 |
| GSM8K-50 | 49/50 (75 s) | | 49/50 (22 s) |
| Functional checks | 17/17 | | 17/17 |
| Bench auto score, 1 user | 0.812 | 0.812 | 0.812 |

- The 262K no-MTP launch was started and checked (KV pool 318,045 tokens, 1.21 requests of 262K) but not benchmarked; the no-MTP numbers are from the same flags at 131K.
- MTP is worth 1.5x on the mixed bench (code, JSON and format accept best), about 1.15x on long prose (the essay at temp 0 and 0.3), and is slower than no MTP at temp 1.0 (94.1 vs 100.2 tok/s end to end).
- The one GSM8K miss is the same item in every run: item 12, answered 12, expected 13. The DGX Spark runs miss the same item.
- Every patched path (Marlin MXFP4 with the clamped ReLU^2, the BF16 indexer with persistent top-k, BF16 sparse MQA, breakable CUDA graphs, MTP) ran correctly the first time on the GPUs.

## 7. Known limits

- **262K context with MTP does not fit.** With MTP and CUDA graphs, profiling reports 2.27 GiB "allocated at peak" for transient activations. At 262K and `gpu-memory-utilization 0.96` that leaves 1.82 GiB for KV, and one 262K request needs 2.86 GiB (vLLM's estimated maximum: 165,504 tokens). The peak did not move when we halved `max-num-batched-tokens` (8192 to 4096) or `max-model-len` (262K to 131K), and it is not the vision encoder; we have not found its source yet. Untested levers: `--limit-mm-per-prompt '{"image": 0}'` (frees the 0.83 GiB of vision weights per GPU for a text-only lane) or a torch memory snapshot of the profiling run. Today: 131K with MTP, or 262K without.
- **Reasoning cannot be switched off.** `reasoning_effort: "none"` returns HTTP 400: through the Mistral tokenizer path only `low`, `high` and `max` are accepted (the model's `tekken.json` settings), and `chat_template_kwargs` is rejected. `low` is the cheapest.
- **All-reduce goes through NCCL.** vLLM's custom all-reduce turns itself off ("not supported on more than two PCIe-only GPUs") because the two NVLink pairs meet over PCIe; symmetric-memory and FlashInfer all-reduce are off on sm_86 with 4 ranks.
- **One-time JIT stalls.** `_bf16_paged_mqa_logits_kernel` and `BuildPrefillChunkMetadataKernel` compile on first use, so the first request that needs them is slow (likely the 3.87 s TTFT on the first request of the no-MTP bench).
- **MTP with sparse MQA rebuilds draft metadata eagerly** (vLLM logs "cannot update draft decode metadata in place").
- **Not tested yet:** KL / top-1 agreement against a reference (GSM8K and the checks match the DGX Spark, which runs FP8 indexer and KV), long-context retrieval (`eval/needle.py`), image-heavy prompts beyond the one vision check, more than 4 concurrent users.

Next to try: a custom all-reduce for two NVLink pairs over PCIe, a W8A16 Marlin lm_head (fewer bytes per token; Ampere has no FP8 math), warming the two JIT kernels at startup, and the 262K + MTP fit.

## 8. How the patches were checked before GPU time

`tools/` holds the CPU-only checks (run with `CUDA_VISIBLE_DEVICES=""`):

| Script | What it checked |
|---|---|
| `cpu_config_check.py`, `cpu_cli_check.py` | The TP4 engine config (with and without MTP) resolves: BF16 KV, block 64, BF16 indexer, flattened MTP decode, breakable CUDA graphs. |
| `cpu_model_check.py` | The model builds on the meta device as TP rank 0: 28 MoE layers on Marlin, sparse MQA x8, GDP x32, indexer x8. The checkpoint headers (60,861 tensors, 63.3 GB) stream through `load_weights` with no shape errors. |
| `cpu_indexer_interp_test.py`, `cpu_indexer_orchestration_test.py` | The new indexer kernels and the clamped ReLU^2 match torch references under `TRITON_INTERPRET=1`; top-k orchestration matches brute force on 224/224 tokens. |
| `sm86_compile_check.py` | 114 Triton kernel variants compile for sm_86, at most 43 KB of shared memory. |
| `cpu_kv_plan.py` | vLLM's own KV plan for target + MTP: about 91,400 tokens per GiB per GPU. |
| `fatbin_archs.py`, `header_sizes.py` | Which GPU archs the precompiled `.so` files carry; checkpoint tensor sizes by type. |

## 9. Files

```
patches/BASE_COMMIT            fork commit the patches are made against
patches/00-all-sm8x.diff       01..04 together (what install.sh applies)
patches/01..04-*.diff          one change each; patches/README.md has a note per patch
scripts/install.sh             fork + patches + uv venv
scripts/serve_mtp_131k.sh      recommended launch
scripts/serve_nomtp_262k.sh    full 262K context, no MTP
scripts/serve_eager.sh         debugging launch
scripts/stop.sh
scripts/weights.sha256         sha256 of the 4 weight shards and tekken.json (match Hugging Face)
eval/                          test harness (section 5)
tools/                         CPU-only pre-GPU checks (section 8)
results/                       eager_nomtp/, graphs_nomtp_131k/, graphs_mtp3_131k/, startup_lines.txt
```

Paths in the logs were made generic (`$MODEL_DIR`). The per-prompt JSON outputs of the bench are not included.

## Credits

- [Mistral AI](https://mistral.ai) for Mistral 5 Nano and the [NemoChonk vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) (Apache-2.0); NVIDIA, Mistral's pretraining partner on this model.
- The [vLLM](https://github.com/vllm-project/vllm) project (Apache-2.0).
- [Marlin](https://github.com/IST-DASLab/marlin) (W4A16 on Ampere), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (GDP recurrence), [Triton](https://github.com/triton-lang/triton), [FlashInfer](https://github.com/flashinfer-ai/flashinfer).
- [GSM8K](https://github.com/openai/grade-school-math) (Cobbe et al., 2021) for the first 50 test items in `eval/gsm8k50.json`.

## License

Our patches, scripts and harness are Apache-2.0 (`LICENSE`), the same license as vLLM and Mistral's fork, since the patches modify that fork. See `NOTICE`. This repo contains no model weights; the weights are under the Mistral 5 Ecosystem Open-Weight License, reproduced in `MODEL_LICENSE.md`.
