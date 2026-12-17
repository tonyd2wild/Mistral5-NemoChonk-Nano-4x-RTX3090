"""Parse the exact `vllm serve` argv with vLLM's own CLI parser and resolve the
engine config on CPU (no GPU). Usage: cpu_cli_check.py <serve args...>"""
import sys
from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.engine.arg_utils import EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser

parser = make_arg_parser(FlexibleArgumentParser())
argv = sys.argv[1:]
if argv and not argv[0].startswith("-"):
    argv = ["--model", argv[0]] + argv[1:]   # `vllm serve <model>` positional, as the serve subcommand maps it
args = parser.parse_args(argv)
validate_parsed_serve_args(args)
ea = EngineArgs.from_cli_args(args)
ea.distributed_executor_backend = "mp"   # no GPUs visible here
cfg = ea.create_engine_config()
mc, cc, sc = cfg.model_config, cfg.cache_config, cfg.scheduler_config
print("model", mc.model, "dtype", mc.dtype, "max_model_len", mc.max_model_len, "quant", mc.quantization)
print("tp", cfg.parallel_config.tensor_parallel_size, "kv", cc.cache_dtype, "block", cc.block_size, "gmu", cc.gpu_memory_utilization)
print("seqs", sc.max_num_seqs, "batched", sc.max_num_batched_tokens)
print("spec", cfg.speculative_config.method if cfg.speculative_config else None,
      cfg.speculative_config.num_speculative_tokens if cfg.speculative_config else None)
print("prefill workspace factor", cfg.attention_config.sparse_mla_prefill_workspace_factor)
print("gen override", mc.override_generation_config, "| limit_mm", mc.multimodal_config.limit_per_prompt if mc.multimodal_config else None)
print("compilation mode", cfg.compilation_config.mode, "cudagraph", cfg.compilation_config.cudagraph_mode)
print("served name", mc.served_model_name, "| tool parser", args.tool_call_parser, "| reasoning parser", args.reasoning_parser,
      "| auto tool", args.enable_auto_tool_choice, "| port", args.port)
print("CLI OK")
