#!/usr/bin/env bash
# Stop the NemoChonk Nano server started by one of the serve_*.sh scripts (SIGINT, clean shutdown).
# The [v] keeps pkill from matching its own command line (e.g. when run over ssh).
pkill -INT -f "[v]env/bin/vllm serve" || { echo "not running"; exit 0; }
for _ in $(seq 1 30); do
  pgrep -f "[v]env/bin/vllm serve" >/dev/null || { echo "stopped"; exit 0; }
  sleep 2
done
echo "still running after 60 s; check: pgrep -af 'vllm serve'"
