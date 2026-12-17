#!/bin/bash
# bench.sh <out-dir> <server-log> <mtp|nomtp>
# Speed runs used for the 3090 tables: 16 prompts (2 per category), max 600 tokens, reasoning effort low,
# C1 and C4 at temp 0, plus C1 at temp 0.3 with MTP. MTP acceptance is read from the server log.
#   NANO_URL=http://localhost:8000 eval/bench.sh results/mine ~/nemochonk/logs/serve.log mtp
OUT=$1; LOG=$2; M=$3
NANO_URL=${NANO_URL:-http://localhost:8000}
EVAL=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$OUT" results          # bench_categories_mistral.py writes results/categories_*.json under the cwd
B="python3 $EVAL/bench_categories_mistral.py $NANO_URL nemochonk-nano"
acc() { tail -n +"$1" "$LOG" | grep "SpecDecoding metrics" | sed -E "s/.*Accepted: ([0-9]+) tokens, Drafted: ([0-9]+) tokens.*/\1 \2/" |
  awk '{a+=$1; d+=$2} END {if (d>0) printf "MTP accepted %d / drafted %d = %.3f, mean acceptance length %.2f\n", a, d, a/d, 1+a/(d/3); else print "no MTP metrics"}'; }
run() { local tag=$1; shift; local l0; l0=$(wc -l < "$LOG")
  $B "3090-$M" "$@" --per-cat 2 --max-tokens 600 --tag "$tag" > "$OUT/bench_${M}_$tag.txt" 2>&1
  grep "done:" "$OUT/bench_${M}_$tag.txt"; [ "$M" = mtp ] && acc $((l0+1)) | tee -a "$OUT/bench_${M}_$tag.txt"; }
echo "== $OUT $M $(date +%T)"
run c1t0 --concurrency 1 --temp 0
run c4t0 --concurrency 4 --temp 0
[ "$M" = mtp ] && run c1t03 --concurrency 1 --temp 0.3 --min-p 0.005
echo "== done $(date +%T)"
