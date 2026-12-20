#!/usr/bin/env bash
# HexEngine v2 vs llama.cpp benchmark: tg64, pp512 and perplexity on the same GGUF & corpus.
# Usage: MODELS=/path/to/ggufs LLAMA_BIN=/path/to/llama.cpp/bin tools/bench_vs_llamacpp.sh [llama1b|qwen25|qwen3 ...]
# Results go to stdout and $OUT/<date>.md. Runs are sequential with cool-downs.
set -u
V2=$(cd "$(dirname "$0")/.." && pwd)
MODELS=${MODELS:-"${HEX2_MODELS_DIR:-$HOME/models}"}
HEX2=${HEX2:-"${HEX2_CACHE_DIR:-$HOME/.cache/hexengine/v2_models}"}
PPLD=${PPLD:-"$HOME/.cache/hexengine/v2_ppl"}
LB=${LLAMA_BIN:-"$(dirname "$(command -v llama-bench 2>/dev/null || echo /usr/local/bin/llama-bench)")"}
OUT=${BENCH_OUT:-"$HOME/.cache/hexengine/v2_bench"}; mkdir -p "$OUT"; RES="$OUT/$(date +%Y%m%d-%H%M).md"
export ADSP_LIBRARY_PATH="$V2/dsp/out"

declare -A GGUF=([llama1b]=Llama-3.2-1B-Instruct-Q4_0.gguf [qwen25]=qwen2.5-1.5b-instruct-q4_k_m.gguf [qwen3]=Qwen3-8B-Q4_K_M.gguf)
declare -A H2=([llama1b]=llama1b.hex2 [qwen25]=qwen25_1p5b.hex2 [qwen3]=qwen3_8b.hex2)
declare -A PROMPT=([llama1b]=prompt_llama.txt [qwen25]=prompt_qwen_chat.txt [qwen3]=prompt_qwen3_chat.txt)
declare -A IDS=([llama1b]=ids.txt [qwen25]=ids_qwen25.txt [qwen3]=ids_qwen3.txt)
declare -A CHUNKS=([llama1b]=16 [qwen25]=16 [qwen3]=4)

maxtemp() { local m=0 t; for z in /sys/class/thermal/thermal_zone*/temp; do t=$(<"$z"); ((t > m)) && m=$t; done; echo $((m / 1000)); }
cool() { local n=0; while (( $(maxtemp) > 62 && n < 120 )); do sleep 2; n=$((n + 1)); done; }
v2() { local m=$1; shift; env "$@" "$V2/host/hex2_main" "$HEX2/${H2[$m]}" "$MODELS/${GGUF[$m]}" 64; }

{
echo "# v2 vs llama.cpp ($(date '+%F %T'))"
for m in "${@:-llama1b qwen25 qwen3}"; do
  for m1 in $m; do
    g="$MODELS/${GGUF[$m1]}"
    echo; echo "## $m1 (${GGUF[$m1]})"
    cool; echo "llama.cpp llama-bench -t 12:"
    LD_LIBRARY_PATH=$LB "$LB/llama-bench" -m "$g" -p 512 -n 64 -t 12 -r 3 2>/dev/null | grep -E 'pp512|tg64'
    for r in 1 2 3; do cool; echo -n "v2 tg64 run $r: "
      v2 "$m1" HEX2_PROMPT_IDS="$PPLD/${PROMPT[$m1]}" 2>&1 | grep -oE '[0-9.]+ tok/s' | tail -1; done
    cool; echo -n "v2 "; v2 "$m1" HEX2_PROMPT_IDS="$PPLD/${IDS[$m1]}" HEX2_BENCH_PP=512 2>&1 | grep -E '^pp512'
    cool; echo -n "llama.cpp PPL (${CHUNKS[$m1]} chunks): "
    LD_LIBRARY_PATH=$LB "$LB/llama-perplexity" -m "$g" -f "$PPLD/corpus.txt" -c 512 --chunks "${CHUNKS[$m1]}" -t 12 2>&1 | grep -oE 'PPL = [0-9.]+ \+/- [0-9.]+'
    cool; echo -n "v2 PPL (${CHUNKS[$m1]} chunks, M=1): "
    v2 "$m1" HEX2_PPL="$PPLD/${IDS[$m1]}" HEX2_PPL_CHUNKS="${CHUNKS[$m1]}" 2>&1 | grep -oE 'PPL = [0-9.]+ \+/- [0-9.]+'
    cool; echo -n "v2 PPL (${CHUNKS[$m1]} chunks, M=64 prefill for first half): "
    v2 "$m1" HEX2_PPL="$PPLD/${IDS[$m1]}" HEX2_PPL_CHUNKS="${CHUNKS[$m1]}" HEX2_PPL_PREFILL=1 2>&1 | grep -oE 'PPL = [0-9.]+ \+/- [0-9.]+'
    echo "max temp after: $(maxtemp) C"
  done
done
} 2>&1 | tee "$RES"
echo "saved $RES"
