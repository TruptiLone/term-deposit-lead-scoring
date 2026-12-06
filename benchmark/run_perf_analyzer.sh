#!/usr/bin/env bash
# Load-test Triton directly with NVIDIA perf_analyzer: dynamic batching on vs off.
# The LLM is not involved; this measures only the lead-scoring model on Triton.
#
#   bash benchmark/run_perf_analyzer.sh            # from the repo root, Triton running on :8000
#   LEVELS="1 8 32" bash benchmark/run_perf_analyzer.sh
#
# Each request carries ONE customer (-b 1), like real traffic; batching happens inside Triton.
# Results: benchmark/perf_results/<model>_c<N>.csv, then run summarize_perf.py.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f benchmark/perf_input.json ] || python3 benchmark/make_perf_input.py

# perf_analyzer's pip wheel needs Linux with glibc 2.39+ (Ubuntu 24.04 or newer).
# Codespaces' default image is older, so if it is missing we run it inside an Ubuntu 24.04
# container (about 1 minute the first time). Set PERF_ANALYZER to use your own binary.
if [ -z "${PERF_ANALYZER:-}" ] && ! command -v perf_analyzer >/dev/null 2>&1; then
  GLIBC="$(ldd --version | head -1 | grep -oE '[0-9]+\.[0-9]+$')"
  if python3 -c "import sys; sys.exit(0 if tuple(map(int, '$GLIBC'.split('.'))) >= (2, 39) else 1)"; then
    echo "== Installing perf_analyzer with pip =="
    python3 -m pip install -q perf-analyzer
  elif command -v docker >/dev/null 2>&1; then
    echo "== glibc $GLIBC is too old for perf_analyzer; running it inside Ubuntu 24.04 (Docker) =="
    exec docker run --rm --network host -e LEVELS -e MODELS -v "$PWD":/w -w /w ubuntu:24.04 bash -c \
      "apt-get update -qq >/dev/null && apt-get install -y -qq python3-pip >/dev/null 2>&1 && \
       pip install -q --break-system-packages perf-analyzer 2>/dev/null && \
       PERF_ANALYZER=perf_analyzer bash benchmark/run_perf_analyzer.sh"
  else
    echo "perf_analyzer needs glibc 2.39+ or Docker, and this machine has neither."
    echo "Use the Python load test instead: python3 benchmark/bench.py --target triton --models lead_scorer lead_scorer_nobatch"
    exit 1
  fi
fi
PA="${PERF_ANALYZER:-perf_analyzer}"
LEVELS="${LEVELS:-1 4 8 16 32 64}"
MODELS="${MODELS:-lead_scorer lead_scorer_nobatch}"
OUT=benchmark/perf_results
mkdir -p "$OUT"

for model in $MODELS; do
  for c in $LEVELS; do
    echo "== $model, $c concurrent requests =="
    "$PA" -m "$model" -u localhost:8000 -i http -b 1 \
      --input-data benchmark/perf_input.json \
      --concurrency-range "$c:$c" \
      --measurement-interval 5000 --stability-percentage 10 --max-trials 10 \
      -f "$OUT/${model}_c${c}.csv" --verbose-csv \
      > "$OUT/${model}_c${c}.log" 2>&1 || { echo "   failed, see $OUT/${model}_c${c}.log"; tail -5 "$OUT/${model}_c${c}.log"; continue; }
    grep -E "Throughput:|p99 latency|Avg request latency" "$OUT/${model}_c${c}.log" | sed 's/^/   /'
  done
done
echo "Done. Now run: python3 benchmark/summarize_perf.py"
