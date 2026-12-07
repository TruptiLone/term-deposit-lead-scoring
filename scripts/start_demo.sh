#!/usr/bin/env bash
# Start Triton (PyTriton, no Docker needed) and the FastAPI gateway on CPU.
# Made for GitHub Codespaces; works on any Linux machine with Python 3.10 to 3.12.
#
#   bash scripts/start_demo.sh        # from the repo root
#   bash scripts/stop_demo.sh         # stop everything
#
# Logs go to logs/<name>.log. First run: about 2 minutes for installs.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

# 1. One virtual environment (PyTriton needs numpy<2).
if [ ! -x .venv/bin/python ]; then
  echo "== Creating .venv and installing packages (first run only) =="
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r serving/requirements.txt -r gateway/requirements.txt
fi
PY="$PWD/.venv/bin/python"

wait_for() {  # name url seconds
  for _ in $(seq 1 "$3"); do
    if curl -sf -o /dev/null "$2"; then echo "   $1 is ready"; return 0; fi
    sleep 1
  done
  echo "   $1 did not start. Last lines of logs/$1.log:"; tail -20 "logs/$1.log"; exit 1
}

bash scripts/stop_demo.sh >/dev/null 2>&1 || true

echo "== 2. Triton (PyTriton) on :8000 =="
nohup "$PY" serving/pytriton_server.py > logs/triton.log 2>&1 &
wait_for triton http://localhost:8000/v2/health/ready 120

echo "== 3. Gateway on :8080 =="
(cd gateway && TRITON_URL=http://localhost:8000 \
  nohup "$PY" -m uvicorn app:app --host 0.0.0.0 --port 8080 > ../logs/gateway.log 2>&1 &)
wait_for gateway http://localhost:8080/health 60
curl -s localhost:8080/health; echo

echo
echo "All running. Try:"
echo "  curl -s -X POST localhost:8080/score -H 'Content-Type: application/json' -d @gateway/sample_customer.json"
echo "  bash benchmark/run_perf_analyzer.sh"
echo "Stop everything with: bash scripts/stop_demo.sh"
