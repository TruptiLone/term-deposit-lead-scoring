#!/usr/bin/env bash
# Start the whole demo on CPU, without Docker: Triton (PyTriton), the CPU LLM explainer,
# the FastAPI gateway and the Gradio page. Made for GitHub Codespaces; works on any Linux
# machine with Python 3.10 to 3.12.
#
#   bash scripts/start_demo_cpu.sh        # from the repo root
#   bash scripts/stop_demo.sh             # stop everything
#
# Logs go to logs/<name>.log. First run: about 5 minutes (installs + 1 GB model download).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

# 1. One virtual environment for everything (PyTriton needs numpy<2; the rest is fine with it).
if [ ! -x .venv/bin/python ]; then
  echo "== Creating .venv and installing packages (first run only) =="
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/pip install -q -r serving/requirements.txt -r gateway/requirements.txt \
      -r ui/requirements.txt -r llm/requirements-cpu.txt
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

# A fresh key each run; the LLM server rejects requests without it.
LLM_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(16))')"

echo "== 2. Triton (PyTriton) on :8000 =="
nohup "$PY" serving/pytriton_server.py > logs/triton.log 2>&1 &
wait_for triton http://localhost:8000/v2/models/lead_scorer/ready 120

echo "== 3. LLM explainer (CPU fallback, Qwen2.5-0.5B) on :8100 =="
LLM_API_KEY="$LLM_KEY" nohup "$PY" llm/cpu_server.py > logs/llm.log 2>&1 &
wait_for llm http://localhost:8100/health 900

echo "== 4. Gateway on :8080 =="
(cd gateway && TRITON_URL=http://localhost:8000 VLLM_URL=http://localhost:8100 \
  VLLM_API_KEY="$LLM_KEY" VLLM_TIMEOUT=120 \
  nohup "$PY" -m uvicorn app:app --host 0.0.0.0 --port 8080 > ../logs/gateway.log 2>&1 &)
wait_for gateway http://localhost:8080/health 60
curl -s localhost:8080/health; echo

echo "== 5. Gradio page on :7860 =="
GATEWAY_URL=http://localhost:8080 nohup "$PY" ui/app.py > logs/ui.log 2>&1 &
wait_for ui http://localhost:7860/ 60

echo
echo "All running. Open the PORTS tab and click the globe icon next to port 7860."
echo "Stop everything with: bash scripts/stop_demo.sh"
