#!/usr/bin/env bash
# Stop everything started by start_demo_cpu.sh.
PATTERNS=("ui/app.py" "uvicorn app:app" "llm/cpu_server.py" "serving/pytriton_server.py" "tritonserver" "triton_python_backend_stub")
for p in "${PATTERNS[@]}"; do pkill -f "$p" 2>/dev/null; done
sleep 3
# Triton can outlive its parent and keep ports 8000-8002 busy, so force-stop anything left.
for p in "${PATTERNS[@]}"; do pkill -9 -f "$p" 2>/dev/null; done
echo "stopped"
