"""Write benchmark/perf_input.json: 200 realistic customers for perf_analyzer.

perf_analyzer sends random numbers by default. Our model expects one-hot columns, so we
build valid customers the same way the gateway does and save the 50-number rows.

    python benchmark/make_perf_input.py      # from the repo root
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gateway"))
import app as gw  # noqa: E402
from bench import make_customers  # noqa: E402

rows = [gw.encode(gw.Customer(**c)) for c in make_customers(200, seed=7)]
data = {"data": [{"input": {"content": row, "shape": [len(row)]}} for row in rows]}
out = HERE / "perf_input.json"
out.write_text(json.dumps(data))
print(f"wrote {out} ({len(rows)} customers x {len(rows[0])} features)")
