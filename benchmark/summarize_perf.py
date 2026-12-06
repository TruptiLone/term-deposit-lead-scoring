"""Turn perf_analyzer logs into a results table and a chart.

    python3 benchmark/summarize_perf.py      # from the repo root, after run_perf_analyzer.sh

Writes benchmark/perf_results/summary.md, summary.json and perf_analyzer.png.
"""
import json
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "perf_results"
LABEL = {"lead_scorer": "batching on", "lead_scorer_nobatch": "batching off"}


def grab(pattern, text, cast=float):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else None


rows = []
for log in sorted(RESULTS.glob("*_c*.log")):
    model, c = re.match(r"(.+)_c(\d+)\.log", log.name).groups()
    t = log.read_text()
    if "Throughput:" not in t:
        continue
    infer, execs = grab(r"Inference count: (\d+)", t, int), grab(r"Execution count: (\d+)", t, int)
    rows.append({
        "model": model, "mode": LABEL.get(model, model), "concurrency": int(c),
        "throughput": grab(r"Throughput: ([\d.]+) infer/sec", t),
        "p50_ms": grab(r"p50 latency: (\d+) usec", t) / 1000,
        "p95_ms": grab(r"p95 latency: (\d+) usec", t) / 1000,
        "p99_ms": grab(r"p99 latency: (\d+) usec", t) / 1000,
        "queue_ms": grab(r"queue (\d+) usec", t) / 1000,
        "compute_ms": grab(r"compute infer (\d+) usec", t) / 1000,
        "avg_batch": round(infer / execs, 1) if infer and execs else None,
    })
rows.sort(key=lambda r: (r["model"] != "lead_scorer", r["concurrency"]))
if not rows:
    raise SystemExit("No results found. Run benchmark/run_perf_analyzer.sh first.")

lines = [
    "| Mode | Concurrency | Req/s | p50 ms | p95 ms | p99 ms | Queue ms | Compute ms | Avg batch |",
    "|---|---|---|---|---|---|---|---|---|",
]
for r in rows:
    lines.append(f"| {r['mode']} | {r['concurrency']} | {r['throughput']:,.0f} | {r['p50_ms']:.2f} | "
                 f"{r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['queue_ms']:.2f} | {r['compute_ms']:.2f} | "
                 f"{r['avg_batch']} |")

on = {r["concurrency"]: r for r in rows if r["model"] == "lead_scorer"}
off = {r["concurrency"]: r for r in rows if r["model"] == "lead_scorer_nobatch"}
gains = []
for c in sorted(set(on) & set(off)):
    g = on[c]["throughput"] / off[c]["throughput"] - 1
    gains.append(f"| {c} | {off[c]['throughput']:,.0f} | {on[c]['throughput']:,.0f} | {g:+.0%} | "
                 f"{off[c]['p99_ms']:.1f} -> {on[c]['p99_ms']:.1f} |")

md = ["## perf_analyzer results", "", *lines]
if gains:
    md += ["", "### Batching on vs off", "",
           "| Concurrency | Off req/s | On req/s | Throughput change | p99 ms (off -> on) |",
           "|---|---|---|---|---|", *gains]
(RESULTS / "summary.md").write_text("\n".join(md) + "\n")
(RESULTS / "summary.json").write_text(json.dumps(rows, indent=1))
print("\n".join(md))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("\n(matplotlib not installed, skipping the chart)")
    raise SystemExit

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
for model, color in (("lead_scorer", "#2a6fdb"), ("lead_scorer_nobatch", "#d9822b")):
    pts = sorted((r["concurrency"], r) for r in rows if r["model"] == model)
    if not pts:
        continue
    xs = [c for c, _ in pts]
    a1.plot(xs, [r["throughput"] for _, r in pts], "o-", color=color, label=LABEL[model])
    a2.plot(xs, [r["p99_ms"] for _, r in pts], "o-", color=color, label=LABEL[model])
for ax, title, ylab in ((a1, "Throughput", "requests / second"), (a2, "Tail latency (p99)", "ms")):
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({r["concurrency"] for r in rows}))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("concurrent requests (1 customer each)")
    ax.set_ylabel(ylab)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("Triton lead scorer, perf_analyzer: dynamic batching on vs off")
fig.tight_layout()
fig.savefig(RESULTS / "perf_analyzer.png", dpi=130)
print(f"\nchart: {RESULTS / 'perf_analyzer.png'}")
