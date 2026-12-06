# Term-Deposit Lead Scoring

A bank phones customers about a term deposit, and only about 12% say yes. This project takes a customer's profile, predicts how likely they are to say yes, and serves that prediction the way a production system would: a model server, an API in front of it, load testing, and an LLM that writes a short plain-English note for each score.

**What I built**

- Trained a scikit-learn model and exported it to **ONNX**.
- Served it with **NVIDIA Triton Inference Server** in Docker, with dynamic batching.
- Put a **FastAPI** gateway in front that accepts a customer as normal JSON and returns a probability and a "call" or "skip" decision.
- Wrote an async **benchmark** and measured what dynamic batching does to latency and throughput.
- Added an `/explain` endpoint that asks an LLM served by **vLLM** for a short note on each score, with a CPU fallback when there is no GPU.
- Built a **Gradio** web page to try it: fill in a customer, get the score and the note.

> **Status:** model, Triton serving, gateway and benchmark are done and measured. `/explain`, the CPU LLM fallback and the Gradio page are covered by tests with fake servers (`tests/`) and were run end to end on CPU (real ONNX model on Triton via PyTriton). The vLLM server has been run on a Colab T4 GPU; `notebooks/03_full_demo_colab.ipynb` runs the whole stack there in one go.

## How it works

```mermaid
flowchart LR
    U["Gradio page<br/>(ui/app.py)"] --> A
    A["Customer JSON"] --> B["FastAPI gateway<br/>validate, one-hot encode,<br/>apply threshold"]
    B --> C["NVIDIA Triton<br/>ONNX model<br/>dynamic batching"]
    C --> B
    B --> D["Probability +<br/>call / skip"]
    B -. "/explain only" .-> E["vLLM server (GPU, Colab T4)<br/>or CPU fallback"]
    E -.-> B
```

- **Gateway** (`gateway/app.py`): checks the input, turns words like `job: management` into the 50 numbers the model was trained on, calls Triton, and applies the tuned decision threshold. It rejects the `duration` field on purpose (see below).
- **Triton** (`model_repository/`): runs `model.onnx`. `lead_scorer` has dynamic batching on; `lead_scorer_nobatch` is the same model with it off, for comparison.
- **vLLM** (optional): serves a small open model that writes two sentences about a score. Scoring never depends on it: if the LLM is down, `/explain` still returns the score.
- **CPU fallback** (`llm/cpu_server.py`): when there is no GPU, a small FastAPI server runs `Qwen2.5-0.5B-Instruct` with Hugging Face Transformers and answers the same OpenAI-style `/v1/chat/completions` call. The gateway does not know or care which one it is talking to.
- **Gradio page** (`ui/app.py`): a form for one customer that calls the gateway's `/explain` and shows the score, call/skip, the LLM note and timings. It only talks to the gateway.

## Run the full demo with the Gradio page

Pick one route. Both start the same four pieces: Triton, the LLM explainer, the gateway and the Gradio page.

### Route A: Google Colab (recommended, real vLLM on a free GPU)

1. Open [`notebooks/03_full_demo_colab.ipynb`](notebooks/03_full_demo_colab.ipynb) in Colab (File > Open notebook > GitHub, paste this repo's URL).
2. Runtime > Change runtime type > **T4 GPU**.
3. Run the cells one by one. Step 9 prints a public `https://....gradio.live` link: open it.
4. Step 10 stops the LLM to show that scoring still works without it.

Colab cannot run Docker, so Triton runs through **PyTriton** (`serving/pytriton_server.py`), a pip package that ships the real Triton server binary with the same HTTP API. No GPU? The notebook switches to the CPU fallback by itself.

### Route B: GitHub Codespaces (CPU only, one command)

1. Code > Codespaces > Create codespace on `main`.
2. In the terminal:
   ```bash
   bash scripts/start_demo_cpu.sh
   ```
   The first run takes about 5 minutes (packages plus a 1 GB model download). It uses PyTriton instead of the 15 GB Triton Docker image, so it fits on a small Codespace disk.
3. When it says `All running`, open the **PORTS** tab and click the globe next to port **7860**.
4. Stop with `bash scripts/stop_demo.sh`. Logs are in `logs/`.

On a 2-core Codespace the CPU model takes roughly 10 to 30 seconds per note; the score itself still comes back in milliseconds.

### Tests

```bash
python3 -m pip install -r gateway/requirements.txt pytest
python3 -m pytest tests -q
```

The tests use fake Triton and fake LLM servers, so they need no Docker, GPU or model download. They cover `/score`, `/explain` with the LLM up, down and not configured, `/health`, and input validation.

## Quick start

Requires Docker (GitHub Codespaces works well).

**1. Start Triton** (from the repo root):

```bash
docker run --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $PWD/model_repository:/models \
  nvcr.io/nvidia/tritonserver:24.08-py3 \
  tritonserver --model-repository=/models
```

Wait for `lead_scorer` and `lead_scorer_nobatch` to show `READY`. Health check (expect `200`):

```bash
curl -s -o /dev/null -w "%{http_code}\n" localhost:8000/v2/health/ready
```

**2. Start the gateway** (second terminal):

```bash
cd gateway
python3 -m pip install -r requirements.txt
uvicorn app:app --port 8080
```

**3. Score a customer** (third terminal, from the repo root):

```bash
curl -s -X POST localhost:8080/score -H "Content-Type: application/json" -d @gateway/sample_customer.json
```

Example response:

```json
{"probability": 0.4551, "threshold": 0.178, "decision": "call", "triton_ms": 27.26}
```

### Optional: LLM explanations

`/explain` needs a vLLM server reachable over HTTP. I ran one on a free Colab T4 GPU and exposed it with a temporary tunnel. Point the gateway at it before starting:

```bash
export VLLM_URL="https://<your-tunnel>.trycloudflare.com"
export VLLM_API_KEY="<the key printed by the server notebook>"
uvicorn app:app --port 8080
```

Without `VLLM_URL`, `/explain` returns the score with `explanation: null`. To use the CPU fallback instead of vLLM, run `python llm/cpu_server.py` and set `VLLM_URL=http://localhost:8100` (and `VLLM_API_KEY` if you set `LLM_API_KEY` on the server).

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | `200` if the gateway can reach a ready Triton, else `503`. Also reports the LLM's state, which never fails the check |
| `POST /score` | One customer in, probability and `call`/`skip` out |
| `POST /score/batch` | 1 to 1,000 customers; split into chunks of 64 for Triton |
| `POST /explain` | Like `/score`, plus a short LLM-written note (needs vLLM) |

Unknown category values return `422` with the list of allowed values. Triton unreachable returns `503`; a Triton error returns `502`.

## Problem and data

- **Dataset:** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (id 222), `bank-full.csv`, 45,211 rows x 17 columns, semicolon-separated. The data is not stored in this repo.
- **Leakage note:** the `duration` column (call length) is dropped because it is only known after the call. The gateway rejects it for the same reason.

To reproduce training:

1. Download the zip from the UCI page above and unzip it, then unzip the inner `bank.zip` to get `bank-full.csv`.
2. Put `bank-full.csv` in a `data/` folder (git-ignored), or in Google Drive if you use Colab.
3. Update `path` in the notebook's loading cell.

Citation: Moro, S., Cortez, P., Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems.

## Model results (held-out test split, 9,043 rows)

| Model | ROC AUC |
|---|---|
| Logistic Regression (baseline) | 0.772 |
| Random Forest | 0.792 |
| HistGradientBoosting | 0.803 |
| **GradientBoosting (chosen)** | **0.802** |

Decision threshold tuned for F1: **0.178** (precision 0.47, recall 0.53, F1 0.50), compared with recall 0.20 at the default 0.5. The ONNX export matches scikit-learn to within 3.9e-07.

## Benchmark results

All numbers come from `benchmark/bench.py`: 2,000 requests per concurrency level after a 100-request warm-up, with random but valid customers, over HTTP with JSON. Everything ran on a single 2-core GitHub Codespace, with Triton, the gateway and the load generator all sharing the same CPU. **Treat the numbers as relative comparisons, not absolute performance.** Each figure is from a single run.

### Triton directly: dynamic batching on vs. off

| Model | Concurrency | Req/s | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|---|
| batching on | 1 | 127.8 | 7.06 | 11.70 | 17.19 |
| batching off | 1 | 355.2 | 2.50 | 4.93 | 8.80 |
| batching on | 8 | 451.0 | 15.33 | 33.18 | 54.60 |
| batching off | 8 | 322.5 | 15.09 | 69.51 | 117.70 |
| batching on | 32 | 219.2 | 86.65 | 459.01 | 696.66 |
| batching off | 32 | 212.1 | 98.22 | 452.75 | 687.12 |
| batching on | 64 | 187.0 | 227.58 | 991.28 | 1577.81 |
| batching off | 64 | 197.9 | 223.99 | 924.41 | 1391.66 |

What this shows:

- **Low load (1 request at a time):** dynamic batching adds about 4.5 ms of latency. This is consistent with the 5 ms `max_queue_delay_microseconds` setting, because Triton waits briefly for other requests that never arrive.
- **Moderate load (8 concurrent):** batching gives about 40% more throughput and a much better tail (p99 55 ms vs. 118 ms).
- **High load (32 and 64):** both configurations are saturated and perform about the same. On this 2-core machine the CPU is the limit, so the differences here are within what I would expect from run-to-run noise.

### Through the FastAPI gateway (`/score`, batching on)

| Concurrency | Req/s | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|
| 1 | 69.7 | 13.21 | 23.49 | 31.34 |
| 8 | 114.5 | 61.68 | 132.58 | 186.49 |
| 32 | 76.7 | 281.52 | 1245.41 | 1932.99 |
| 64 | 55.7 | 760.72 | 3409.72 | 5069.83 |

The gateway adds validation, feature encoding and an extra HTTP hop, so it is slower than calling Triton directly, and it degrades faster under load. Part of the cost is Python and JSON overhead, and part is the three processes sharing two cores. I have not profiled to separate the two.

### perf_analyzer: Triton directly, batching on vs. off (Dec 2026)

Measured with NVIDIA **perf_analyzer** 2.61 (`benchmark/run_perf_analyzer.sh`): one customer per request (`-b 1`), 200 realistic customers as input, 5-second measurement windows until stable. Triton ran through PyTriton (`serving/pytriton_server.py`) on a 4-core Xeon VM, with perf_analyzer on the same machine. The LLM was not involved.

![perf_analyzer chart](benchmark/perf_results/perf_analyzer.png)

| Concurrency | Off req/s | On req/s | Change | p99 ms (off -> on) | Avg batch (on) |
|---|---|---|---|---|---|
| 1 | 274 | 109 | -60% | 5.4 -> 12.3 | 1.0 |
| 4 | 610 | 406 | -33% | 9.5 -> 13.0 | 4.0 |
| 8 | 612 | 1,395 | +128% | 18.4 -> 7.8 | 8.0 |
| 16 | 651 | 2,369 | +264% | 32.2 -> 9.8 | 8.0 |
| 32 | 640 | 2,738 | +328% | 65.0 -> 20.0 | 10.6 |
| 64 | 633 | 3,109 | +391% | 123.6 -> 34.0 | 20.7 |

Full table with queue and compute time: [`benchmark/perf_results/summary.md`](benchmark/perf_results/summary.md). Row-by-row explanation of the batching-on run (why batches stay at 8, CPU contention, Little's law): [`docs/perf-analyzer-batching-analysis.md`](docs/perf-analyzer-batching-analysis.md) ([PDF](docs/perf-analyzer-batching-analysis.pdf)).

What this shows:

- **Batching off tops out at about 630 req/s**, whatever the load. Each call costs about 3 ms of compute and only 2 instances run at once, so extra requests just wait in the queue (97 ms of queue time at 64 concurrent).
- **Batching on keeps scaling** (to about 3,100 req/s at 64) because Triton groups requests: perf_analyzer reports an average batch of 8 at 8 to 16 concurrent and 21 at 64, while compute per batch only grows from 3 ms to 13 ms.
- **At low load batching costs latency.** With 1 or 4 requests in flight, Triton waits the full 5 ms `max_queue_delay` hoping to fill a preferred batch (8, 16, 32) that never arrives, so it is slower than no batching. The fix is a shorter queue delay, or a preferred size that matches real traffic.
- These match the direction of the 2-core Codespace run above but are larger, because this machine had 4 cores and perf_analyzer (C++) adds less client overhead than the Python load test.

Caveats: PyTriton runs the ONNX model in Triton's Python backend, so the ~3 ms per call includes Python overhead that the native `onnxruntime` backend (Docker route) would not have. Single run per setting, on a shared VM. Compare the two modes with each other, not with other machines.

Run it yourself (Triton must be running on port 8000):

```bash
bash benchmark/run_perf_analyzer.sh       # about 4 minutes
python3 benchmark/summarize_perf.py       # table + chart in benchmark/perf_results/
```

perf_analyzer's pip package needs Linux with glibc 2.39+ (Ubuntu 24.04). On older systems such as the default Codespace, the script runs it inside an Ubuntu 24.04 Docker container automatically. In Colab, Step 12 of `notebooks/03_full_demo_colab.ipynb` runs it, and Step 13 benchmarks the LLM separately with `vllm bench serve` (time to first token, time per token).

### Reproduce

```bash
python3 benchmark/bench.py --target triton --models lead_scorer lead_scorer_nobatch --json benchmark/results_triton.json
python3 benchmark/bench.py --target gateway --json benchmark/results_gateway.json
```

Raw results are in `benchmark/results_*.json`.

## Limitations

- The threshold and model comparison used the test split, so the reported numbers are slightly optimistic; a single train/test split was used.
- Benchmarks ran on a shared 2-core CPU machine, once per setting. Use them to compare configurations, not as production capacity figures.
- The LLM sees only the customer's details and the final score. It does **not** know what drove the model's prediction, so its note describes the profile and the recommendation, not the model's real reasons. Real reasons would need a feature-attribution method such as SHAP.
- The vLLM server ran on a free Colab T4 behind a temporary tunnel, so it is a demo setup, not a deployment.
- The CPU fallback handles one request at a time with no batching or paged KV cache. It is for demos without a GPU, not for load.

## Repo layout

```
notebooks/01_train_and_export_model.ipynb   training, threshold tuning, ONNX export
notebooks/02_vllm_explainer_server.ipynb    vLLM on a Colab T4 behind a cloudflared tunnel
notebooks/03_full_demo_colab.ipynb          whole stack + Gradio link in one Colab
model_repository/                           Triton models (lead_scorer, lead_scorer_nobatch) + metadata.json
serving/                                    PyTriton server: same Triton API without Docker
gateway/                                    FastAPI gateway (/health, /score, /score/batch, /explain)
llm/                                        CPU fallback for the explainer (OpenAI-compatible)
ui/                                         Gradio page
scripts/                                    start/stop the CPU demo (Codespaces)
tests/                                      gateway tests with fake Triton and LLM
benchmark/                                  async load test, perf_analyzer script + raw results
.devcontainer/                              Codespaces setup with Docker, forwards ports 7860/8080/8000
```

## Next steps

1. Record `/explain` latency on the T4 (vLLM) next to the CPU fallback.
2. Add feature-attribution (SHAP) so explanations reflect the model's actual drivers.
3. Optional: run the stack on Kubernetes with `kind`.