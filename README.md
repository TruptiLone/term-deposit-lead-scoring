# Term-Deposit Lead Scoring

A bank phones customers about a term deposit, and only about 12% say yes. This project takes a customer's profile, predicts how likely they are to say yes, and serves that prediction the way a production system would: a model server, an API in front of it, and load testing.

**What I built**

- Trained a scikit-learn model and exported it to **ONNX**.
- Served it with **NVIDIA Triton Inference Server** in Docker, with dynamic batching.
- Put a **FastAPI** gateway in front that accepts a customer as normal JSON and returns a probability and a "call" or "skip" decision.
- Wrote an async **benchmark** and measured what dynamic batching does to latency and throughput.
- Load-tested Triton with NVIDIA **perf_analyzer**: dynamic batching on vs. off from 1 to 64 concurrent requests.

> **Status:** model, Triton serving, gateway and both benchmarks are done and measured. The gateway has tests with a fake Triton (`tests/`).

## Why this stack

Each piece does one job. Here is what it is, why it is here, and what it buys.

| Piece | What it is | Why it is here | Benefit in this project |
|---|---|---|---|
| **ONNX model** | ONNX (Open Neural Network Exchange) is a standard file format for trained models. The scikit-learn model is saved as `model.onnx`. | To separate training from serving. Python and scikit-learn are only needed to train; the server just loads the file. | Triton can run it natively with ONNX Runtime, a fast C++ engine. The same file would also run on a GPU or in another language. |
| **NVIDIA Triton** | An open-source model server. It loads models from a folder, serves them over HTTP and gRPC, and handles the plumbing around them. | To serve the model the way production systems do, instead of writing a custom Flask server. | Dynamic batching, several model copies at once (2 here), on/off versions of the same model side by side, and built-in metrics (queue time, compute time, batch sizes) with no extra code. |
| **FastAPI gateway** | A small Python web API in front of Triton. | Triton only understands tensors (50 numbers per customer). Callers should send normal fields like `job: management`. | It checks the input, turns it into the 50 numbers, calls Triton, and applies the business rule (the tuned threshold that turns a probability into "call" or "skip"). Business logic stays out of the model server, so either side can change on its own. |
| **Dynamic batching** | A Triton setting. Requests that arrive close together are grouped into one batch and the model runs once for all of them. | Running a model once on 8 customers costs only a little more than running it on 1. | Throughput went from about 630 req/s (off) to about 3,100 req/s (on) at 64 concurrent requests, and p99 latency fell from 124 ms to 34 ms. The cost: at very low load each request waits up to 5 ms for others to join (`max_queue_delay`). |
| **perf_analyzer** | NVIDIA's load-testing tool for Triton. It sends requests at a fixed concurrency and reads Triton's own statistics. | To measure the serving setup with numbers instead of guessing. | Throughput and p50/p95/p99 latency for each load level, plus a split of each request's time into queue time and compute time, and the average batch size. That split is what explains *why* batching helps. See [the row-by-row analysis](docs/perf-analyzer-batching-analysis.md). |

## How it works

```mermaid
flowchart LR
    A["Customer JSON"] --> B["FastAPI gateway<br/>validate, one-hot encode,<br/>apply threshold"]
    B --> C["NVIDIA Triton<br/>ONNX model<br/>dynamic batching"]
    C --> B
    B --> D["Probability +<br/>call / skip"]
    P["perf_analyzer"] -. "load test" .-> C
```

- **Gateway** (`gateway/app.py`): checks the input, turns words like `job: management` into the 50 numbers the model was trained on, calls Triton, and applies the tuned decision threshold. It rejects the `duration` field on purpose (see below).
- **Triton** (`model_repository/`): runs `model.onnx`. `lead_scorer` has dynamic batching on; `lead_scorer_nobatch` is the same model with it off, for comparison.
- **PyTriton** (`serving/pytriton_server.py`): the same two models on Triton without Docker, for Colab or a small Codespace. PyTriton is a pip package that ships the real Triton server binary, with the same HTTP API.

## Run it without Docker (Colab or Codespaces)

Both routes start Triton through PyTriton and the gateway, then let you run perf_analyzer.

### Route A: Google Colab

1. Open [`notebooks/02_serve_and_benchmark_colab.ipynb`](notebooks/02_serve_and_benchmark_colab.ipynb) in Colab (File > Open notebook > GitHub, paste this repo's URL). The default CPU runtime is fine.
2. Run the cells one by one: install, start Triton, start the gateway, try the API, then Step 8 runs perf_analyzer and shows the results table and chart.

### Route B: GitHub Codespaces

1. Code > Codespaces > Create codespace on `main`.
2. In the terminal:
   ```bash
   bash scripts/start_demo.sh            # Triton (PyTriton) on :8000 + gateway on :8080
   bash benchmark/run_perf_analyzer.sh   # about 4 minutes
   python3 benchmark/summarize_perf.py   # table + chart
   ```
   This avoids the 15 GB Triton Docker image, so it fits on a small Codespace disk.
3. Stop with `bash scripts/stop_demo.sh`. Logs are in `logs/`.

### Tests

```bash
python3 -m pip install -r gateway/requirements.txt pytest
python3 -m pytest tests -q
```

The tests use a fake Triton server, so they need no Docker or model server. They cover `/score`, `/score/batch`, `/health`, and input validation.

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

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | `200` if the gateway can reach a ready Triton, else `503` |
| `POST /score` | One customer in, probability and `call`/`skip` out |
| `POST /score/batch` | 1 to 1,000 customers; split into chunks of 64 for Triton |

Unknown category values return `422` with the list of allowed values. Triton unreachable returns `503`; a Triton error returns `502`.

## Problem and data

- **Dataset:** [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (id 222), `bank-full.csv`, 45,211 rows x 17 columns, semicolon-separated. The data is not stored in this repo.
- **Leakage note:** the `duration` column (call length) is dropped because it is only known after the call. The gateway rejects it for the same reason.

To reproduce training:

1. Download the zip from the UCI page above and unzip it, then unzip the inner `bank.zip` to get `bank-full.csv`.
2. Put `bank-full.csv` in a `data/` folder (git-ignored), or in Google Drive if you use Colab.
3. Update `path` in the notebook's loading cell.

Citation: Moro, S., Cortez, P., Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. Decision Support Systems.

## Model results

Results below are from the held-out test split of **9,043 rows**.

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

### Same results, side by side

The table above again, rearranged so batching off and on sit next to each other for each load level. Same run: the Python load test (`benchmark/bench.py`) on the 2-core Codespace, one customer per request. The perf_analyzer run further down is a separate, cleaner measurement of the same comparison.

**Summary**

| Users | req/s on vs off | p99 on vs off | What's happening |
|---|---|---|---|
| 1 | 128 vs 355 | 17 vs 9 ms | Off wins. With batching on, each lone request waits the queue delay hoping for partners that never come. |
| 8 | 451 vs 323 | 55 vs 118 ms | On wins: +40% throughput and half the tail. Requests arrive together, so batches fill. This is the sweet spot. |
| 32 | 219 vs 212 | 697 vs 687 ms | About equal, and throughput fell below c=8. |
| 64 | 187 vs 198 | 1,578 vs 1,392 ms | About equal, and worse again. |

**Throughput (requests per second, higher is better)**

| Concurrency | Batching off | Batching on | Change with batching |
|---|---|---|---|
| 1 | 355.2 | 127.8 | -64% |
| 8 | 322.5 | 451.0 | **+40%** |
| 32 | 212.1 | 219.2 | +3% (noise) |
| 64 | 197.9 | 187.0 | -6% (noise) |

**Latency (ms, lower is better)**

| Concurrency | p50 off | p50 on | p95 off | p95 on | p99 off | p99 on |
|---|---|---|---|---|---|---|
| 1 | 2.50 | 7.06 | 4.93 | 11.70 | 8.80 | 17.19 |
| 8 | 15.09 | 15.33 | 69.51 | **33.18** | 117.70 | **54.60** |
| 32 | 98.22 | 86.65 | 452.75 | 459.01 | 687.12 | 696.66 |
| 64 | 223.99 | 227.58 | 924.41 | 991.28 | 1391.66 | 1577.81 |

What the numbers say, and why:

- **1 request at a time: batching makes it slower.** p50 goes from 2.5 to 7.1 ms, about 4.5 ms more. That matches the 5 ms `max_queue_delay`. With only one request in flight, Triton waits for others to join a batch, none arrive, and it sends a batch of 1 after the timer runs out. Throughput falls by the same ratio, because each request now takes about 3 times as long.
- **8 at a time: batching helps most.** Throughput rises 40% and the tail halves (p99 118 to 55 ms). The median barely changes (about 15 ms either way). The gain is in the unlucky requests. Without batching, 8 requests share 2 model copies one at a time, so the last ones wait behind several others. With batching, they run together in one or two batches.
- **32 and 64 at a time: on and off look the same.** The differences (+3%, -6%) are within run-to-run noise. The machine is full: the Python load generator, Triton's HTTP threads and the two model copies all share 2 cores. Batching only helps when requests reach the server faster than the model can handle them. Here the client and the CPU are the limit, not the model.
- **Throughput drops after 8 (451 to about 200 req/s).** In a healthy system extra users make throughput level off, not fall. It falls here because the overhead grows with the user count. One Python process has to juggle 32 or 64 open connections, and the cores keep switching between the client, Triton and the model. More time goes to that juggling and less to useful work.
- **The tails explode at 32 and 64 (p99 0.7 to 1.6 s).** Part of each measured latency is time a finished response waits for the busy Python client to read it. This is client overhead, not Triton.
- **Why this differs from the perf_analyzer run** (about 630 req/s off and 3,100 on at 64): that run had 4 cores instead of 2, a C++ load generator instead of Python, and longer, stabilized measurement windows instead of 2,000 requests per level. Both runs agree on the direction. Batching costs latency at low load and helps once several requests arrive together. The perf_analyzer run shows the gain clearly because its load generator does not use up the CPU.
- **Single run on a shared machine.** Read these as directions, not exact figures.

### Through the FastAPI gateway (`/score`, batching on)

| Concurrency | Req/s | p50 ms | p95 ms | p99 ms |
|---|---|---|---|---|
| 1 | 69.7 | 13.21 | 23.49 | 31.34 |
| 8 | 114.5 | 61.68 | 132.58 | 186.49 |
| 32 | 76.7 | 281.52 | 1245.41 | 1932.99 |
| 64 | 55.7 | 760.72 | 3409.72 | 5069.83 |

The gateway adds validation, feature encoding and an extra HTTP hop, so it is slower than calling Triton directly, and it degrades faster under load. Part of the cost is Python and JSON overhead, and part is the three processes sharing two cores. I have not profiled to separate the two.

### perf_analyzer: Triton directly, batching on vs. off (Dec 2026)

Measured with NVIDIA **perf_analyzer** 2.61 (`benchmark/run_perf_analyzer.sh`): one customer per request (`-b 1`), 200 realistic customers as input, 5-second measurement windows until stable. Triton ran through PyTriton (`serving/pytriton_server.py`) on a 4-core Xeon VM, with perf_analyzer on the same machine.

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

perf_analyzer's pip package needs Linux with glibc 2.39+ (Ubuntu 24.04). On older systems such as the default Codespace, the script runs it inside an Ubuntu 24.04 Docker container automatically. In Colab, Step 8 of `notebooks/02_serve_and_benchmark_colab.ipynb` runs it.

### Reproduce

```bash
python3 benchmark/bench.py --target triton --models lead_scorer lead_scorer_nobatch --json benchmark/results_triton.json
python3 benchmark/bench.py --target gateway --json benchmark/results_gateway.json
```

Raw results are in `benchmark/results_*.json`.

## Limitations

- The threshold and model comparison used the test split, so the reported numbers are slightly optimistic; a single train/test split was used.
- Benchmarks ran on a shared 2-core CPU machine, once per setting. Use them to compare configurations, not as production capacity figures.
- The perf_analyzer numbers come from PyTriton (Python backend), not the native ONNX Runtime backend in the Docker image, so absolute latencies include some Python overhead.

## Repo layout

```
notebooks/01_train_and_export_model.ipynb   training, threshold tuning, ONNX export
notebooks/02_serve_and_benchmark_colab.ipynb Triton + gateway + perf_analyzer in Colab
model_repository/                           Triton models (lead_scorer, lead_scorer_nobatch) + metadata.json
serving/                                    PyTriton server: same Triton API without Docker
gateway/                                    FastAPI gateway (/health, /score, /score/batch)
scripts/                                    start/stop Triton + gateway without Docker (Codespaces)
tests/                                      gateway tests with a fake Triton
benchmark/                                  async load test, perf_analyzer script + raw results
.devcontainer/                              Codespaces setup with Docker, forwards ports 8080/8000
```

## Next steps

1. Run perf_analyzer against the Docker Triton image (native ONNX Runtime backend) and compare with PyTriton.
2. Tune `max_queue_delay_microseconds` and `preferred_batch_size` for low traffic, where batching currently adds latency.
3. Add feature attribution (SHAP) so each score comes with its main drivers.
4. Optional: run the stack on Kubernetes with `kind`.