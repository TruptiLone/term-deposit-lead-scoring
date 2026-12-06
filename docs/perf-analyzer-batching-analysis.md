# Triton dynamic batching under load: reading the perf_analyzer results

A study write-up of the batching-on perf_analyzer run in `benchmark/perf_results/`, from 1 to 64 concurrent requests. It walks through how one request moves through the system, then the numbers, then what each row means, then short lines to use in an interview.

**Setup in one paragraph.** The model is the lead scorer (GradientBoosting exported to ONNX: 50 numbers in, 2 probabilities out). Triton ran through PyTriton (`serving/pytriton_server.py`) on a 4-core Xeon VM, and perf_analyzer ran on the same machine over HTTP. Each request carries one customer (`-b 1`). The clients are synchronous: each one sends a request, waits for the answer, then sends the next (a "closed loop"). Model config: `max_batch_size 64`, `preferred_batch_size [8, 16, 32]`, `max_queue_delay 5 ms`, 2 CPU instances, ONNX Runtime set to 1 thread per instance.

## 1. The life of one request

**Your description:** a request goes through the HTTP server (FastAPI), then to the Triton server where it is queued. A batch is formed, the tensor conversion happens, the batch is processed, and on the way back each response is pulled out of the batch (demux) and sent back to its client.

That is the right shape. Two small corrections: the JSON-to-tensor conversion happens **before** the queue, when Triton reads the request, and the perf_analyzer test **skips FastAPI** and talks to Triton directly. Here is the full path, step by step:

1. **Client sends the request.** In the real app the client calls the FastAPI gateway, which checks the input and turns the customer's fields into 50 numbers, then calls Triton. In the perf_analyzer test there is no gateway: perf_analyzer sends the 50 ready-made numbers straight to Triton on port 8000.
2. **Triton's HTTP frontend reads it.** It parses the JSON into a tensor of shape [1, 50]. This is where the tensor conversion happens.
3. **The request waits in the scheduler queue.** This is the dynamic batcher's queue.
4. **A batch is formed.** The batcher sends a batch to a free model instance when it can fill a preferred size (8, 16 or 32), or when the oldest request has waited 5 ms, whichever comes first.
5. **The batch becomes one tensor.** The [1, 50] tensors are stacked into one [N, 50] tensor. perf_analyzer calls this "compute input".
6. **The model runs once on the whole batch.** One ONNX Runtime call scores all N customers. perf_analyzer calls this "compute infer" (the "Compute ms" column below).
7. **Demux.** The [N, 2] output is split back into N separate [1, 2] answers, one per request. perf_analyzer calls this "compute output".
8. **Each answer goes back to its client.** In this test the client then sends its next request right away.

So in the table below, **Queue ms** is steps 3 and 4, and **Compute ms** is step 6.

## 2. Results: batching on, 1 to 64 concurrent requests

| Concurrency | Req/s | Avg latency ms | p99 ms | Queue ms | Compute ms | Avg batch | Compute per request ms |
|---|---|---|---|---|---|---|---|
| 1 | 109 | 9.16 | 12.28 | 5.28 | 3.44 | 1.0 | 3.44 |
| 4 | 406 | 9.84 | 13.02 | 5.19 | 4.14 | 4.0 | 1.04 |
| 8 | 1,395 | 5.72 | 7.84 | 0.30 | 4.77 | 8.0 | 0.60 |
| 16 | 2,369 | 6.74 | 9.83 | 0.33 | 5.71 | 8.0 | 0.71 |
| 32 | 2,738 | 11.67 | 19.95 | 3.25 | 7.44 | 10.6 | 0.70 |
| 64 | 3,109 | 20.53 | 33.96 | 5.73 | 13.10 | 20.7 | 0.63 |

How to read the columns:

- **Avg batch** = Triton's inference count ÷ execution count (how many requests each model run handled on average).
- **Compute per request** = Compute ms ÷ Avg batch. It shows how cheap each customer is once batched.
- For comparison, with batching **off** the same setup stays flat at about 610 to 650 req/s from 4 users up.

The run falls into three phases: **timer-bound** (1 and 4 users), **sweet spot** (8 and 16), and **CPU saturated** (32 and 64).

## 3. Observations, row by row

### c = 1: the 5 ms timer sets the pace

- **Your read:** the request is queued because Triton waits for the preferred batch size, about 100 req/s, no bottleneck. Correct.
- **Refinement:** Triton waits until either 8 requests arrive **or** 5 ms pass. With one user, 8 never arrive, so every request sits the full 5 ms (queue 5.28 ms).
- **The math:** 5.3 ms waiting + 3.4 ms compute ≈ 9.2 ms per request, and 1 ÷ 9.2 ms ≈ 109 req/s. The timer sets the speed, not the hardware.
- With batching off, one user gets 274 req/s. So at very low load, batching costs you latency.

### c = 4: same wait, four times the work

- **Your read:** throughput goes up 4x, latency stays the same, still waiting for size 8. Correct.
- **Refinement:** all 4 requests land in the same 5 ms window and run as **one batch of 4**. Compute only grows from 3.44 to 4.14 ms for 4 customers, so the cost per customer drops from 3.44 to 1.04 ms.
- It is still the timer setting the pace, not spare resources: 4 answers every 9.8 ms ≈ 406 req/s.

### c = 8: batches fill instantly

- **Your read:** throughput jumps about 3x (to 1,395), the batch size is just right, no waiting (queue 0.3 ms). Correct.
- **Why the jump:** 8 requests fill the preferred size immediately, so the 5 ms wait disappears. Latency **drops** from 9.8 to 5.7 ms while throughput rises 3.4x.
- Cost per customer is now 0.60 ms, the best of any row.

### c = 16: two batches in parallel, first sign of contention

- **Why is the batch still 8, not 16?** Two reasons together:
  1. There are **2 model instances**, so 16 requests become two batches of 8 running side by side, one per instance.
  2. 8 is a preferred size, so Triton sends a batch **as soon as** 8 are waiting. It never holds out for 16.
- **Why did compute go up from 4.77 to 5.71 ms?** The batch size is the same (8), so each batch does the same math. Taking 20% longer for the same work means something is **competing for the CPU**. Below 16 users the two instances rarely ran at the same time. Now both are busy together.
- **Who shares the 4 cores:** perf_analyzer itself (16 client threads), Triton's HTTP threads parsing JSON, two Python backend helper processes, and the PyTriton Python process that runs both model instances. Both instances' Python code (stacking and splitting the batch) runs in that one Python process.
- **Not ONNX Runtime threads, in this run.** A common cause of this pattern is each ONNX Runtime copy starting one thread per core (2 × 4 = 8 threads on 4 cores). Here `pytriton_server.py` already limits each session to 1 thread, so that is not the cause. It matters for the Docker route, where `config.pbtxt` sets no thread limit.
- Throughput still rises 70% (to 2,369), so this is the sweet spot with a small tax.

### c = 32: the CPU is full

- **Your read:** small throughput gain, the system has reached its peak, latency and compute up, and an average batch of only 10.6 does not make sense. The first part is right, and the batch size has an explanation.
- **Throughput:** only +16% (to 2,738) for twice the users. This is saturation.
- **Queue time is back (3.25 ms),** but for a different reason than at c = 1. Requests now wait for a **free instance**, not for the timer.
- **Why batches of about 10, not 16 or 32?**
  1. **In flight is not the same as queued.** "32 concurrent" counts every request between being sent and getting its answer. At any moment some are on the network, some are being parsed by Triton's HTTP threads (slow on a busy CPU), about 20 are inside the two running batches, and some answers are on the way back. Only a handful are sitting in the queue when an instance frees up.
  2. **Preferred sizes snap the batch down.** If 12 requests are waiting, Triton sends the largest preferred size that fits, which is 8, and leaves 4 for the next batch. So batches are mostly 8 with some 16, which averages to 10.6.
- **Little's law check:** latency ≈ concurrency ÷ throughput = 32 ÷ 2,738 = 11.7 ms. The measured average is 11.67 ms.

### c = 64: extra users only wait longer

- **Your read:** minimal throughput gain, latency doubles, compute 13.1 ms, queue up, average batch 20. Correct.
- **Throughput:** +14% (to 3,109). Latency nearly doubles (11.7 to 20.5 ms). Doubling the users doubled the wait, which is what a saturated system does.
- **Bigger batches are not the problem.** Compute is 13.1 ms, but that is for about 21 customers: 0.63 ms each, about the same as at c = 8. The model is still efficient. There is simply no more CPU, so extra users wait in line.
- **Avg batch 20.7** is a mix of batches of 16 and 32, for the same two reasons as at c = 32.
- **Little's law:** 64 ÷ 3,109 = 20.6 ms. Measured: 20.53 ms.

## 4. Interview lines

- **Summary:** "Below 8 users, the 5 ms queue delay sets the pace. At 8, batches fill instantly and throughput triples while latency drops. From 16 on, the two instances run at the same time and compete for 4 CPU cores, so compute per batch rises. By 32 the CPU is saturated, and extra load turns into queueing, not throughput."
- **On the timer:** "Dynamic batching trades latency for throughput. At low load you pay the full max_queue_delay for a batch that never fills, so I would set the delay from the latency budget and pick preferred sizes that match real traffic."
- **On contention:** "At 16 users the batch size stayed at 8 but compute rose 20%. Same work taking longer means contention, not a bigger job. Everything shared 4 cores, including the load generator. The fix is to size instances times threads to the cores and run the load generator somewhere else."
- **On Little's law:** "In a closed-loop test, latency equals concurrency divided by throughput. Once throughput is flat, doubling users doubles latency. That is how you spot saturation."
- **On small batches:** "Concurrency counts requests in flight, not requests in the queue. On a saturated CPU the HTTP frontend fed the batcher slowly, and preferred sizes rounded batches down to 8, 16 or 32, so the average batch stayed around 10 to 20."
- **Bridge to LLM serving:** "This is request-level batching for a small model. LLM servers like vLLM and SGLang batch at every token step instead (continuous batching), and there the batch is limited by KV cache memory rather than CPU. That memory limit is what Netpreme's tiered memory goes after."

## 5. Experiments that would test these explanations (not run yet)

1. **Remove `preferred_batch_size`** and keep only the 5 ms delay. If preferred sizes were rounding batches down, the average batch at 32 and 64 should grow.
2. **Compare 1 instance with 2.** If contention explains c = 16, compute per batch with 1 instance should stay near 4.8 ms.
3. **Lower `max_queue_delay` to 1 ms.** Latency at 1 and 4 users should drop by about 4 ms.
4. **Move perf_analyzer to another machine,** or pin it to its own core with `taskset`. If it was stealing CPU, compute at 16 to 64 should drop.
5. **Switch perf_analyzer to gRPC** (`-i grpc`). It is cheaper to parse than JSON. If parsing was feeding the batcher slowly, batches should grow.
6. **Use the native ONNX Runtime backend** (the Docker route) and set `intra_op_thread_count` so that instances × threads ≈ cores. This removes PyTriton's Python hop from compute time.
