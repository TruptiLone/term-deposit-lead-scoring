"""Run the same ONNX model on Triton without Docker, using NVIDIA PyTriton.

PyTriton is a pip package that ships the real Triton server binary. Use it where Docker
is not available (Google Colab) or where the 15 GB Triton image does not fit on disk
(small Codespaces). It serves the same HTTP API on port 8000 as the Docker route, so the
gateway does not change.

It mirrors model_repository/*/config.pbtxt: input "input", output "probabilities",
max_batch_size 64, 2 CPU instances, and for "lead_scorer" dynamic batching with
preferred sizes 8/16/32 and a 5 ms queue delay.

    python serving/pytriton_server.py            # from the repo root
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from pytriton.decorators import batch
from pytriton.model_config import DynamicBatcher, ModelConfig, Tensor
from pytriton.triton import Triton, TritonConfig, TritonSecurityConfig

REPO = Path(__file__).resolve().parent.parent
ONNX_PATH = REPO / "model_repository" / "lead_scorer" / "1" / "model.onnx"
N_INSTANCES = 2
MAX_BATCH = 64


def make_infer():
    """One ONNX Runtime session per Triton instance, like KIND_CPU count: 2."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), opts, providers=["CPUExecutionProvider"])

    @batch
    def infer(input):
        probs = sess.run(["probabilities"], {"input": input.astype(np.float32)})[0]
        return {"probabilities": probs}

    return infer


def main():
    n_features = ort.InferenceSession(str(ONNX_PATH)).get_inputs()[0].shape[1]
    inputs = [Tensor(name="input", dtype=np.float32, shape=(n_features,))]
    outputs = [Tensor(name="probabilities", dtype=np.float32, shape=(2,))]
    models = {
        "lead_scorer": DynamicBatcher(max_queue_delay_microseconds=5000,
                                      preferred_batch_size=[8, 16, 32]),
        "lead_scorer_nobatch": None,
    }
    config = TritonConfig(http_port=8000, grpc_port=8001, metrics_port=8002, allow_metrics=True)
    # PyTriton locks the statistics API by default. perf_analyzer reads it to split latency into
    # queue time and compute time, so open it (the Docker route has it open already).
    security = TritonSecurityConfig(restricted_endpoints=["shared-memory", "model-repository", "trace", "logging"])
    with Triton(config=config, security_config=security) as triton:
        for name, batcher in models.items():
            triton.bind(model_name=name,
                        infer_func=[make_infer() for _ in range(N_INSTANCES)],
                        inputs=inputs, outputs=outputs,
                        config=ModelConfig(max_batch_size=MAX_BATCH, batcher=batcher))
        print("Triton (PyTriton) is serving lead_scorer and lead_scorer_nobatch on :8000", flush=True)
        triton.serve()


if __name__ == "__main__":
    main()
