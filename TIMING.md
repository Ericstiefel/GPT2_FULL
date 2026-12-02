# Timing report

Measured timings for the hand-written CUDA GPT-2 stack in this repository: single kernels, one
transformer block, a full training step, and KV-cached inference with continuous batching.

All numbers were measured on 2 December 2026 on the setup below. Nothing here is an estimate.

## Setup

| | |
|---|---|
| GPU | NVIDIA RTX A4500, 20 GB, 56 SMs (compiled for `sm_86`) |
| Driver / toolkit | 576.57 / CUDA 12.9, `nvcc -O3` |
| OS | Windows 11 |
| Precision | fp16 activations and weights, fp32 accumulation inside the kernels, fp32 parameter gradients and master weights |
| Model | GPT-2 medium: 24 blocks, width 1024, 16 heads, MLP width 4096, vocabulary 50257 padded to 50304, 354.9 M parameters |

How the numbers were taken:

- Times are averages over repeated runs after a warm-up, between two CUDA events on the stream.
- Every kernel and every assembled pass is checked against a double-precision CPU reference
  before it is timed (`block_test.cu`, `model_test.cu`, `infer_test.cu`, and the `main` in the
  larger kernel files).
- The weights are randomly initialised. There is no loader for the pretrained weights yet, so
  the timings describe the machinery, not a model that produces text.

## Single kernels

GEMMs use `mma.sync` tensor-core instructions with 128 x 128 output tiles, a 3-stage `cp.async`
pipeline and 2 blocks per SM.

| Kernel | Problem | Time | Throughput |
|---|---|---|---|
| GEMM, `C = A B` | 1024 x 768 x 3072 | 0.080 ms | 60,400 GFLOP/s |
| GEMM + bias | same | 0.081 ms | |
| GEMM + bias + GELU (also writes gelu') | same | 0.097 ms | |
| Input gradient, `dX = dY Wᵀ` | 1024 x 768 x 3072 | 0.080 ms | 60,400 GFLOP/s |
| Input gradient with gelu' folded in | same | 0.085 ms | |
| Weight gradient, `dW = Xᵀ dY` (fp32 out) | 768 x 1024 x 3072 | 0.082 ms | 59,200 GFLOP/s |
| Attention forward (fused, online softmax) | B=7, T=1024, 12 heads | 0.271 ms | 41,700 GFLOP/s (causal pairs only) |
| Attention backward (dQ, dK, dV) | B=7, T=1024, 12 heads | 0.976 ms | |
| - query-side kernel (dQ) | | 0.404 ms | |
| - key-side kernel (dK, dV) | | 0.569 ms | |

### GEMM epilogue: writing through shared memory

After the last tile, each thread holds only 2 neighbouring halves per output row. The GEMM
first regroups its result in shared memory so every thread stores whole 16-byte chunks. Writing
straight from the registers instead was measured on the same problem:

| Epilogue | Plain | + bias | + bias + GELU |
|---|---|---|---|
| Through shared memory (used) | 0.080 ms | 0.081 ms | 0.097 ms |
| Straight from registers | 0.091 ms | 0.092 to 0.097 ms | 0.110 ms |

## One transformer block

GPT-2 medium block, B=2, T=512 (1024 rows).

| Pass | Time |
|---|---|
| Forward | 0.60 ms |
| Backward, one stream | 1.69 ms |
| Backward, four streams | 1.18 ms (1.45x) |

The four-stream backward keeps the activation-gradient chain on a high-priority stream and runs
the parameter gradients (weight GEMMs, bias sums, LayerNorm sums) on three side streams as soon
as their inputs exist.

## Training step

GPT-2 medium, B=2, T=512 (1024 tokens per step), AdamW, loss scale 65536. Device memory 6.83 GB
(weights, moments, gradients, activations).

| Part | Time |
|---|---|
| Forward + loss | 17.4 ms |
| Backward, four streams | 31.6 ms (41.3 ms on one stream, 1.31x) |
| Optimiser (gradient norm + AdamW over all parameters) | 21.7 ms |
| Whole step | about 69 ms |

The optimiser touches all 354.9 M parameters whatever the batch size, so its share shrinks as
the batch grows.

End-to-end check on one fixed batch of random tokens: the first loss is 11.06 (ln 50257 =
10.82; the head is tied to an embedding initialised at std 0.02, so the first logits are not
exactly zero), and the loss falls to 0.05 in 40 steps.

## Inference

GPT-2 medium, 128 decode slots, a KV cache of 512 tokens per slot. Device memory 6.70 GB, of
which 6.00 GB is cache and 0.66 GB is weights.

### One decode step (one token for all 128 slots)

| Cached tokens per slot | Time | Tokens/s |
|---|---|---|
| 1 | 5.6 ms | 22,900 |
| 128 | 8.2 ms | 15,700 |
| 256 | 11.0 ms | 11,700 |
| 512 | 16.6 ms | 7,700 |

The step gets slower with context because every slot reads its whole cache in every layer. At
512 cached tokens that read costs about twice as much as the rest of the step.

### Prefill (one request)

| Prompt length | Time | Tokens/s |
|---|---|---|
| 128 | 4.9 ms | 26,000 |
| 256 | 5.7 ms | 45,000 |
| 512 | 8.1 ms | 63,300 |

### Continuous batching against static batching

600 simulated requests, all queued at time 0. Prompts are 8 to 200 tokens (63,593 in total).
70% of the answers are 8 to 48 tokens long and 30% are 128 to 300. Sampling at temperature 1.

| | Continuous | Static |
|---|---|---|
| Throughput | 6,376 tokens/s | 3,945 tokens/s |
| Tokens generated | 50,412 | 50,458 |
| Wall time | 7.91 s | 12.79 s |
| Decode steps | 559 | 1,477 |
| Slot occupancy | 70% | 27% |
| Mean time to first token | 2.70 s | 5.52 s |
| Mean time to finish | 3.98 s | 6.10 s |

Continuous batching refills a slot the moment its request finishes. Static batching admits a new
batch only when every slot is free, so each batch lasts as long as its longest request.
Continuous occupancy is below 100% because the queue is finite: at the end only the long
requests are left.

Two things inflate the time to first token here: every request arrives at once, and prefill
runs one request at a time (admitting the first 128 requests takes about 0.6 s).

## Reproducing

From the `kernels` folder, in a shell where `cl.exe` is on the path:

```
nvcc -O3 -arch=sm_86 -o training.exe  training.cu
nvcc -O3 -arch=sm_86 -o inference.exe inference.cu
nvcc -O3 -arch=sm_86 -Xcompiler "/openmp" -o block_test.exe block_test.cu
nvcc -O3 -arch=sm_86 -o matmul.exe forward/matmul.cu
```

`training.exe` prints the training-step table and the loss curve, `inference.exe` the inference
tables, `block_test.exe` the block table. The single-kernel numbers come from the `main` in
`forward/matmul.cu`, `forward/attention.cu`, `backward/matmul_bwd_inp.cu`,
`backward/matmul_bwd_weight.cu` and `backward/attention_bwd.cu`.
