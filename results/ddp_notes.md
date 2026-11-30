# DDP scaling: 1 vs 2 GPUs

Setup: Kaggle, 2x Tesla T4 (PCIe), fp16, no torch.compile. Model: nanoGPT
`config/train_shakespeare_char.py` (6 layers, 6 heads, 384 dim, ~10.7M params),
300 iterations. Global batch held constant: 64 x 256 tokens x 2 accumulation
steps = 32,768 tokens/iter (1 GPU: 2 micro-steps; 2 GPUs: 1 micro-step each).

Avg iteration time excludes iter 0 and the eval/checkpoint iterations (100, 200, 300).

| GPUs | ms / iter | tokens / sec | speedup | efficiency | final val loss |
|---|---|---|---|---|---|
| 1 | 219.5 | 149,310 | 1.00x | 100% | 1.833 |
| 2 | 138.8 | 236,132 | 1.58x | 79% | 1.839 |

- Same global batch gives matching loss curves (val 1.833 vs 1.839), so DDP
  changes speed, not what the model learns.
- Not a full 2x: every step all-reduces gradients across the two GPUs over PCIe,
  and with a small model there is little compute per step to hide that
  communication behind.
- The 1-GPU run slowed from ~200 ms to ~242 ms per iteration over the run
  (likely T4 thermal/clock throttling); the 2-GPU run stayed at ~130-146 ms.
- nanoGPT's printed MFU assumes an A100 peak (312 TFLOPS), so it is not
  meaningful on a T4 and is ignored here.
