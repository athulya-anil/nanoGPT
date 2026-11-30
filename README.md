# nanoGPT Experiments: Attention, DDP, and Scaling

> **Built on [Andrej Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT).**
> The GPT model (`model.py`) and training loop (`train.py`) are his. This repo adds
> the experiments, benchmarks, and results below. His original README is kept in
> [README_original.md](README_original.md).

I used nanoGPT to study how a GPT is trained and to measure four things
directly: what fused attention buys over standard attention, how training
scales across GPUs, how loss scales with model size, and how sensitive training
is to the learning rate. Everything ran on free Colab and Kaggle Tesla T4 GPUs.

## Results at a glance

| Experiment | Result |
|---|---|
| Fused vs standard attention | **10× less memory** and **3.4× faster** at 2,048 tokens; standard attention runs out of memory at 4,096 |
| DDP, 1 → 2 GPUs | **1.58× throughput** (79% scaling efficiency) with matching loss |
| Model size, 0.1M → 25M params | Val loss **2.40 → 1.47**, plateauing as the model starts to overfit the small dataset |
| Learning-rate sweep | U-shaped; best at **3e-3** (val loss 1.466) |

## What I added

| File | Purpose |
|---|---|
| `model.py`, `train.py` | `use_flash` switch to choose standard (manual) attention or fused SDPA attention |
| `test_attention.py` | Checks that both attention paths give the same output and that attention is causal |
| `bench_attention.py` | Times and measures peak memory of both attention paths across sequence lengths |
| `experiments.py` | Runs the model-size and learning-rate experiments via `torchrun` and logs eval losses to CSV |
| `plot_attention.py`, `plot_experiments.py` | Turn the CSVs into the charts below |
| `results/` | Raw CSVs, charts, and notes for every experiment |

---

## 1. Fused vs standard attention

Standard attention builds the full T×T score matrix for every head, so its
memory grows quadratically with sequence length. Fused attention
(`torch.nn.functional.scaled_dot_product_attention`) processes the scores in
tiles and never stores the full matrix.

**Setup:** one GPT-2-small attention layer (768 dim, 12 heads), batch 8, fp16,
forward + backward, Tesla T4.

![Attention benchmark](results/attention_benchmark.png)

| Seq len | Standard: time / memory | Fused: time / memory | Speedup | Memory saved |
|---|---|---|---|---|
| 256 | 4.2 ms / 90 MB | 2.5 ms / 69 MB | 1.7× | 1.3× |
| 512 | 11.1 ms / 250 MB | 5.3 ms / 99 MB | 2.1× | 2.5× |
| 1024 | 30.5 ms / 858 MB | 11.3 ms / 172 MB | 2.7× | 5.0× |
| 2048 | 109 ms / 3.2 GB | 32 ms / 316 MB | **3.4×** | **10.2×** |
| 4096 | out of memory | 103 ms / 606 MB | n/a | n/a |

- Standard attention's memory grows ~4× per doubling of sequence length (quadratic);
  fused attention's grows ~2× (linear).
- The speed gap widens with length because standard attention spends most of its
  time moving the large score matrix in and out of GPU memory.
- On a T4, PyTorch uses its memory-efficient SDPA kernel; the FlashAttention
  kernel itself requires an Ampere-or-newer GPU.

## 2. Distributed training (DDP), 1 vs 2 GPUs

**Setup:** Kaggle 2× Tesla T4 (PCIe), the 10.7M-parameter Shakespeare model,
300 iterations. The global batch is held fixed at 32,768 tokens per step, so
only the number of GPUs changes.

| GPUs | ms / step | Tokens / sec | Speedup | Efficiency | Final val loss |
|---|---|---|---|---|---|
| 1 | 219.5 | 149,310 | 1.00× | 100% | 1.833 |
| 2 | 138.8 | 236,132 | **1.58×** | **79%** | 1.839 |

- Matching loss confirms DDP changes speed, not what the model learns.
- It falls short of 2× because gradients are all-reduced across GPUs every step
  over PCIe, and a small model has little compute to hide that communication behind.

Details: [results/ddp_notes.md](results/ddp_notes.md)

## 3. Scaling with model size

**Setup:** five models from 0.1M to 25M parameters on `shakespeare_char`
(~1M characters), 1,000 iterations each, learning rate 1e-3, 2× T4 with DDP.

![Model size scaling](results/scaling.png)

| Model | Params | Best val loss | Train/val gap |
|---|---|---|---|
| L2-d64 | 0.1M | 2.397 | 0.02 |
| L4-d128 | 0.8M | 1.940 | 0.13 |
| L6-d256 | 4.7M | 1.558 | 0.21 |
| L6-d384 | 10.7M | 1.483 | 0.30 |
| L8-d512 | 25.2M | 1.471 | 0.41 |

- Loss improves steadily with size, then flattens: 10.7M → 25.2M gains only 0.01.
- **The plateau is a data limit, not a model limit.** Training loss keeps
  falling, but the train/val gap grows from 0.02 to 0.41, and the 25M model's
  validation loss began rising at the end. Bigger models need more data to
  benefit, the trade-off behind the Chinchilla scaling results.

## 4. Learning-rate sweep

**Setup:** the 10.7M model, five learning rates, everything else fixed.

![Learning rate sweep](results/lr_sweep.png)

| Learning rate | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|---|
| Best val loss | 1.963 | 1.675 | 1.487 | **1.466** | 1.699 |

- Too low learns slowly; too high is unstable (1e-2 stalled near 2.46 at step 200).
- **Noise check:** the same configuration (10.7M, lr 1e-3) appears in both
  experiments and scored 1.4825 and 1.4866, so differences under ~0.005 are
  run-to-run noise. The 3e-3 vs 1e-3 gap (0.02) is above it.

Details: [results/experiments_notes.md](results/experiments_notes.md)

---

## Reproduce

Requires an NVIDIA GPU (free Colab or Kaggle T4 works) and PyTorch 2.x.

```bash
git clone https://github.com/athulya-anil/nanoGPT.git
cd nanoGPT
pip install torch numpy tiktoken matplotlib pytest

# 1. Attention: correctness test and benchmark
pytest test_attention.py -q
python bench_attention.py

# 2-4. Training experiments (uses all visible GPUs)
python data/shakespeare_char/prepare.py
torchrun --standalone --nproc_per_node=2 train.py config/train_shakespeare_char.py \
  --dtype=float16 --compile=False --gradient_accumulation_steps=2 --max_iters=300
python experiments.py scaling
python experiments.py lr

# Charts
python plot_attention.py
python plot_experiments.py
```

On a T4, use `--dtype=float16`; T4s do not support bfloat16.

## Acknowledgements

[nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy (MIT license),
which provides the GPT-2 model, training loop, and data preparation scripts used here.
