"""Benchmarks manual attention vs fused SDPA attention on a CUDA GPU.

Measures forward+backward time and peak memory across sequence lengths and
writes the results to attention_benchmark.csv.

Run: python bench_attention.py
"""
import csv
import time

import torch

from model import CausalSelfAttention, GPTConfig

SEQ_LENGTHS = [256, 512, 1024, 2048, 4096]
BATCH_SIZE = 8
EMBED_DIM = 768  # GPT-2 small
NUM_HEADS = 12
DTYPE = torch.float16  # T4 has no bfloat16 support
WARMUP_STEPS = 3
TIMED_STEPS = 10
OUTPUT_CSV = "attention_benchmark.csv"


def run_steps(attention: CausalSelfAttention, x: torch.Tensor, steps: int) -> None:
    for _ in range(steps):
        attention(x).sum().backward()


def benchmark(use_flash: bool, seq_len: int) -> dict:
    config = GPTConfig(
        block_size=seq_len, n_embd=EMBED_DIM, n_head=NUM_HEADS, dropout=0.0, use_flash=use_flash
    )
    attention = CausalSelfAttention(config).to("cuda", DTYPE)
    x = torch.randn(BATCH_SIZE, seq_len, EMBED_DIM, device="cuda", dtype=DTYPE, requires_grad=True)

    run_steps(attention, x, WARMUP_STEPS)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    run_steps(attention, x, TIMED_STEPS)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000 / TIMED_STEPS

    return {
        "ms_per_step": round(elapsed_ms, 2),
        "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "tokens_per_sec": round(BATCH_SIZE * seq_len / (elapsed_ms / 1000)),
    }


def safe_benchmark(use_flash: bool, seq_len: int) -> dict:
    try:
        return benchmark(use_flash, seq_len)
    except torch.cuda.OutOfMemoryError:
        return {"ms_per_step": "OOM", "peak_mem_mb": "OOM", "tokens_per_sec": "OOM"}
    finally:
        torch.cuda.empty_cache()


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. In Kaggle: Settings -> Accelerator -> GPU T4 x2.")

    print(f"GPU: {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}")
    rows = [
        {"attention": "fused" if use_flash else "manual", "seq_len": seq_len,
         **safe_benchmark(use_flash, seq_len)}
        for seq_len in SEQ_LENGTHS
        for use_flash in (False, True)
    ]

    for row in rows:
        print(row)
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
