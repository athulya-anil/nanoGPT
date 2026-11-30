"""Runs the model-size scaling and learning-rate sweep experiments.

Each run trains nanoGPT on shakespeare_char via torchrun (all visible GPUs),
saves its log to results/logs/, and appends every eval point to a CSV.

Run (after `python data/shakespeare_char/prepare.py`):
    python experiments.py scaling   # -> results/scaling.csv
    python experiments.py lr        # -> results/lr_sweep.csv
"""
import argparse
import csv
import re
import subprocess
import time
from pathlib import Path

import torch

MAX_ITERS = 1000
EVAL_INTERVAL = 100
GRAD_ACCUM_STEPS = 2  # global batch = 64 x 256 x 2 = 32,768 tokens/iter
BASE_LR = 1e-3
RESULTS_DIR = Path("results")
LOG_DIR = RESULTS_DIR / "logs"

# (name, n_layer, n_head, n_embd): roughly 0.1M -> 25M parameters
MODEL_SIZES = [
    ("L2-d64", 2, 2, 64),
    ("L4-d128", 4, 4, 128),
    ("L6-d256", 6, 4, 256),
    ("L6-d384", 6, 6, 384),
    ("L8-d512", 8, 8, 512),
]
LEARNING_RATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
LR_SWEEP_MODEL = {"n_layer": 6, "n_head": 6, "n_embd": 384}

EVAL_LINE = re.compile(r"step (\d+): train loss ([\d.]+), val loss ([\d.]+)")
PARAMS_LINE = re.compile(r"number of parameters: ([\d.]+)M")


def build_command(run_name: str, overrides: dict) -> list[str]:
    num_gpus = max(torch.cuda.device_count(), 1)
    lr = overrides.get("learning_rate", BASE_LR)
    settings = {
        "dtype": "'float16'", "compile": False, "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
        "max_iters": MAX_ITERS, "lr_decay_iters": MAX_ITERS, "eval_interval": EVAL_INTERVAL,
        "eval_iters": 20, "log_interval": EVAL_INTERVAL, "out_dir": f"'out-{run_name}'",
        "learning_rate": lr, "min_lr": lr / 10,
        **{k: v for k, v in overrides.items() if k != "learning_rate"},
    }
    args = [f"--{key}={value}" for key, value in settings.items()]
    return ["torchrun", "--standalone", f"--nproc_per_node={num_gpus}",
            "train.py", "config/train_shakespeare_char.py", *args]


def run_training(run_name: str, overrides: dict) -> str:
    print(f"[{run_name}] training...", flush=True)
    start = time.time()
    result = subprocess.run(build_command(run_name, overrides), capture_output=True, text=True)
    log = result.stdout + result.stderr
    (LOG_DIR / f"{run_name}.log").write_text(log)
    if result.returncode != 0:
        raise RuntimeError(f"[{run_name}] failed. Last lines:\n" + "\n".join(log.splitlines()[-20:]))
    print(f"[{run_name}] done in {time.time() - start:.0f}s", flush=True)
    return log


def parse_log(log: str) -> tuple[float, list[dict]]:
    params_match = PARAMS_LINE.search(log)
    if params_match is None:
        raise ValueError("parameter count not found in training log")
    evals = [
        {"step": int(step), "train_loss": float(train), "val_loss": float(val)}
        for step, train, val in EVAL_LINE.findall(log)
    ]
    if not evals:
        raise ValueError("no eval lines found in training log")
    return float(params_match.group(1)), evals


def run_experiment(runs: list[tuple[str, dict]], csv_path: Path) -> None:
    rows = []
    for run_name, overrides in runs:
        params_m, evals = parse_log(run_training(run_name, overrides))
        lr = overrides.get("learning_rate", BASE_LR)
        rows += [{"run": run_name, "params_m": params_m, "learning_rate": lr, **e} for e in evals]
        best = min(e["val_loss"] for e in evals)
        print(f"[{run_name}] params={params_m}M lr={lr} best val loss={best:.4f}", flush=True)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {csv_path}")


def scaling_runs() -> list[tuple[str, dict]]:
    return [(name, {"n_layer": layers, "n_head": heads, "n_embd": embd})
            for name, layers, heads, embd in MODEL_SIZES]


def lr_runs() -> list[tuple[str, dict]]:
    return [(f"lr-{lr:g}", {**LR_SWEEP_MODEL, "learning_rate": lr}) for lr in LEARNING_RATES]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["scaling", "lr"])
    experiment = parser.parse_args().experiment
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Turn on a GPU accelerator first.")
    if not Path("data/shakespeare_char/train.bin").exists():
        raise SystemExit("Data missing. Run: python data/shakespeare_char/prepare.py")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if experiment == "scaling":
        run_experiment(scaling_runs(), RESULTS_DIR / "scaling.csv")
    else:
        run_experiment(lr_runs(), RESULTS_DIR / "lr_sweep.csv")


if __name__ == "__main__":
    main()
