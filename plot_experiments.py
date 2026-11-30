"""Plots results/scaling.csv and results/lr_sweep.csv (from experiments.py).

Run: python plot_experiments.py   # -> results/scaling.png, results/lr_sweep.png
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIR = Path("results")
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # fixed categorical order
MARKERS = ["o", "s", "^", "D", "v"]
TEXT_COLOR = "#333333"
GRID_COLOR = "#e5e5e5"


def load_runs(path: Path) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            runs[row["run"]].append(row)
    return dict(runs)


def style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT_COLOR)
    ax.set_xlabel(xlabel, color=TEXT_COLOR)
    ax.set_ylabel(ylabel, color=TEXT_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_scaling(runs: dict[str, list[dict]], png_path: Path) -> None:
    points = sorted(
        (float(rows[0]["params_m"]), min(float(r["val_loss"]) for r in rows), name)
        for name, rows in runs.items()
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([p[0] for p in points], [p[1] for p in points], color=SERIES_COLORS[0],
            linewidth=2, marker="o", markersize=8)
    for i, (params_m, loss, name) in enumerate(points):
        is_below = i % 2 == 1  # alternate above/below so neighbouring labels don't collide
        ax.annotate(f"{name}\n{params_m:g}M, {loss:.3f}", (params_m, loss), textcoords="offset points",
                    xytext=(0, -12 if is_below else 10), va="top" if is_below else "bottom",
                    ha="center", fontsize=8, color=TEXT_COLOR)
    ax.set_xscale("log")
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}M"))
    style_axes(ax, "Best validation loss vs model size (shakespeare_char, 1000 iters)",
               "Parameters (log scale)", "Best validation loss")
    ax.margins(x=0.12, y=0.18)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150, facecolor="white")
    print(f"saved {png_path}")


def plot_lr_sweep(runs: dict[str, list[dict]], png_path: Path) -> None:
    ordered = sorted(runs.items(), key=lambda item: float(item[1][0]["learning_rate"]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (_, rows) in enumerate(ordered):
        steps = [int(r["step"]) for r in rows]
        losses = [float(r["val_loss"]) for r in rows]
        ax.plot(steps, losses, color=SERIES_COLORS[i], marker=MARKERS[i], markersize=6,
                linewidth=2, label=f"lr = {float(rows[0]['learning_rate']):g}")
    style_axes(ax, "Validation loss by learning rate (10.7M model)", "Training step",
               "Validation loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150, facecolor="white")
    print(f"saved {png_path}")


def main() -> None:
    plots = [("scaling.csv", "scaling.png", plot_scaling), ("lr_sweep.csv", "lr_sweep.png", plot_lr_sweep)]
    for csv_name, png_name, plot in plots:
        csv_path = RESULTS_DIR / csv_name
        if not csv_path.exists():
            print(f"skipping {csv_name}: not found")
            continue
        plot(load_runs(csv_path), RESULTS_DIR / png_name)


if __name__ == "__main__":
    main()
