"""Plots results/attention_benchmark.csv (from bench_attention.py) as a PNG.

Run: python plot_attention.py [csv_path] [png_path]
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_CSV = "results/attention_benchmark.csv"
DEFAULT_PNG = "results/attention_benchmark.png"
SERIES_STYLE = {
    "manual": {"label": "Standard attention", "color": "#257de0", "marker": "o"},
    "fused": {"label": "Fused attention (SDPA)", "color": "#f47230", "marker": "s"},
}
PANELS = [
    ("peak_mem_mb", "Peak memory (MB)"),
    ("ms_per_step", "Time per fwd+bwd step (ms)"),
]
OOM_PANEL_METRIC = "peak_mem_mb"  # out-of-memory is shown on the memory panel only
TEXT_COLOR = "#333333"
GRID_COLOR = "#e5e5e5"


def load_rows(path: str) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def series_points(rows: list[dict], attention: str, metric: str) -> tuple[list[int], list[float]]:
    valid = [r for r in rows if r["attention"] == attention and r[metric] != "OOM"]
    return [int(r["seq_len"]) for r in valid], [float(r[metric]) for r in valid]


def oom_seq_lens(rows: list[dict], attention: str) -> list[int]:
    return [int(r["seq_len"]) for r in rows if r["attention"] == attention and r["ms_per_step"] == "OOM"]


def draw_panel(ax: plt.Axes, rows: list[dict], metric: str, title: str) -> None:
    for attention, style in SERIES_STYLE.items():
        xs, ys = series_points(rows, attention, metric)
        ax.plot(xs, ys, linewidth=2, markersize=7, **style)
        ax.annotate(f"{ys[-1]:,.0f}", (xs[-1], ys[-1]), textcoords="offset points",
                    xytext=(6, 0), va="center", fontsize=9, color=TEXT_COLOR)
        oom_lens = oom_seq_lens(rows, attention) if metric == OOM_PANEL_METRIC else []
        for seq_len in oom_lens:
            ax.plot(seq_len, 0.97, marker="x", markersize=9, mew=2, color=style["color"],
                    transform=ax.get_xaxis_transform(), clip_on=False)
            ax.text(seq_len, 0.91, "Standard:\nout of memory", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8, color=TEXT_COLOR)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([int(r["seq_len"]) for r in rows if r["attention"] == "fused"])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Sequence length (tokens)", color=TEXT_COLOR)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> None:
    csv_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CSV
    png_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_PNG
    rows = load_rows(csv_path)

    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 4.2))
    for ax, (metric, title) in zip(axes, PANELS):
        draw_panel(ax, rows, metric, title)
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Standard vs fused attention, GPT-2 small layer (batch 8, fp16, Tesla T4)",
                 x=0.01, ha="left", fontsize=12, color=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150, facecolor="white")
    print(f"saved {png_path}")


if __name__ == "__main__":
    main()
