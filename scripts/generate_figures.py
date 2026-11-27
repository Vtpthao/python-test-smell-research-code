#!/usr/bin/env python3
"""Recreate the six paper plots from public metadata and saved results."""
from __future__ import annotations

import csv
import argparse
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "experiments/v2"
RUNS = {"R1": ("r1_tfidf", "r1"), "R2": ("r2_ast", "r2"), "R3": ("r3_unixcoder", "r3"),
        "H12": ("h12", "h12"), "H12-B": ("h12_balanced", "h12b")}
NAME = {"R1": "TF-IDF", "R2": "AST", "R3": "UniXcoder", "H12": "TF-IDF + AST",
        "H12-B": "TF-IDF + AST (balanced)"}
ORDER = ("R1", "R2", "R3", "H12")
LABELS = ("AR", "CTL", "ET", "MNT")  # Table V order

# Okabe-Ito palette; hatch/marker give a second, grayscale-safe cue per representation.
COLOR = {"R1": "#0072B2", "R2": "#E69F00", "R3": "#009E73", "H12": "#CC79A7", "H12-B": "#D55E00"}
HATCH = {"R1": "", "R2": "////", "R3": "....", "H12": "xxxx", "H12-B": "\\\\\\\\"}
MARKER = {"R1": "o", "R2": "s", "R3": "^", "H12": "D", "H12-B": "v"}
LINESTYLE = {"R1": "-", "R2": "--", "R3": (0, (1.2, 1.2)), "H12": "-", "H12-B": "-."}
EDGE = "#222222"
WIDTH_IN = 3.5  # single IEEE column
FONT, ANNOT = 7.0, 6.5

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FONT, "axes.labelsize": FONT + 0.5, "xtick.labelsize": FONT, "ytick.labelsize": FONT,
    "legend.fontsize": FONT, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "hatch.linewidth": 0.5, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "figure.dpi": 300, "pdf.fonttype": 42, "svg.fonttype": "none",
    "svg.hashsalt": "fjcai2027-v5.8",  # fixed so SVG ids are deterministic
})


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def places(value: float, digits: int) -> str:
    """Round half up on the shortest decimal form (0.4875 -> 0.488, not a binary-float 0.487)."""
    return str(Decimal(repr(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def load() -> dict:
    data = {"pooled": {}, "label": {}, "project": {}}
    for code, (folder, prefix) in RUNS.items():
        base = V2 / folder
        data["pooled"][code] = {r["metric"]: float(r["value"]) for r in read_rows(base / f"{prefix}_v2_pooled_metrics.csv")}
        data["label"][code] = {r["label"]: {k: float(r[f"{k}_computational"]) for k in ("precision", "recall", "f1")}
                               for r in read_rows(base / f"{prefix}_v2_per_label_metrics.csv")}
        data["project"][code] = [(r["held_out_project"], float(r["micro_f1"]))
                                 for r in read_rows(base / f"{prefix}_v2_per_project_metrics.csv")]
    projects = [p for p, _ in data["project"]["R1"]]
    if any([p for p, _ in data["project"][c]] != projects for c in RUNS):
        raise ValueError("Project order differs between runs")
    data["projects"] = projects
    boot = {r["comparison"]: r for r in read_rows(ROOT / "results/paired_bootstrap_results.csv")
            if r["metric"] == "micro_f1"}
    data["boot"] = {c: tuple(float(boot[f"H12_vs_{c}"][k]) for k in ("observed_delta", "CI_low", "CI_high"))
                    for c in ("R1", "R2", "R3")}
    return data


def new_figure(height: float):
    fig, ax = plt.subplots(figsize=(WIDTH_IN, height), layout="constrained")
    fig.get_layout_engine().set(w_pad=2 / 72, h_pad=2 / 72, hspace=0, wspace=0)
    return fig, ax


def style_axes(ax, ylabel, ylim, step):
    ax.set_ylim(*ylim)
    ax.set_yticks(np.arange(ylim[0], ylim[1] + 1e-9, step))
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#BBBBBB", linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)


def top_legend(fig, ncol):
    fig.legend(loc="outside upper center", ncol=ncol, frameon=False, handlelength=1.3,
               handletextpad=0.4, columnspacing=0.9, borderaxespad=0.0)


def grouped_bars(ax, groups, series, digits=None):
    """series: ordered {code: [values per group]}."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, (code, values) in enumerate(series.items()):
        bars = ax.bar(x + (i - (n - 1) / 2) * width, values, width, color=COLOR[code], hatch=HATCH[code],
                      edgecolor=EDGE, linewidth=0.4, label=NAME[code])
        if digits:
            for bar, value in zip(bars, values):
                ax.annotate(places(value, digits), (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 1.5),
                            textcoords="offset points", ha="center", va="bottom", fontsize=ANNOT)
    ax.set_xticks(x, groups)
    ax.margins(x=0.02)


def figure1(data):
    rows = read_rows(ROOT / "dataset/final/python_4label_test_smell_metadata_v2.csv")
    labels = ("AR", "CTL", "MNT", "ET")
    values = [sum(int(row[label]) for row in rows) for label in labels]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    bars = ax.bar(np.arange(len(labels)), values, color="#0072B2", width=0.62,
                  edgecolor="black", linewidth=0.45)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylabel("Positive samples")
    ax.set_ylim(0, max(values) * 1.18)
    ax.grid(axis="y", alpha=0.18, linewidth=0.5)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, values):
        ax.annotate(f"{value:,}  ({100 * value / len(rows):.1f}%)",
                    (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8)
    return fig, ax


def figure2(data):
    metrics = [("Exact Match", "exact_match_ratio"), ("Micro-F1", "micro_f1"), ("Macro-F1", "macro_f1")]
    fig, ax = new_figure(2.5)
    series = {c: [data["pooled"][c][key] for _, key in metrics] for c in ORDER}
    grouped_bars(ax, [m for m, _ in metrics], series, digits=2)
    style_axes(ax, "Score", (0.0, 1.0), 0.2)
    top_legend(fig, 4)
    return fig, ax


def figure3(data):
    fig, ax = new_figure(2.5)
    series = {c: [data["label"][c][label]["f1"] for label in LABELS] for c in ORDER}
    grouped_bars(ax, list(LABELS), series)
    style_axes(ax, "F1 score", (0.0, 1.0), 0.2)
    top_legend(fig, 4)
    return fig, ax


def figure4(data):
    fig, ax = new_figure(3.0)
    x = np.arange(len(data["projects"]))
    for code in ORDER:
        ax.plot(x, [v for _, v in data["project"][code]], marker=MARKER[code], color=COLOR[code], linestyle=LINESTYLE[code],
                markersize=3.4, linewidth=1.6 if code == "H12" else 1.0, markeredgecolor=EDGE,
                markeredgewidth=0.3, label=NAME[code])
    ax.set_xticks(x)
    ax.set_xticklabels(data["projects"], rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", pad=2)
    ax.margins(x=0.05)
    style_axes(ax, "Micro-F1", (0.2, 1.0), 0.2)
    top_legend(fig, 4)
    return fig, ax


def figure5(data):
    fig, ax = new_figure(1.75)
    baselines = ("R1", "R2", "R3")
    for i, code in enumerate(baselines):
        observed, low, high = data["boot"][code]
        ax.errorbar(observed, i, xerr=[[observed - low], [high - observed]], fmt=MARKER[code], color=COLOR[code],
                    ecolor=COLOR[code], capsize=2.5, markersize=4.2, markeredgecolor=EDGE, markeredgewidth=0.3,
                    elinewidth=1.2, capthick=1.2, label=f"{NAME['H12']} vs {NAME[code]}")
        ax.annotate(f"{places(observed, 4)} [{places(low, 4)}, {places(high, 4)}]", (observed, i), xytext=(0, 4.5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=FONT)
    ax.axvline(0, color="#555555", linewidth=0.7, linestyle="--")
    ax.set_yticks(range(3), [f"{NAME['H12']} vs {NAME[c]}" for c in baselines])
    ax.set_ylim(2.5, -0.6)
    ax.set_xlim(-0.01, 0.21)
    ax.set_xlabel("Micro-F1 difference\n(TF-IDF + AST minus comparison model)")
    ax.grid(axis="x", color="#BBBBBB", linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def figure6(data):
    fig, ax = new_figure(2.4)
    metrics = ("precision", "recall", "f1")
    series = {c: [data["label"][c]["ET"][m] for m in metrics] for c in ("H12", "H12-B")}
    grouped_bars(ax, ["Precision", "Recall", "F1"], series, digits=3)
    style_axes(ax, "Score", (0.0, 0.6), 0.2)
    top_legend(fig, 2)
    return fig, ax


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory for regenerated PNG files; existing paths are not overwritten")
    args = parser.parse_args()
    data = load()
    figures = (figure1, figure2, figure3, figure4, figure5, figure6)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for index, build in enumerate(figures, 1):
        fig, _ = build(data)
        fig.savefig(args.output_dir / f"figure{index}.png", dpi=300, metadata={"Software": None})
        plt.close(fig)
    print(f"Generated {len(figures)} figures from public metadata and saved results.")


if __name__ == "__main__":
    main()
