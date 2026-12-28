import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

cream = "#f7f5ef"
blue = "#a3bbc8"
blue_edge = "#66808e"
burgundy = "#653240"
connector = "#d9c9cc"
grid = "#d9d7d0"
ink = "#292723"
muted = "#77746e"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "figure.facecolor": cream,
    "axes.facecolor": cream,
    "savefig.facecolor": cream,
    "text.color": ink,
    "axes.labelcolor": muted,
    "xtick.color": muted,
    "ytick.color": ink,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "svg.fonttype": "none",
    "svg.hashsalt": "stocksense",
})


def save(fig, output, filename):
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{filename}.png", dpi=180, bbox_inches="tight", pad_inches=.18)
    svg_path = output / f"{filename}.svg"
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=.18, metadata={"Date": None})
    svg_path.write_text("\n".join(line.rstrip() for line in svg_path.read_text().splitlines()) + "\n")
    plt.close(fig)


def dumbbell(labels, original, improved, title, subtitle, legend, xlabel,
             output, filename, formatter, limits, n_ticks=5):
    fig, ax = plt.subplots(figsize=(8.9, 2.38 + .47 * len(labels)))
    fig.subplots_adjust(left=.30, right=.94, bottom=.16, top=.70)
    fig.text(.028, .95, title, fontsize=16, fontweight="semibold", va="top")
    fig.text(.028, .855, subtitle, fontsize=9.6, color=muted, va="top")
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=blue,
               markeredgecolor=blue_edge, markersize=8, label=legend[0]),
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=burgundy,
               markeredgecolor=burgundy, markersize=8, label=legend[1]),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.018, .80),
               frameon=False, ncol=2, handletextpad=.45, columnspacing=2, fontsize=10)
    y = np.arange(len(labels))
    ax.set_xlim(limits)
    ax.set_ylim(len(labels)-.5, -.5)
    ax.xaxis.set_major_locator(MaxNLocator(n_ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: formatter(x)))
    ax.grid(axis="x", color=grid, linewidth=.75)
    ax.set_axisbelow(True)
    ax.set_yticks(y, labels)
    for label in ax.get_yticklabels():
        label.set_horizontalalignment("left")
    ax.tick_params(axis="y", length=0, pad=145)
    ax.tick_params(axis="x", length=0, pad=9)
    ax.set_xlabel(xlabel, labelpad=10, fontsize=9.5)
    span = limits[1] - limits[0]
    for i, (a, b) in enumerate(zip(original, improved)):
        ax.plot([a, b], [i, i], color=connector, linewidth=2.2, zorder=2)
        ax.scatter(a, i, s=87, facecolor=blue, edgecolor=blue_edge, linewidth=.85, zorder=3)
        ax.scatter(b, i, s=87, facecolor=burgundy, edgecolor=burgundy, linewidth=.85, zorder=4)
        if abs(a - b) < .045 * span:
            ax.annotate(formatter(a), (a, i), xytext=(-5, -12), textcoords="offset points",
                        ha="right", va="top", fontsize=9, color=blue_edge)
            ax.annotate(formatter(b), (b, i), xytext=(5, 12), textcoords="offset points",
                        ha="left", va="bottom", fontsize=9, color=burgundy)
        else:
            for value, side, color in [(a, -1 if a < b else 1, blue_edge),
                                       (b, 1 if a < b else -1, burgundy)]:
                ax.annotate(formatter(value), (value, i), xytext=(8 * side, 0),
                            textcoords="offset points", ha="left" if side > 0 else "right",
                            va="center", color=color, fontsize=10)
    save(fig, output, filename)


def forest(tests, output):
    labels = ["H1  Recovery MAE", "H2  Forecast MAE", "H3  Median order cost",
              "H4  Q80 order cost", "H5  Label × history interaction"]
    fig, ax = plt.subplots(figsize=(8.9, 4.65))
    fig.subplots_adjust(left=.34, right=.92, top=.73, bottom=.16)
    fig.text(.028, .95, "Hypotheses: effect size and uncertainty", fontsize=16, fontweight="semibold", va="top")
    fig.text(.028, .87, "Paired store-cluster bootstrap, 99% Bonferroni intervals (exploratory holdout)",
             fontsize=9.2, color=muted, va="top")
    results = list(tests.values())
    fig.legend(handles=[Line2D([0], [0], marker="o", linestyle="", color=burgundy, label="Supports directional hypothesis"),
                        Line2D([0], [0], marker="o", linestyle="", color=blue_edge, markerfacecolor=blue, label="Inconclusive or opposite")],
               loc="upper left", bbox_to_anchor=(.018, .80), ncol=2, frameon=False, fontsize=9.5)
    ax.axvline(0, color=muted, linewidth=1.1, linestyle=(0, (3, 3)))
    ax.grid(axis="x", color=grid, linewidth=.75)
    ax.set_axisbelow(True)
    lows, highs = [], []
    for i, result in enumerate(results):
        relative = result["relative_to_baseline"]
        denominator = result["normalization_baseline"]
        low, high = [v / denominator for v in result["ci_familywise"]]
        lows.append(low); highs.append(high)
        color = burgundy if result["status"] == "supported" else blue_edge
        ax.errorbar(relative, i, xerr=[[relative - low], [high - relative]], fmt="o",
                    markersize=7.5, color=color, markerfacecolor=burgundy if result["status"] == "supported" else blue,
                    elinewidth=2, capsize=3, zorder=3)
        ax.annotate(f"{relative:+.1%}", (relative, i), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=9, color=color)
    ax.set_xlim(min(min(lows), -.04) - .08, max(max(highs), .04) + .08)
    ax.set_ylim(4.5, -.5)
    ax.set_yticks(range(5), labels)
    for label in ax.get_yticklabels():
        label.set_horizontalalignment("left")
    ax.tick_params(axis="y", length=0, pad=180)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:+.0%}" if x else "0%"))
    ax.set_xlabel("Contrast relative to its baseline (negative = lower error or cost for H1–H4)", fontsize=9)
    save(fig, output, "hypotheses")



def architecture(output):
    fig, ax = plt.subplots(figsize=(11.6, 4.65))
    fig.subplots_adjust(left=.025, right=.975, bottom=.06, top=.97)
    ax.set(xlim=(-.008, 1.008), ylim=(0, 1))
    ax.axis("off")
    ax.text(0, .985, "Forecasting and replenishment architecture",
            fontsize=19, fontweight="semibold", va="top")
    ax.text(0, .905, "Local backtest and repeatable batch scoring",
            fontsize=11, color=muted, va="top")
    ax.text(0, .795, "Apache Airflow DAG", fontsize=12,
            fontweight="semibold", color=burgundy, va="bottom")
    ax.plot([0, 1], [.779, .779], color=connector, linewidth=1.2)

    width, gap, y, height = .179, .026, .40, .32
    stages = [
        ("Prepare", "FreshRetailNet-LT\nPyArrow + Parquet\nValidate and sample", blue_edge, "#e8eef0"),
        ("Features", "SQLite / PySpark\nHadoop filesystem\nPoint-in-time SQL", blue_edge, "#e8eef0"),
        ("Train & evaluate", "scikit-learn GBDT\nMedian and Q80\nC++17 cost simulation", burgundy, "#eee3e5"),
        ("Hypotheses", "Paired store bootstrap\nFive contrasts\nSensitivity tests", burgundy, "#eee3e5"),
        ("Reports", "Monitoring CSV\nPNG / SVG figures\nExperiment metrics", blue_edge, "#e8eef0"),
    ]

    def panel(x, bottom, w, h, title, body, edge, fill, title_size=12.8):
        patch = FancyBboxPatch((x, bottom), w, h, boxstyle="round,pad=0.005,rounding_size=0.012",
                               edgecolor=edge, facecolor=fill, linewidth=1.1)
        ax.add_patch(patch)
        ax.text(x + .011, bottom + h - .038, title, fontsize=title_size,
                fontweight="semibold", color=edge, va="top")
        ax.text(x + .011, bottom + h - .112, body, fontsize=10.4,
                linespacing=1.5, color=ink, va="top")

    def arrow(start, end):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11,
                                    linewidth=1.3, color=muted, shrinkA=0, shrinkB=0))

    for idx, (title, body, edge, fill) in enumerate(stages):
        x = idx * (width + gap)
        panel(x, y, width, height, title, body, edge, fill)
        if idx < len(stages) - 1:
            arrow((x + width + .007, y + height / 2),
                  (x + width + gap - .007, y + height / 2))

    lower_y, lower_h = .055, .23
    panel(.05, lower_y, .335, lower_h, "Exploratory analysis",
          "Jupyter / JupyterHub (sample and feature data)", blue_edge, cream)
    panel(.425, lower_y, .36, lower_h, "Batch scoring",
          "Saved models + features → order targets CSV", burgundy, cream)
    arrow((width + gap + width / 2, y - .007), (width + gap + width / 2, lower_y + lower_h + .008))
    arrow((2 * (width + gap) + width / 2, y - .007),
          (2 * (width + gap) + width / 2, lower_y + lower_h + .008))
    save(fig, output, "architecture")



def render(metrics_path, hypotheses_path, output):
    metric = json.loads(metrics_path.read_text())
    hypothesis = json.loads(hypotheses_path.read_text())
    cohorts = hypothesis["recovery_by_mask"]
    percent = lambda x: f"{x:.1%}"
    number = lambda x: f"{x:.2f}"
    pair_legend = ("Raw-sales model", "Stockout-aware model")
    dumbbell([f"{r['cohort'].replace('All stockout masks', 'All masks')}  (n={r['n']:,})" for r in cohorts],
             [r["uncorrected"] for r in cohorts], [r["historical_prior"] for r in cohorts],
             "Recovering hidden demand", "Actual hourly sales with empirical artificial stockout masks",
             ("Uncorrected sales", "Historical-prior recovery"), "MAE (lower is better)", output,
             "demand_recovery", number, (0, max(r["uncorrected"] for r in cohorts) * 1.22))
    folds = metric["folds"]
    labels = ["Validation 1", "Validation 2", "Official holdout"]
    dumbbell(labels, [f["forecast_metrics"]["raw"]["wape"] for f in folds],
             [f["forecast_metrics"]["recovered"]["wape"] for f in folds],
             "Does recovery improve forecast accuracy?", "Next-day forecasts, in-stock evaluation rows, rolling weeks",
             pair_legend, "WAPE (lower is better; zoomed axis)", output, "forecast_accuracy", percent, (.19, .32))
    dumbbell(labels + ["Holdout (Q80)"],
             [f["inventory_proxy"]["raw"]["mean_cost"] for f in folds] + [folds[-1]["inventory_proxy"]["raw_quantile"]["mean_cost"]],
             [f["inventory_proxy"]["recovered"]["mean_cost"] for f in folds] + [folds[-1]["inventory_proxy"]["quantile"]["mean_cost"]],
             "Forecasts become replenishment decisions", "Single-period cost proxy (shortage penalty 4× excess penalty)",
             pair_legend, "Mean simulated asymmetric cost (lower is better)", output, "inventory_cost", number, (0, 2.1))
    policy = folds[-1]["inventory_proxy"]
    dumbbell(["Median order", "Q80 order"], [policy[name]["fill_rate"] for name in ("raw", "raw_quantile")],
             [policy[name]["fill_rate"] for name in ("recovered", "quantile")],
             "Service levels on the official holdout", "Like-for-like comparison of order targets (in-stock evaluation cohort)",
             pair_legend, "Simulated fill rate (higher is better)", output, "fill_rate", percent, (0, 1.12))
    factor = hypothesis["factorial"]
    dumbbell(["All recorded labels", "In-stock labels only"],
             [factor["all_without"]["mae"], factor["clean_without"]["mae"]],
             [factor["all_with"]["mae"], factor["clean_with"]["mae"]],
             "Stockout history × training-label selection", "2×2 controlled GBDT ablation (December 2026 research extension)",
             ("Without stockout history", "With stockout history"), "MAE (lower is better; zoomed axis)",
             output, "label_ablation", lambda x: f"{x:.3f}", (.40, .53))
    forest(hypothesis["tests"], output)
    architecture(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=Path("artifacts/metrics.json"))
    parser.add_argument("--hypotheses", type=Path, default=Path("artifacts/hypotheses.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    render(args.metrics, args.hypotheses, args.output)


if __name__ == "__main__":
    main()
