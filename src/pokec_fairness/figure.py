"""Draw the excess gap of every method, seed by seed, after and before the 0.5 threshold."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402

INK, SECONDARY, AXIS, GRID, MARK = "#191919", "#666666", "#c2c2c2", "#e7e7e7", "#257de0"
LABELS = {
    "mlp": "MLP (no graph)",
    "graphsage": "GraphSAGE",
    "resampling": "+ resampling",
    "reweighting": "+ reweighting",
    "fairdrop": "+ FairDrop",
    "fairgnn": "FairGNN adversary",
    "inlp": "+ INLP",
}
PANELS = (
    ("excess_gap", "In the predicted labels"),
    ("probability_excess_gap", "In the predicted probabilities, before the threshold"),
)


def draw_excess_gaps(runs: Path, output: Path, hidden: int) -> None:
    """One row per method: a pale dot for each seed, a dark bar and a number for their mean."""
    with runs.open(encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["hidden"]) == hidden]
    methods = list(dict.fromkeys(row["method"] for row in rows))
    seeds = len({row["seed"] for row in rows})

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True, sharex=True, layout="constrained")
    for axis, (column, title) in zip(axes, PANELS, strict=True):
        axis.axvline(0, color=SECONDARY, linewidth=1, zorder=1)
        for position, method in enumerate(methods):
            values = [float(row[column]) for row in rows if row["method"] == method]
            mean = sum(values) / len(values)
            axis.scatter(values, [position] * len(values), s=42, color=MARK, alpha=0.4, linewidth=0, zorder=2)
            axis.vlines(mean, position - 0.24, position + 0.24, color=INK, linewidth=2, zorder=3)
            label = axis.annotate(f"{mean:+.1f}", (mean, position - 0.28), ha="center", va="bottom")
            label.set(fontsize=9, color=INK, path_effects=[withStroke(linewidth=3, foreground="white")])
        axis.set_title(title, loc="left", fontsize=10.5, color=INK)
        axis.set_axisbelow(True)
        axis.xaxis.grid(True, color=GRID, linewidth=0.8)
        axis.tick_params(length=0, colors=SECONDARY, labelsize=9)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color(AXIS)
    axes[0].set_yticks(range(len(methods)), [LABELS[method] for method in methods], color=INK, fontsize=10)
    axes[0].set_ylim(len(methods) - 0.5, -0.75)
    figure.supxlabel(
        "Excess gap: gap given by the model minus gap in the data, in points (0: same gap as the data)."
        f"\nDots: {seeds} seeds. Bars: means. Hidden size {hidden}.",
        fontsize=9,
        color=SECONDARY,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, facecolor="white", metadata={"Software": None})
    plt.close(figure)
