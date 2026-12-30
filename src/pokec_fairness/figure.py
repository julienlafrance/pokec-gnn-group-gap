"""Draw the excess gap of every method, seed by seed."""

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
def read_runs(path: Path, hidden: int) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [row for row in csv.DictReader(stream) if int(row["hidden"]) == hidden]


def draw_excess_gaps(runs: Path, check: Path, output: Path, hidden: int) -> None:
    """One row per method: a pale dot for each seed, a dark bar and a number for their mean.

    ``check`` is the run without the users who only declared university.
    """
    main, without_university = read_runs(runs, hidden), read_runs(check, hidden)
    panels = (
        ("Predicted labels", main, "excess_gap"),
        ("Predicted labels, without the users\nwho only declared university", without_university, "excess_gap"),
        ("Predicted probabilities,\nbefore the threshold", main, "probability_excess_gap"),
    )
    methods = list(dict.fromkeys(row["method"] for row in main))
    seeds = len({row["seed"] for row in main})

    figure, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True, sharex=True, layout="constrained")
    for axis, (title, rows, column) in zip(axes, panels, strict=True):
        draw_panel(axis, rows, column, methods)
        axis.set_title(title, loc="left", fontsize=10.5, color=INK)
    axes[0].set_yticks(range(len(methods)), [LABELS[method] for method in methods], color=INK, fontsize=10)
    axes[0].set_ylim(len(methods) - 0.5, -0.75)
    figure.supxlabel(
        "Excess gap: gap given by the model minus gap in the data, in points (0: same gap as the data)."
        f"\nDots: {seeds} seeds. Bars: means. Hidden size {hidden}. Empty rows: not run.",
        fontsize=9,
        color=SECONDARY,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, facecolor="white", metadata={"Software": None})
    plt.close(figure)


def draw_panel(axis: plt.Axes, rows: list[dict], column: str, methods: list[str]) -> None:
    axis.axvline(0, color=SECONDARY, linewidth=1, zorder=1)
    for position, method in enumerate(methods):
        values = [float(row[column]) for row in rows if row["method"] == method]
        if not values:
            continue
        mean = sum(values) / len(values)
        axis.scatter(values, [position] * len(values), s=42, color=MARK, alpha=0.4, linewidth=0, zorder=2)
        axis.vlines(mean, position - 0.24, position + 0.24, color=INK, linewidth=2, zorder=3)
        label = axis.annotate(f"{mean:+.1f}", (mean, position - 0.28), ha="center", va="bottom")
        label.set(fontsize=9, color=INK, path_effects=[withStroke(linewidth=3, foreground="white")])
    axis.set_axisbelow(True)
    axis.xaxis.grid(True, color=GRID, linewidth=0.8)
    axis.tick_params(length=0, colors=SECONDARY, labelsize=9)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(AXIS)
