"""Write the results of a run: one line per trained model, one line per method, and what it ran on."""

import csv
import json
import platform
import statistics
import subprocess
from collections.abc import Iterable
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from pokec_fairness import metrics
from pokec_fairness.data import Graph

SCORES = (
    "f1",
    "true_gap",
    "predicted_gap",
    "excess_gap",
    "probability_excess_gap",
    "demographic_parity",
    "equal_opportunity",
    "leakage",
)


def summarise(rows: list[dict]) -> list[dict]:
    """Mean and population standard deviation over seeds, for each method and hidden size."""
    groups: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["method"], row["hidden"]), []).append(row)
    summary = []
    for (method, hidden), members in groups.items():
        line = {"method": method, "hidden": hidden, "seeds": len(members)}
        for name in SCORES:
            values = [member[name] for member in members]
            line[f"{name}_mean"] = round(statistics.fmean(values), 4)
            line[f"{name}_std"] = round(float(np.std(values)), 4)
        summary.append(line)
    return summary


def format_summary(rows: list[dict]) -> str:
    """Table for the terminal: mean of each method, with the lowest and highest seed for the excess gap.

    The range is shown rather than a standard deviation, which says little about a handful of seeds.
    """
    header = f"{'method':<12} {'hidden':>6} {'seeds':>5} {'macro-F1':>9}"
    lines = [f"{header}   excess gap in points (lowest, highest seed)"]
    for line in summarise(rows):
        gaps = [
            row["excess_gap"]
            for row in rows
            if (row["method"], row["hidden"]) == (line["method"], line["hidden"])
        ]
        lines.append(
            f"{line['method']:<12} {line['hidden']:>6} {line['seeds']:>5} {line['f1_mean']:>9.3f}"
            f"   {line['excess_gap_mean']:+.2f} ({min(gaps):+.2f}, {max(gaps):+.2f})"
        )
    return "\n".join(lines)


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def describe_graph(graph: Graph) -> dict:
    """Aggregates only: sizes, label rate in each group, and how much edges stay inside groups."""
    valid = graph.valid.cpu().numpy()
    labels, groups = graph.y.cpu().numpy()[valid], graph.sensitive.cpu().numpy()[valid]
    return {
        "nodes": graph.y.numel(),
        "edges": graph.edge_index.shape[1],
        "features": len(graph.feature_names),
        "valid_nodes": int(valid.sum()),
        "valid_nodes_in_group_1": int(groups.sum()),
        "label_rate_group_0": round(float(labels[groups == 0].mean()), 4),
        "label_rate_group_1": round(float(labels[groups == 1].mean()), 4),
        "true_gap": round(metrics.group_gap(labels, groups), 2),
        "assortativity": round(
            metrics.assortativity(graph.edge_index.cpu().numpy(), graph.sensitive.cpu().numpy()), 3
        ),
    }


def describe_machine(device: torch.device) -> dict:
    libraries = ("torch", "torch-geometric", "scikit-learn", "numpy", "polars")
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else _cpu_name(),
        "threads": torch.get_num_threads(),
        "python": platform.python_version(),
        **{name: version(name) for name in libraries},
        "commit": _commit(),
    }


def _cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _commit(root: Path = Path(__file__).parents[2]) -> str:
    """Commit of the code that ran, marked ``-modified`` if the code differs from it.

    Changes to ``results/`` do not count: a run rewrites these files itself.
    """

    def git(*arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-C", str(root), *arguments], capture_output=True, text=True, check=False
        )

    commit = git("rev-parse", "HEAD").stdout.strip()
    if not commit:
        return "unknown"
    unchanged = git("diff", "--quiet", "HEAD", "--", "src", "configs", "uv.lock").returncode == 0
    return commit if unchanged else f"{commit}-modified"


def write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
