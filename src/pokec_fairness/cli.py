"""Command line of the study: download a subset, run an experiment, probe the models, draw the figure."""

import argparse
import os
import time
from pathlib import Path

import torch

from pokec_fairness import probes, report
from pokec_fairness.config import load_experiment
from pokec_fairness.data import DATASETS, load_graph
from pokec_fairness.download import download
from pokec_fairness.experiment import METHODS, run_case
from pokec_fairness.figure import draw_excess_gaps


def main(arguments: list[str] | None = None) -> None:
    options = _parser().parse_args(arguments)
    options.command(options)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pokec-fairness", description=__doc__)
    commands = parser.add_subparsers(required=True)

    data = commands.add_parser("data", help="download a Pokec subset and check it")
    data.add_argument("dataset", choices=sorted(DATASETS))
    data.add_argument("--data", type=Path, default=Path("data"))
    data.set_defaults(command=_data)

    run = commands.add_parser("run", help="train and score every case of an experiment")
    run.add_argument("config", type=Path)
    run.add_argument("--data", type=Path, default=Path("data"))
    run.add_argument("--output", type=Path, help="directory of the results (default: results/<experiment>)")
    run.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    run.add_argument("--methods", nargs="+", choices=METHODS, help="override the methods of the config")
    run.add_argument("--seeds", nargs="+", type=int, help="override the seeds of the config")
    run.add_argument("--hidden", nargs="+", type=int, help="override the hidden sizes of the config")
    run.set_defaults(command=_run)

    probe = commands.add_parser("probe", help="feature importance, and behaviour under perturbed inputs")
    probe.add_argument("config", type=Path)
    probe.add_argument("--data", type=Path, default=Path("data"))
    probe.add_argument("--output", type=Path, help="directory of the results (default: results/<experiment>)")
    probe.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    probe.add_argument("--seeds", nargs="+", type=int, help="override the seeds of the config")
    probe.add_argument("--hidden", type=int, default=256)
    probe.set_defaults(command=_probe)

    figure = commands.add_parser("figure", help="draw the excess gaps of a finished run")
    figure.add_argument("runs", type=Path, help="the runs.csv file written by `run`")
    figure.add_argument("check", type=Path, help="the same for the run without university-only users")
    figure.add_argument("output", type=Path)
    figure.add_argument("--hidden", type=int, default=256)
    figure.set_defaults(command=_figure)
    return parser


def _data(options: argparse.Namespace) -> None:
    download(DATASETS[options.dataset], options.data / options.dataset)


def _deterministic_device(name: str) -> torch.device:
    """Select the device and make repeated runs on it identical.

    Neighbour aggregation on a GPU sums in an arbitrary order by default, which is enough to move the
    excess gap of a single seed by more than a point.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    return torch.device(name)


def _run(options: argparse.Namespace) -> None:
    experiment = load_experiment(options.config)
    methods = options.methods or experiment.methods
    seeds = options.seeds or experiment.seeds
    hidden_dims = options.hidden or experiment.hidden_dims
    output = options.output or Path("results") / experiment.name
    device = _deterministic_device(options.device)

    graph = load_graph(experiment, options.data)
    description = report.describe_graph(graph)
    print(f"{experiment.name}: {description}")
    graph = graph.to(device)

    start = time.perf_counter()
    rows = []
    for hidden in hidden_dims:
        for method in methods:
            for seed in seeds:
                row = run_case(graph, experiment, method, hidden, seed)
                rows.append(row)
                report.write_csv(output / "runs.csv", rows)  # after every model: a long run can be followed
                print(
                    f"{method:<12} hidden={hidden} seed={seed:<3} epochs={row['epochs']:<4}"
                    f" loss {row['first_loss']:.3f} -> {row['last_loss']:.3f}"
                    f" F1={row['f1']:.3f} excess gap={row['excess_gap']:+.1f} points"
                    f" ({row['seconds']:.0f} s)",
                    flush=True,
                )
    elapsed = time.perf_counter() - start

    summary = report.summarise(rows)
    report.write_csv(output / "summary.csv", summary)
    report.write_json(
        output / "run.json",
        {
            "config": str(options.config),
            "graph": description,
            "models_trained": len(rows),
            "seconds": round(elapsed),
            "machine": report.describe_machine(device),
        },
    )
    print(f"\n{len(rows)} models trained in {elapsed:.0f} s on {device}")
    print(f"True gap: {description['true_gap']:+.2f} points")
    print(f"{'method':<12} {'hidden':>6} {'macro-F1':>9} {'excess gap (points)':>20}")
    for line in summary:
        gap = f"{line['excess_gap_mean']:+.1f} ± {line['excess_gap_std']:.1f}"
        print(f"{line['method']:<12} {line['hidden']:>6} {line['f1_mean']:>9.3f} {gap:>20}")
    print(f"Written to {output}/")


def _probe(options: argparse.Namespace) -> None:
    experiment = load_experiment(options.config)
    seeds = options.seeds or experiment.seeds
    output = options.output or Path("results") / experiment.name
    device = _deterministic_device(options.device)
    graph = load_graph(experiment, options.data).to(device)

    start = time.perf_counter()
    importance, perturbed = [], []
    for seed in seeds:
        importance += probes.permutation_importance(graph, experiment, options.hidden, seed)
        perturbed += probes.perturbations(graph, experiment, options.hidden, seed)
        print(f"seed={seed} done after {time.perf_counter() - start:.0f} s", flush=True)
    report.write_csv(output / "importance.csv", probes.summarise_importance(importance, graph))
    report.write_csv(output / "perturbations.csv", probes.summarise_perturbations(perturbed))
    report.write_json(
        output / "probe.json",
        {
            "config": str(options.config),
            "hidden": options.hidden,
            "seeds": list(seeds),
            "seconds": round(time.perf_counter() - start),
            "machine": report.describe_machine(device),
        },
    )
    print(f"Written to {output}/importance.csv and {output}/perturbations.csv")


def _figure(options: argparse.Namespace) -> None:
    draw_excess_gaps(options.runs, options.check, options.output, options.hidden)
    print(f"Written to {options.output}")
