"""Probe trained models without retraining them: shuffle a feature, add noise, remove edges."""

from collections import defaultdict
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from pokec_fairness import metrics
from pokec_fairness.config import Experiment
from pokec_fairness.data import Graph, Split, split_nodes
from pokec_fairness.experiment import make_graphsage, set_seed, train_classifier, training_weights
from pokec_fairness.training import macro_f1

SHUFFLES = 5
NOISE_LEVELS = (0.1, 0.3, 0.5)
EDGE_DROP_RATES = (0.1, 0.3, 0.5, 1.0)


def train_model(
    graph: Graph, split: Split, experiment: Experiment, hidden: int, seed: int, reweight: bool = False
) -> nn.Module:
    """The same model as the ``graphsage`` or ``reweighting`` method of the experiment."""
    set_seed(seed)
    model = make_graphsage(graph, experiment, hidden)
    weights = training_weights(graph, split) if reweight else None
    train_classifier(model, graph, split, experiment, weights=weights)
    return model


def scorer(model: nn.Module, graph: Graph, split: Split) -> Callable[..., tuple[float, float]]:
    """Return a function giving (macro-F1, excess gap) on the test nodes for modified inputs."""
    labels, groups = graph.y[split.test].cpu(), graph.sensitive[split.test].cpu().numpy()

    @torch.no_grad()
    def score(x: torch.Tensor = graph.x, edge_index: torch.Tensor = graph.edge_index) -> tuple[float, float]:
        predictions = model(x, edge_index)[split.test].argmax(dim=1).cpu()
        return macro_f1(labels, predictions), metrics.excess_gap(predictions.numpy(), labels.numpy(), groups)

    return score


def permutation_importance(graph: Graph, experiment: Experiment, hidden: int, seed: int) -> list[dict]:
    """Loss of macro-F1, and change of the excess gap, when one feature is shuffled across all nodes."""
    split = split_nodes(graph, seed)
    score = scorer(train_model(graph, split, experiment, hidden, seed), graph, split)
    f1, excess = score()
    rng = np.random.default_rng(seed)
    x = graph.x.clone()
    rows = []
    for column, name in enumerate(graph.feature_names):
        shuffled = []
        for _ in range(SHUFFLES):
            order = torch.from_numpy(rng.permutation(x.shape[0])).to(x.device)
            x[:, column] = graph.x[order, column]
            shuffled.append(score(x=x))
        x[:, column] = graph.x[:, column]
        mean_f1, mean_excess = np.mean(shuffled, axis=0)
        rows.append({"feature": name, "f1_drop": f1 - mean_f1, "excess_gap_change": mean_excess - excess})
    return rows


def perturbations(graph: Graph, experiment: Experiment, hidden: int, seed: int) -> list[dict]:
    """Scores of the plain and the reweighted model under Gaussian noise and random edge removal."""
    split = split_nodes(graph, seed)
    noise = torch.randn(graph.x.shape, generator=torch.Generator().manual_seed(seed)).to(graph.x.device)
    rows = []
    for method, reweight in (("graphsage", False), ("reweighting", True)):
        score = scorer(train_model(graph, split, experiment, hidden, seed, reweight), graph, split)

        def record(kind: str, level: float, scores: tuple[float, float], method: str = method) -> None:
            rows.append(
                {"method": method, "perturbation": kind, "level": level, "f1": scores[0], "excess": scores[1]}
            )

        record("none", 0.0, score())
        for level in NOISE_LEVELS:
            record("feature noise", level, score(x=graph.x + noise * level))
        for rate in EDGE_DROP_RATES:
            record("edges removed", rate, score(edge_index=remove_edges(graph.edge_index, rate, seed)))
    return rows


def remove_edges(edge_index: torch.Tensor, rate: float, seed: int) -> torch.Tensor:
    """Keep a random share ``1 - rate`` of the edges."""
    total = edge_index.shape[1]
    kept = np.random.default_rng(seed).choice(total, size=int(total * (1 - rate)), replace=False)
    return edge_index[:, torch.from_numpy(np.sort(kept)).to(edge_index.device)]


def summarise_importance(rows: list[dict], graph: Graph) -> list[dict]:
    """Average over seeds, most important first, with the correlation between feature and group."""
    valid = graph.valid.cpu().numpy()
    features, groups = graph.x.cpu().numpy()[valid], graph.sensitive.cpu().numpy()[valid]
    drops, changes = defaultdict(list), defaultdict(list)
    for row in rows:
        drops[row["feature"]].append(row["f1_drop"])
        changes[row["feature"]].append(row["excess_gap_change"])
    summary = [
        {
            "feature": name,
            "f1_drop_mean": round(float(np.mean(drops[name])), 5),
            "f1_drop_std": round(float(np.std(drops[name])), 5),
            "excess_gap_change_mean": round(float(np.mean(changes[name])), 3),
            "correlation_with_group": round(_correlation(features[:, column], groups), 3),
        }
        for column, name in enumerate(graph.feature_names)
    ]
    return sorted(summary, key=lambda line: -line["f1_drop_mean"])


def _correlation(feature: np.ndarray, groups: np.ndarray) -> float:
    return float(np.corrcoef(feature, groups)[0, 1]) if feature.std() > 0 else 0.0


def summarise_perturbations(rows: list[dict]) -> list[dict]:
    """Mean and population standard deviation over seeds."""
    cases = defaultdict(list)
    for row in rows:
        cases[row["method"], row["perturbation"], row["level"]].append((row["f1"], row["excess"]))
    summary = []
    for (method, kind, level), scores in cases.items():
        (f1, excess), (f1_std, excess_std) = np.mean(scores, axis=0), np.std(scores, axis=0)
        summary.append(
            {
                "method": method,
                "perturbation": kind,
                "level": level,
                "f1_mean": round(float(f1), 4),
                "f1_std": round(float(f1_std), 4),
                "excess_gap_mean": round(float(excess), 2),
                "excess_gap_std": round(float(excess_std), 2),
            }
        )
    return summary
