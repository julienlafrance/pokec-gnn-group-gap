"""Run an experiment: every method, hidden size and seed, each one trained from scratch and scored once.

``METHODS`` maps a method name to a function ``(graph, split, experiment, hidden, seed) -> Outcome``.
"""

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from torch import nn

from pokec_fairness import metrics, mitigation
from pokec_fairness.config import Experiment
from pokec_fairness.data import Graph, Split, split_nodes
from pokec_fairness.models import MLP, FairGNN, GraphSAGE
from pokec_fairness.training import TrainingLog, fit, macro_f1


@dataclass(frozen=True)
class Outcome:
    """Predicted labels and probabilities of the positive label for the test nodes.

    ``embeddings`` covers all nodes, and is only set when leakage is to be measured.
    """

    predictions: np.ndarray
    probabilities: np.ndarray
    log: TrainingLog
    embeddings: np.ndarray | None = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def classification_loss(
    graph: Graph, train: torch.Tensor, weights: torch.Tensor | None = None
) -> Callable[[nn.Module], torch.Tensor]:
    """Mean cross-entropy over ``train``: an index, where a repeated node counts as many times."""

    def loss(model: nn.Module) -> torch.Tensor:
        logits = model(graph.x, graph.edge_index)[train]
        if weights is None:
            return F.cross_entropy(logits, graph.y[train])
        return (F.cross_entropy(logits, graph.y[train], reduction="none") * weights).mean()

    return loss


def train_classifier(
    model: nn.Module,
    graph: Graph,
    split: Split,
    experiment: Experiment,
    train: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> TrainingLog:
    loss = classification_loss(graph, split.train if train is None else train, weights)
    return fit(model, graph, split.val, loss, experiment.training)


def make_graphsage(graph: Graph, experiment: Experiment, hidden: int) -> GraphSAGE:
    return GraphSAGE(graph.x.shape[1], hidden, experiment.training.dropout).to(graph.x.device)


@torch.no_grad()
def predict(model: nn.Module, graph: Graph, split: Split) -> tuple[np.ndarray, np.ndarray]:
    """Predicted label and probability of the positive label, for each test node."""
    logits = model(graph.x, graph.edge_index)[split.test]
    return logits.argmax(dim=1).cpu().numpy(), logits.softmax(dim=1)[:, 1].cpu().numpy()


@torch.no_grad()
def embed(model: nn.Module, graph: Graph) -> np.ndarray:
    return model.embed(graph.x, graph.edge_index).cpu().numpy()


def run_mlp(graph: Graph, split: Split, experiment: Experiment, hidden: int, seed: int) -> Outcome:
    """Control without the graph: what the features alone produce."""
    model = MLP(graph.x.shape[1], hidden, experiment.training.dropout).to(graph.x.device)
    log = train_classifier(model, graph, split, experiment)
    return Outcome(*predict(model, graph, split), log, embed(model, graph))


def run_graphsage(graph: Graph, split: Split, experiment: Experiment, hidden: int, seed: int) -> Outcome:
    model = make_graphsage(graph, experiment, hidden)
    log = train_classifier(model, graph, split, experiment)
    return Outcome(*predict(model, graph, split), log, embed(model, graph))


def run_resampling(graph: Graph, split: Split, experiment: Experiment, hidden: int, seed: int) -> Outcome:
    repeated = mitigation.oversample(split.train, graph.y, graph.sensitive, seed)
    model = make_graphsage(graph, experiment, hidden)
    log = train_classifier(model, graph, split, experiment, train=repeated)
    return Outcome(*predict(model, graph, split), log)


def training_weights(graph: Graph, split: Split) -> torch.Tensor:
    labels, groups = graph.y[split.train].cpu().numpy(), graph.sensitive[split.train].cpu().numpy()
    return torch.from_numpy(mitigation.independence_weights(labels, groups)).to(graph.x.device)


def run_reweighting(graph: Graph, split: Split, experiment: Experiment, hidden: int, seed: int) -> Outcome:
    model = make_graphsage(graph, experiment, hidden)
    log = train_classifier(model, graph, split, experiment, weights=training_weights(graph, split))
    return Outcome(*predict(model, graph, split), log)


def run_fairdrop(graph: Graph, split: Split, experiment: Experiment, hidden: int, seed: int) -> Outcome:
    thinned = replace(
        graph, edge_index=mitigation.drop_same_group_edges(graph.edge_index, graph.sensitive, seed)
    )
    model = make_graphsage(thinned, experiment, hidden)
    log = train_classifier(model, thinned, split, experiment)
    return Outcome(*predict(model, thinned, split), log)


def run_fairgnn(graph: Graph, split: Split, experiment: Experiment, hidden: int, seed: int) -> Outcome:
    model = FairGNN(graph.x.shape[1], hidden, experiment.training.dropout).to(graph.x.device)

    def loss(model: nn.Module) -> torch.Tensor:
        labels, groups = model.forward_both(graph.x, graph.edge_index)
        train = split.train
        return F.cross_entropy(labels[train], graph.y[train]) + F.cross_entropy(
            groups[train], graph.sensitive[train]
        )

    log = fit(model, graph, split.val, loss, experiment.training)
    return Outcome(*predict(model, graph, split), log)


def run_inlp(graph: Graph, split: Split, experiment: Experiment, hidden: int, seed: int) -> Outcome:
    """Clean the embeddings of a plain GraphSAGE, then classify them with a logistic regression."""
    model = make_graphsage(graph, experiment, hidden)
    log = train_classifier(model, graph, split, experiment)
    raw = embed(model, graph)
    train, test = split.train.cpu().numpy(), split.test.cpu().numpy()
    labels, groups = graph.y.cpu().numpy(), graph.sensitive.cpu().numpy()
    cleaned = mitigation.project(raw, mitigation.nullspace_projection(raw[train], groups[train], seed))
    classifier = LogisticRegression(max_iter=1000, random_state=seed).fit(cleaned[train], labels[train])
    probabilities = classifier.predict_proba(cleaned[test])[:, 1]
    return Outcome(classifier.predict(cleaned[test]), probabilities, log, cleaned)


METHODS = {
    "mlp": run_mlp,
    "graphsage": run_graphsage,
    "resampling": run_resampling,
    "reweighting": run_reweighting,
    "fairdrop": run_fairdrop,
    "fairgnn": run_fairgnn,
    "inlp": run_inlp,
}


def score(outcome: Outcome, graph: Graph, split: Split, seed: int) -> dict[str, float]:
    """Metrics of one trained model on the test nodes."""
    labels, groups = graph.y[split.test].cpu().numpy(), graph.sensitive[split.test].cpu().numpy()
    predictions = outcome.predictions
    leakage = float("nan")
    if outcome.embeddings is not None:
        train, test = split.train.cpu().numpy(), split.test.cpu().numpy()
        leakage = metrics.sensitive_leakage(
            outcome.embeddings[train],
            graph.sensitive[split.train].cpu().numpy(),
            outcome.embeddings[test],
            groups,
            seed,
        )
    return {
        "f1": macro_f1(torch.from_numpy(labels), torch.from_numpy(predictions)),
        "true_gap": metrics.group_gap(labels, groups),
        "predicted_gap": metrics.group_gap(predictions, groups),
        "excess_gap": metrics.excess_gap(predictions, labels, groups),
        "probability_excess_gap": metrics.excess_gap(outcome.probabilities, labels, groups),
        "demographic_parity": metrics.demographic_parity_difference(predictions, groups),
        "equal_opportunity": metrics.equal_opportunity_difference(predictions, labels, groups),
        "leakage": leakage,
    }


def run_case(graph: Graph, experiment: Experiment, method: str, hidden: int, seed: int) -> dict:
    """Train and score one method for one seed. The seed drives the split, the weights and the sampling."""
    start = time.perf_counter()
    set_seed(seed)
    split = split_nodes(graph, seed)
    outcome = METHODS[method](graph, split, experiment, hidden, seed)
    row = {"method": method, "hidden": hidden, "seed": seed, **score(outcome, graph, split, seed)}
    log = outcome.log
    return row | {
        "epochs": log.epochs,
        "best_epoch": log.best_epoch,
        "first_loss": log.losses[0],
        "last_loss": log.losses[-1],
        "best_val_f1": max(log.val_f1),
        "seconds": round(time.perf_counter() - start, 2),
    }
