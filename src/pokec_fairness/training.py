"""The training loop shared by every method: full-batch Adam, early stopping on validation macro-F1."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from sklearn.metrics import f1_score
from torch import nn

from pokec_fairness.config import Training
from pokec_fairness.data import Graph


@dataclass(frozen=True)
class TrainingLog:
    """Evidence that a model was trained: one loss and one validation score per epoch."""

    losses: tuple[float, ...]
    val_f1: tuple[float, ...]

    @property
    def epochs(self) -> int:
        return len(self.losses)

    @property
    def best_epoch(self) -> int:
        return self.val_f1.index(max(self.val_f1)) + 1


def macro_f1(labels: torch.Tensor, predictions: torch.Tensor) -> float:
    return float(f1_score(labels.cpu().numpy(), predictions.cpu().numpy(), average="macro", zero_division=0))


def fit(
    model: nn.Module,
    graph: Graph,
    val: torch.Tensor,
    loss: Callable[[nn.Module], torch.Tensor],
    training: Training,
) -> TrainingLog:
    """Minimise ``loss(model)``, then restore the weights of the epoch with the best validation macro-F1."""
    optimiser = torch.optim.Adam(
        model.parameters(), lr=training.learning_rate, weight_decay=training.weight_decay
    )
    best_f1, best_weights, epochs_without_progress = 0.0, None, 0
    losses, scores = [], []
    for _ in range(training.max_epochs):
        model.train()
        optimiser.zero_grad()
        value = loss(model)
        value.backward()
        optimiser.step()

        model.eval()
        with torch.no_grad():
            predictions = model(graph.x, graph.edge_index)[val].argmax(dim=1)
        score = macro_f1(graph.y[val], predictions)
        losses.append(value.item())
        scores.append(score)

        if score > best_f1:
            best_f1, epochs_without_progress = score, 0
            best_weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        else:
            epochs_without_progress += 1
            if epochs_without_progress >= training.patience:
                break
    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()
    return TrainingLog(tuple(losses), tuple(scores))
