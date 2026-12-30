"""Corrections applied before training (examples, weights, edges) or after it (embeddings)."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

SOLVER_THREADS = 4


def oversample(train: torch.Tensor, y: torch.Tensor, sensitive: torch.Tensor, seed: int) -> torch.Tensor:
    """Repeat training indices until every label x group cell is as large as the largest one.

    The result contains duplicates, so it must be used as an index. Turning it into a boolean mask
    removes them and gives back the original training set.
    """
    nodes = train.cpu().numpy()
    cells = (y[train] * 2 + sensitive[train]).cpu().numpy()
    names, sizes = np.unique(cells, return_counts=True)
    largest = sizes.max()

    copies = np.zeros(names.max() + 1, dtype=np.int64)
    copies[names] = largest // sizes
    parts = [np.repeat(nodes, copies[cells])]

    rng = np.random.default_rng(seed)
    for name, size in zip(names, sizes, strict=True):
        missing = largest % size
        if missing:
            parts.append(rng.choice(nodes[cells == name], size=missing, replace=True))
    return torch.from_numpy(np.concatenate(parts)).to(train.device)


def independence_weights(y: np.ndarray, sensitive: np.ndarray) -> np.ndarray:
    """Weights ``P(s) P(y) / P(s, y)`` that make label and group independent (Kamiran & Calders, 2012).

    They are rescaled to sum to the number of examples, which keeps the magnitude of the loss.
    """
    weights = np.ones(y.size, dtype=np.float64)
    for group in np.unique(sensitive):
        for label in np.unique(y):
            cell = (sensitive == group) & (y == label)
            if cell.any():
                expected = float((sensitive == group).mean()) * float((y == label).mean())
                weights[cell] = expected / (int(cell.sum()) / y.size)
    weights *= y.size / weights.sum()
    return weights.astype(np.float32)


def drop_same_group_edges(
    edge_index: torch.Tensor,
    sensitive: torch.Tensor,
    seed: int,
    drop_rate: float = 0.3,
    same_group_factor: float = 2.0,
) -> torch.Tensor:
    """Remove edges at random, ``same_group_factor`` times more often inside a group than between groups.

    After FairDrop (Spinelli et al., 2021), with one draw before training instead of one per epoch.
    """
    source, target = edge_index.cpu()
    same_group = sensitive.cpu()[source] == sensitive.cpu()[target]
    same_group_rate = torch.tensor(drop_rate * same_group_factor).clamp(max=1.0)
    rates = torch.where(same_group, same_group_rate, torch.tensor(drop_rate))
    kept = torch.bernoulli(1.0 - rates, generator=torch.Generator().manual_seed(seed)).bool()
    return edge_index[:, kept.to(edge_index.device)]


def nullspace_projection(
    embeddings: np.ndarray, sensitive: np.ndarray, seed: int, iterations: int = 10, slack: float = 0.05
) -> np.ndarray:
    """Matrix removing the directions a linear probe uses to read a binary group.

    Iterative nullspace projection (Ravfogel et al., 2020). Stops early once the probe's training
    accuracy falls below ``0.5 + slack``. This threshold ignores the class sizes: when one group is
    larger than that share, a probe that always answers the larger group does not stop the iterations.
    """
    current = embeddings.astype(np.float64)
    size = current.shape[1]
    projection = np.eye(size)
    with threadpool_limits(limits=SOLVER_THREADS):
        for _ in range(iterations):
            probe = LogisticRegression(max_iter=1000, random_state=seed).fit(current, sensitive)
            if probe.score(current, sensitive) < 0.5 + slack:
                break
            left, singular, _ = np.linalg.svd(probe.coef_.T, full_matrices=False)
            directions = left[:, singular > 1e-8]
            step = np.eye(size) - directions @ directions.T
            projection = projection @ step
            current = current @ step
    return projection.astype(np.float32)


def project(embeddings: np.ndarray, projection: np.ndarray) -> np.ndarray:
    return (embeddings.astype(np.float64) @ projection).astype(np.float32)
