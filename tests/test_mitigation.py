"""Each correction does what it claims, on inputs small enough to check by hand."""

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression

from pokec_fairness import mitigation


def test_oversampling_levels_the_cells_and_keeps_every_node():
    # Cells (label, group): (0, 0) has 5 nodes, (0, 1) has 2, (1, 0) has 1, (1, 1) has 1. Node 0 is not used.
    y = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
    sensitive = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 0, 1])
    train = torch.arange(1, 10)
    repeated = mitigation.oversample(train, y, sensitive, seed=0)
    cells = (y * 2 + sensitive)[repeated]
    assert torch.bincount(cells).tolist() == [5, 5, 5, 5]
    assert set(repeated.tolist()) == set(train.tolist())


def test_weights_match_the_formula():
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    sensitive = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # P(s) = P(y) = 1/2. Cells hold 3/8 or 1/8: weights (1/4)/(3/8) = 2/3 and (1/4)/(1/8) = 2.
    expected = [2 / 3, 2 / 3, 2 / 3, 2, 2, 2 / 3, 2 / 3, 2 / 3]
    weights = mitigation.independence_weights(y, sensitive)
    assert weights == pytest.approx(expected)
    # Weighted label rates are then equal in both groups.
    rates = [np.average(y[sensitive == group], weights=weights[sensitive == group]) for group in (0, 1)]
    assert rates == pytest.approx([0.5, 0.5])


def test_same_group_edges_are_dropped_twice_as_often():
    sensitive = torch.tensor([0, 0, 1])
    same = torch.tensor([[0], [1]]).repeat(1, 10_000)
    across = torch.tensor([[0], [2]]).repeat(1, 10_000)
    kept = mitigation.drop_same_group_edges(torch.cat([same, across], dim=1), sensitive, seed=0)
    kept_same = int((kept[1] == 1).sum())
    assert kept_same / 10_000 == pytest.approx(0.4, abs=0.02)
    assert (kept.shape[1] - kept_same) / 10_000 == pytest.approx(0.7, abs=0.02)


def test_projection_hides_the_group_and_keeps_the_rest():
    rng = np.random.default_rng(0)
    group, label = rng.integers(0, 2, 1_000), rng.integers(0, 2, 1_000)
    embeddings = rng.normal(size=(1_000, 8)).astype(np.float32)
    embeddings[:, 0] += 5 * group
    embeddings[:, 1] += 5 * label
    projection = mitigation.nullspace_projection(embeddings, group, seed=0)
    cleaned = mitigation.project(embeddings, projection)

    def accuracy(features, target):
        return LogisticRegression(max_iter=1000).fit(features, target).score(features, target)

    assert accuracy(embeddings, group) > 0.95
    assert accuracy(cleaned, group) < 0.6
    assert accuracy(cleaned, label) > 0.95
