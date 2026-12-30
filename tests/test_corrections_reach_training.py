"""Resampling and reweighting must reach the training loop.

``oversample`` returns an index with duplicates. Converted to a boolean mask, as an earlier version of the
experiment did, it becomes the original training set again: the method then silently equals the baseline.
Testing ``oversample`` alone cannot see that, so the first test goes through the methods as they are run.
"""

import numpy as np
import pytest
import torch

from pokec_fairness import experiment as runner
from pokec_fairness import mitigation
from pokec_fairness.data import split_nodes


def run(method, graph, experiment):
    runner.set_seed(0)
    return runner.METHODS[method](graph, split_nodes(graph, 0), experiment, hidden=8, seed=0)


@pytest.mark.parametrize("method", ["resampling", "reweighting"])
def test_the_correction_changes_the_training(graph, experiment, method):
    plain = run("graphsage", graph, experiment)
    corrected = run(method, graph, experiment)
    # Same seed, same split, same initial weights: only the training examples or their weights differ.
    assert plain.log.losses[0] != corrected.log.losses[0]
    assert plain.log.losses[-1] != corrected.log.losses[-1]


def test_a_repeated_node_counts_as_many_times_in_the_loss(graph):
    split = split_nodes(graph, 0)
    repeated = mitigation.oversample(split.train, graph.y, graph.sensitive, seed=0)
    logits = torch.randn(graph.y.numel(), 2, generator=torch.Generator().manual_seed(0))
    loss = runner.classification_loss(graph, repeated)(lambda x, edge_index: logits)

    copies = np.bincount(repeated.numpy(), minlength=graph.y.numel())
    log_probabilities = logits - logits.logsumexp(dim=1, keepdim=True)
    per_node = -log_probabilities.numpy()[np.arange(graph.y.numel()), graph.y.numpy()]
    assert np.isclose(loss.item(), (copies * per_node).sum() / copies.sum())
