"""Probes on trained models."""

import torch

from pokec_fairness import probes


def test_only_the_feature_a_model_reads_is_important(graph, experiment, monkeypatch):
    def reads_the_first_feature(x, edge_index):
        return torch.stack([-x[:, 0], x[:, 0]], dim=1)

    monkeypatch.setattr(probes, "train_model", lambda *arguments: reads_the_first_feature)
    hint, noise = probes.permutation_importance(graph, experiment, hidden=8, seed=0)
    assert (hint["feature"], noise["feature"]) == ("hint", "noise")
    assert hint["f1_drop"] > 0.1
    assert noise["f1_drop"] == noise["excess_gap_change"] == 0


def test_shuffling_leaves_the_graph_untouched(graph, experiment):
    before = graph.x.clone()
    probes.permutation_importance(graph, experiment, hidden=8, seed=0)
    assert torch.equal(graph.x, before)


def test_remove_edges_keeps_the_requested_share_of_the_original_edges():
    edges = torch.arange(20).reshape(2, 10)
    kept = probes.remove_edges(edges, rate=0.3, seed=0)
    assert kept.shape == (2, 7)
    assert torch.equal(kept[1] - kept[0], torch.full((7,), 10))
    assert probes.remove_edges(edges, rate=1.0, seed=0).shape == (2, 0)


def test_every_perturbation_is_reported_for_both_models(graph, experiment):
    rows = probes.perturbations(graph, experiment, hidden=8, seed=0)
    levels = 1 + len(probes.NOISE_LEVELS) + len(probes.EDGE_DROP_RATES)
    assert [row["method"] for row in rows] == ["graphsage"] * levels + ["reweighting"] * levels
    summary = probes.summarise_perturbations(rows + rows)
    assert len(summary) == len(rows)
    assert all(line["excess_gap_std"] == 0 for line in summary)
