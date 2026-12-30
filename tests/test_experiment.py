"""Training and scoring, end to end, on the synthetic graph."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from pokec_fairness import experiment as runner
from pokec_fairness.config import SensitiveAttribute, Training, ValidNodes, load_experiment
from pokec_fairness.data import build_graph, read_tables, split_nodes
from pokec_fairness.models import MLP, FairGNN, GraphSAGE, ReverseGradient
from pokec_fairness.training import fit

CONFIGS = sorted((Path(__file__).parent.parent / "configs").glob("*.yaml"))


@pytest.mark.parametrize("method", runner.METHODS)
def test_every_method_trains_and_is_reproducible(graph, experiment, method):
    first = runner.run_case(graph, experiment, method, hidden=8, seed=0)
    again = runner.run_case(graph, experiment, method, hidden=8, seed=0)
    assert first["last_loss"] < first["first_loss"]
    assert first["excess_gap"] == pytest.approx(first["predicted_gap"] - first["true_gap"])
    for row in (first, again):
        row.pop("seconds")
    assert first == pytest.approx(again, nan_ok=True)


def test_graphsage_learns_the_informative_feature(graph, experiment):
    # Always predicting the same class gives a macro-F1 below 0.5.
    assert runner.run_case(graph, experiment, "graphsage", hidden=8, seed=0)["f1"] > 0.6


def test_another_question_needs_no_code(dataset, experiment):
    """Swap the label and the group: gender gap in primary education, on every node."""
    other = replace(
        experiment,
        target="primary",
        sensitive=SensitiveAttribute(name="gender", column="gender", min_value=1),
        valid=ValidNodes(),
        drop_features=("school", "gender"),
    )
    graph = build_graph(*read_tables(*dataset), other)
    assert graph.feature_names == ("AGE", "hint", "noise")
    row = runner.run_case(graph, other, "graphsage", hidden=8, seed=0)
    assert -100 <= row["true_gap"] <= 100


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.stem)
def test_published_configs_are_valid(path):
    experiment = load_experiment(path)
    assert set(experiment.methods) <= set(runner.METHODS)
    # The label and the raw sensitive column must never be features.
    assert experiment.sensitive.column in experiment.drop_features
    assert set(experiment.valid.exactly_one_of) <= {experiment.target, *experiment.drop_features}


def test_unknown_config_key_is_refused(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(CONFIGS[0].read_text() + "\nlerning_rate: 1\n")
    with pytest.raises(TypeError, match="lerning_rate"):
        load_experiment(path)


def test_only_the_mlp_ignores_the_edges(graph, experiment):
    split = split_nodes(graph, 0)
    without_edges = replace(graph, edge_index=graph.edge_index[:, :0])

    def losses(method, graph):
        runner.set_seed(0)
        return runner.METHODS[method](graph, split, experiment, hidden=8, seed=0).log.losses

    assert losses("mlp", graph) == losses("mlp", without_edges)
    assert losses("graphsage", graph) != losses("graphsage", without_edges)


def test_graphsage_without_edges_is_the_mlp(graph):
    """The extra weights of GraphSAGE only read the neighbours: the control removes nothing else."""
    graphsage, mlp = GraphSAGE(2, 8, dropout=0.0), MLP(2, 8, dropout=0.0)
    with torch.no_grad():
        for source, copy in ((graphsage.first, mlp.first), (graphsage.last, mlp.last)):
            copy.weight.copy_(source.lin_r.weight)
            copy.bias.copy_(source.lin_l.bias)
    no_edges = graph.edge_index[:, :0]
    assert torch.allclose(graphsage(graph.x, no_edges), mlp(graph.x, no_edges), atol=1e-6)
    assert not torch.allclose(graphsage(graph.x, graph.edge_index), mlp(graph.x, no_edges), atol=1e-2)


def test_gradient_reversal():
    x = torch.ones(3, requires_grad=True)
    y = ReverseGradient.apply(x, 2.0)
    assert torch.equal(y, x)
    y.sum().backward()
    assert x.grad.tolist() == [-2.0, -2.0, -2.0]


def test_adversary_gradient_reaches_the_encoder_reversed(graph):
    def encoder_gradient(strength):
        torch.manual_seed(0)
        model = FairGNN(graph.x.shape[1], 8, dropout=0.0, strength=strength)
        _, groups = model.forward_both(graph.x, graph.edge_index)
        nn.functional.cross_entropy(groups, graph.sensitive).backward()
        return model.convs[0].lin_l.weight.grad

    assert torch.allclose(encoder_gradient(1.0), -encoder_gradient(-1.0))
    assert encoder_gradient(0.0).abs().max() == 0


def test_early_stopping_restores_the_best_weights(graph):
    """A model that gets worse at every step must come back to its first epoch."""

    class Constant(nn.Module):
        def __init__(self):
            super().__init__()
            self.logit = nn.Parameter(torch.tensor(0.015))

        def forward(self, x, edge_index):
            # Correct while the logit is positive, wrong afterwards.
            sign = (2 * graph.y - 1).float()
            return torch.stack([-sign * self.logit, sign * self.logit], dim=1)

    model = Constant()
    training = Training(learning_rate=0.01, weight_decay=0.0, max_epochs=50, patience=5)
    log = fit(model, graph, split_nodes(graph, 0).val, lambda m: m.logit * 1.0, training)
    assert log.val_f1[0] == 1.0 and log.val_f1[-1] == 0.0
    assert (log.best_epoch, log.epochs) == (1, 6)
    assert model.logit.item() == pytest.approx(0.005, abs=1e-4)
