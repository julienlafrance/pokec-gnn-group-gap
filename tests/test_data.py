"""Loading, filtering and splitting."""

from dataclasses import replace

import polars as pl
import pytest
import torch

from pokec_fairness.config import ValidNodes
from pokec_fairness.data import DATASETS, Graph, build_graph, keep_valid_nodes, read_tables, split_nodes
from pokec_fairness.download import download


def test_subsets_are_named_as_in_the_fairgnn_repository():
    assert DATASETS["pokec-z"].nodes_file == "region_job.csv"
    assert DATASETS["pokec-n"].nodes_file == "region_job_2.csv"


def test_edges_connect_the_rows_of_the_users_they_name(dataset):
    spec, directory = dataset
    nodes, edge_index = read_tables(spec, directory)
    first = (directory / "edges.txt").read_text().splitlines()[0].split("\t")
    users = nodes["user_id"].to_list()
    assert [users[row] for row in edge_index[:, 0].tolist()] == [int(user) for user in first]


@pytest.mark.parametrize("field", ["n_nodes", "n_edges"])
def test_wrong_size_is_refused(dataset, field):
    spec, directory = dataset
    with pytest.raises(ValueError, match="expected"):
        read_tables(replace(spec, **{field: 1}), directory)


def test_features_exclude_the_target_and_the_dropped_columns(graph):
    assert graph.feature_names == ("hint", "noise")
    assert torch.allclose(graph.x.mean(dim=0), torch.zeros(2), atol=1e-5)
    assert torch.allclose(graph.x.std(dim=0), torch.ones(2), atol=1e-5)


def test_valid_nodes_declared_one_answer_and_have_a_known_age(experiment):
    nodes = pl.DataFrame(
        {
            "user_id": [1, 2, 3, 4, 5],
            "AGE": [20, 30, 40, 0, 25],
            "gender": [0, 1, 0, 1, 0],
            "school": [1, 0, 1, 1, 0],
            "primary": [0, 1, 1, 0, 0],
            "hint": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )
    graph = build_graph(nodes, torch.empty(2, 0, dtype=torch.long), experiment)
    # User 3 gave two answers, user 4 has no known age, user 5 gave no answer.
    assert graph.valid.tolist() == [True, True, False, False, False]
    assert graph.sensitive.tolist() == [0, 1, 1, 0, 1]
    assert graph.y.tolist() == [1, 0, 1, 1, 0]


def test_unexpected_number_of_valid_nodes_is_refused(dataset, experiment):
    tables = read_tables(*dataset)
    with pytest.raises(ValueError, match="valid nodes"):
        build_graph(*tables, replace(experiment, valid=ValidNodes(expected_count=1)))


def test_unknown_column_is_refused(dataset, experiment):
    with pytest.raises(ValueError, match="no_such_column"):
        build_graph(*read_tables(*dataset), replace(experiment, drop_features=("no_such_column",)))


def test_subgraph_renumbers_the_edges_between_valid_nodes():
    graph = Graph(
        x=torch.tensor([[0.0], [1.0], [2.0], [3.0]]),
        edge_index=torch.tensor([[0, 0, 2, 3], [1, 2, 3, 0]]),
        y=torch.tensor([0, 1, 0, 1]),
        sensitive=torch.tensor([1, 0, 1, 0]),
        valid=torch.tensor([True, False, True, True]),
        feature_names=("position",),
    )
    small = keep_valid_nodes(graph)
    # Node 1 goes, nodes 2 and 3 become 1 and 2, and the edge 0 -> 1 disappears.
    assert small.x.flatten().tolist() == [0.0, 2.0, 3.0]
    assert small.edge_index.tolist() == [[0, 1, 2], [1, 2, 0]]
    assert (small.y.tolist(), small.sensitive.tolist()) == ([0, 0, 1], [1, 1, 0])


def test_split_is_disjoint_stratified_and_drawn_from_valid_nodes(graph):
    split = split_nodes(graph, seed=0)
    parts = [set(part.tolist()) for part in (split.train, split.val, split.test)]
    assert set.union(*parts) == set(graph.valid.nonzero().flatten().tolist())
    assert sum(len(part) for part in parts) == int(graph.valid.sum())

    def rate(nodes):
        return float(((graph.y == 1) & (graph.sensitive == 1))[nodes].float().mean())

    assert rate(split.train) == pytest.approx(rate(split.test), abs=0.01)
    assert not torch.equal(split.test, split_nodes(graph, seed=1).test)


def test_download_checks_the_files(dataset, tmp_path):
    spec, directory = dataset
    download(spec, tmp_path, base_url=directory.as_uri())
    assert (tmp_path / "nodes.csv").read_bytes() == (directory / "nodes.csv").read_bytes()

    (tmp_path / "nodes.csv").unlink()
    with pytest.raises(ValueError, match="SHA-256"):
        download(replace(spec, nodes_sha256="0" * 64), tmp_path, base_url=directory.as_uri())
    assert not (tmp_path / "nodes.csv").exists()
