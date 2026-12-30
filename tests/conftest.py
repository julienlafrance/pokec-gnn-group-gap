"""A small synthetic dataset with the shape of Pokec: a node table, an edge file and coded answers."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from pokec_fairness.config import Experiment, SensitiveAttribute, Training, ValidNodes
from pokec_fairness.data import DatasetSpec, build_graph, read_tables
from pokec_fairness.download import sha256

N_NODES, N_EDGES = 600, 3_000

torch.set_num_threads(1)  # faster than several threads on a graph this small


@pytest.fixture(scope="session")
def dataset(tmp_path_factory) -> tuple[DatasetSpec, Path]:
    """Label rates differ between ages, edges mostly stay inside an age group, one feature is informative."""
    rng = np.random.default_rng(0)
    directory = tmp_path_factory.mktemp("synthetic")
    age = np.where(rng.random(N_NODES) < 0.3, rng.integers(25, 60, N_NODES), rng.integers(14, 25, N_NODES))
    age[rng.random(N_NODES) < 0.1] = 0
    finished = rng.random(N_NODES) < np.where(age >= 25, 0.75, 0.35)
    other = ~finished & (rng.random(N_NODES) < 0.9)
    user = 1000 + rng.permutation(N_NODES)
    pl.DataFrame(
        {
            "user_id": user,
            "AGE": [None if value == 0 else int(value) for value in age],
            "gender": rng.integers(0, 2, N_NODES),
            "school": finished.astype(int),
            "primary": other.astype(int),
            "hint": finished + rng.normal(0, 1.0, N_NODES),
            "noise": rng.normal(0, 1.0, N_NODES),
        }
    ).write_csv(directory / "nodes.csv")

    source = rng.integers(0, N_NODES, 20 * N_EDGES)
    target = rng.integers(0, N_NODES, 20 * N_EDGES)
    same = (age[source] >= 25) == (age[target] >= 25)
    kept = np.flatnonzero(same | (rng.random(source.size) < 0.2))[:N_EDGES]
    pl.DataFrame({"source": user[source[kept]], "target": user[target[kept]]}).write_csv(
        directory / "edges.txt", separator="\t", include_header=False
    )
    spec = DatasetSpec(
        nodes_file="nodes.csv",
        edges_file="edges.txt",
        nodes_sha256=sha256(directory / "nodes.csv"),
        edges_sha256=sha256(directory / "edges.txt"),
        n_nodes=N_NODES,
        n_edges=N_EDGES,
    )
    return spec, directory


@pytest.fixture
def experiment() -> Experiment:
    return Experiment(
        name="synthetic",
        dataset="synthetic",
        target="school",
        sensitive=SensitiveAttribute(name="age_25_or_over", column="AGE", min_value=25),
        valid=ValidNodes(exactly_one_of=("school", "primary"), positive=("AGE",)),
        drop_features=("primary", "AGE", "gender"),
        seeds=(0, 1),
        hidden_dims=(8,),
        methods=("graphsage",),
        training=Training(max_epochs=30, patience=10),
    )


@pytest.fixture
def graph(dataset, experiment):
    spec, directory = dataset
    nodes, edge_index = read_tables(spec, directory)
    return build_graph(nodes, edge_index, experiment)
