"""Load a Pokec subset, turn it into the graph an experiment asks for, and split its labelled nodes."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.model_selection import train_test_split

from pokec_fairness.config import Experiment

NODE_ID = "user_id"


@dataclass(frozen=True)
class DatasetSpec:
    """Files of a subset and what they must contain."""

    nodes_file: str
    edges_file: str
    nodes_sha256: str
    edges_sha256: str
    n_nodes: int
    n_edges: int


# File names are those of the FairGNN repository: `region_job` is Pokec-z, `region_job_2` is Pokec-n.
DATASETS = {
    "pokec-z": DatasetSpec(
        nodes_file="region_job.csv",
        edges_file="region_job_relationship.txt",
        nodes_sha256="62f299e688cc07c29fa36f0d4c0f1c15137bd0fdced5931eec15e724e4bda3cd",
        edges_sha256="a34945943c13a8790439c2230bfb00e6573bb82fe781ccc30a295276b825acf8",
        n_nodes=67_796,
        n_edges=882_765,
    ),
    "pokec-n": DatasetSpec(
        nodes_file="region_job_2.csv",
        edges_file="region_job_2_relationship.txt",
        nodes_sha256="2b236a694fe861c826333d5174d8bf779c787072c73c40c185990d93c8ae9a3c",
        edges_sha256="bab0f431bae94a91a142b03e7f49f53acf981db403d6d38f788cabe51ab17546",
        n_nodes=66_569,
        n_edges=729_129,
    ),
}


@dataclass(frozen=True)
class Graph:
    """Node features, directed edges, binary label, binary sensitive group and mask of usable nodes."""

    x: torch.Tensor
    edge_index: torch.Tensor
    y: torch.Tensor
    sensitive: torch.Tensor
    valid: torch.Tensor
    feature_names: tuple[str, ...]

    def to(self, device: torch.device) -> "Graph":
        moved = {
            name: getattr(self, name).to(device) for name in ("x", "edge_index", "y", "sensitive", "valid")
        }
        return replace(self, **moved)


@dataclass(frozen=True)
class Split:
    """Sorted node indices. Only valid nodes appear."""

    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor


def read_tables(spec: DatasetSpec, directory: Path) -> tuple[pl.DataFrame, torch.Tensor]:
    """Return the node table (missing values as 0) and the edge index in row numbers of that table."""
    nodes = pl.read_csv(directory / spec.nodes_file).fill_null(0)
    row_of = nodes.select(NODE_ID).with_row_index("row").with_columns(pl.col("row").cast(pl.Int64))
    edges = pl.read_csv(
        directory / spec.edges_file, separator="\t", has_header=False, new_columns=["source", "target"]
    )
    for end in ("source", "target"):
        renamed = row_of.rename({NODE_ID: end, "row": f"{end}_row"})
        edges = edges.join(renamed, on=end, how="inner", maintain_order="left")
    if (nodes.height, edges.height) != (spec.n_nodes, spec.n_edges):
        raise ValueError(
            f"{spec.nodes_file}: expected {spec.n_nodes} nodes and {spec.n_edges} edges, "
            f"got {nodes.height} and {edges.height}"
        )
    edge_index = np.stack([edges["source_row"].to_numpy(), edges["target_row"].to_numpy()])
    return nodes, torch.from_numpy(edge_index)


def build_graph(nodes: pl.DataFrame, edge_index: torch.Tensor, experiment: Experiment) -> Graph:
    """Apply an experiment to the node table: label, group, usable nodes and standardised features."""
    dropped = {NODE_ID, experiment.target, *experiment.drop_features}
    unknown = (dropped | {experiment.sensitive.column}) - set(nodes.columns)
    if unknown:
        raise ValueError(f"columns not in the data: {sorted(unknown)}")
    feature_names = tuple(name for name in nodes.columns if name not in dropped)

    x = torch.from_numpy(nodes.select(feature_names).cast(pl.Float32).to_numpy().astype(np.float32))
    x = (x - x.mean(dim=0)) / x.std(dim=0).clamp(min=1e-8)

    valid = _valid_nodes(nodes, experiment)
    expected = experiment.valid.expected_count
    if expected is not None and int(valid.sum()) != expected:
        raise ValueError(f"expected {expected} valid nodes, got {int(valid.sum())}")

    return Graph(
        x=x,
        edge_index=edge_index,
        y=torch.from_numpy((nodes[experiment.target].to_numpy() > 0).astype(np.int64)),
        sensitive=torch.from_numpy(
            (nodes[experiment.sensitive.column].to_numpy() >= experiment.sensitive.min_value).astype(np.int64)
        ),
        valid=torch.from_numpy(valid),
        feature_names=feature_names,
    )


def _valid_nodes(nodes: pl.DataFrame, experiment: Experiment) -> np.ndarray:
    valid = np.ones(nodes.height, dtype=bool)
    if experiment.valid.exactly_one_of:
        answers = nodes.select(experiment.valid.exactly_one_of).to_numpy() > 0
        valid &= answers.sum(axis=1) == 1
    for column in experiment.valid.positive:
        valid &= nodes[column].to_numpy() > 0
    return valid


def split_nodes(graph: Graph, seed: int) -> Split:
    """60/20/20 split of the valid nodes, stratified on label x sensitive group."""
    nodes = graph.valid.cpu().numpy().nonzero()[0]
    cells = (graph.y * 10 + graph.sensitive).cpu().numpy()
    # The sizes are written as in the original experiment: 1 - 0.6 is not 0.4 in floating point.
    train, rest = train_test_split(nodes, test_size=1 - 0.6, stratify=cells[nodes], random_state=seed)
    test_share = (1 - 0.6 - 0.2) / (0.2 + (1 - 0.6 - 0.2))
    val, test = train_test_split(rest, test_size=test_share, stratify=cells[rest], random_state=seed)
    device = graph.y.device
    return Split(*(torch.from_numpy(np.sort(part)).to(device) for part in (train, val, test)))


def keep_valid_nodes(graph: Graph) -> Graph:
    """Subgraph of the valid nodes. Features keep the scale computed on the whole graph."""
    new_row = graph.valid.cumsum(dim=0) - 1
    inside = graph.valid[graph.edge_index].all(dim=0)
    return Graph(
        x=graph.x[graph.valid],
        edge_index=new_row[graph.edge_index[:, inside]],
        y=graph.y[graph.valid],
        sensitive=graph.sensitive[graph.valid],
        valid=graph.valid[graph.valid],
        feature_names=graph.feature_names,
    )


def load_graph(experiment: Experiment, data_root: Path) -> Graph:
    nodes, edge_index = read_tables(DATASETS[experiment.dataset], data_root / experiment.dataset)
    graph = build_graph(nodes, edge_index, experiment)
    return keep_valid_nodes(graph) if experiment.valid_nodes_only else graph
