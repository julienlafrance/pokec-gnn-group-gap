"""Node classifiers. Each one maps ``(x, edge_index)`` to two logits per node."""

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv


class GraphSAGE(nn.Module):
    """Two mean-aggregation layers: a node sees its neighbours, and their neighbours."""

    def __init__(self, n_features: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.dropout = dropout
        self.first = SAGEConv(n_features, hidden)
        self.last = SAGEConv(hidden, 2)

    def embed(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return F.relu(self.first(x, edge_index))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        hidden = F.dropout(self.embed(x, edge_index), p=self.dropout, training=self.training)
        return self.last(hidden, edge_index)


class MLP(nn.Module):
    """``GraphSAGE`` without the graph: same width, depth and dropout, but a node only sees itself."""

    def __init__(self, n_features: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.dropout = dropout
        self.first = nn.Linear(n_features, hidden)
        self.last = nn.Linear(hidden, 2)

    def embed(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return F.relu(self.first(x))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.last(F.dropout(self.embed(x, edge_index), p=self.dropout, training=self.training))


class ReverseGradient(torch.autograd.Function):
    """Identity in the forward pass; multiplies the gradient by ``-strength`` in the backward pass."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, strength: float) -> torch.Tensor:
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.strength * gradient, None


class FairGNN(nn.Module):
    """GraphSAGE encoder trained against an adversary that tries to read the sensitive group.

    Single-optimiser variant of FairGNN (Dai & Wang, WSDM 2021): a gradient reversal layer replaces the
    alternating optimisation, and the sensitive-attribute estimator and covariance term are left out.
    With both encoder layers followed by a linear head, it is one layer deeper than ``GraphSAGE``.
    """

    def __init__(
        self, n_features: int, hidden: int, dropout: float, strength: float = 1.0, adversary_hidden: int = 64
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.strength = strength
        self.convs = nn.ModuleList([SAGEConv(n_features, hidden), SAGEConv(hidden, hidden)])
        self.classifier = nn.Linear(hidden, 2)
        self.adversary = nn.Sequential(
            nn.Linear(hidden, adversary_hidden), nn.ReLU(), nn.Linear(adversary_hidden, 2)
        )

    def embed(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = F.dropout(F.relu(conv(x, edge_index)), p=self.dropout, training=self.training)
        return x

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embed(x, edge_index))

    def forward_both(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the class logits and the adversary's logits for the sensitive group."""
        hidden = self.embed(x, edge_index)
        return self.classifier(hidden), self.adversary(ReverseGradient.apply(hidden, self.strength))
