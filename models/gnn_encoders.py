"""
Graph Neural Network Encoders (Phase 2B).

Implements:
1. InteractionGNN: Encodes spatial/relational interaction topology (hL_i).
2. GovernanceGNN: Encodes reputation/trust governance topology (hG_i).
Supports dynamic agent observation dimensionality (heterogeneous projection).
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GCNConv
    HAS_PYG = True
except ImportError:
    HAS_PYG = False


class PurePyTorchGCNConv(nn.Module):
    """
    Native PyTorch GCN implementation for environments without torch_geometric.
    Computes: Z = D^{-1/2} A D^{-1/2} X W
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        device = x.device

        # Construct dense adjacency matrix
        adj = torch.zeros((num_nodes, num_nodes), device=device)
        weights = edge_weight if edge_weight is not None else torch.ones(edge_index.size(1), device=device)
        adj[edge_index[0], edge_index[1]] = weights

        # Symmetrically normalized adjacency: D^{-1/2} A D^{-1/2}
        deg = torch.sum(adj, dim=1)
        deg_inv_sqrt = torch.pow(deg.clamp(min=1e-8), -0.5)
        d_mat = torch.diag(deg_inv_sqrt)
        norm_adj = d_mat @ adj @ d_mat

        # Message passing and linear transformation
        h = norm_adj @ x
        out = self.linear(h) + self.bias
        return out


def make_gcn_layer(in_dim: int, out_dim: int) -> nn.Module:
    """Factory creating GCN layer (PyG GCNConv or native fallback)."""
    if HAS_PYG:
        return GCNConv(in_dim, out_dim)
    return PurePyTorchGCNConv(in_dim, out_dim)


class InteractionGNN(nn.Module):
    """
    Interaction Graph Encoder.
    Processes agent observation states along the dynamic spatial interaction graph.
    Output: interaction embedding hL_i
    """
    def __init__(self, in_features: int, hidden_dim: int = 64, out_dim: int = 64):
        super().__init__()
        self.gcn1 = make_gcn_layer(in_features, hidden_dim)
        self.gcn2 = make_gcn_layer(hidden_dim, out_dim)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Node feature matrix of shape (N, in_features)
            edge_index: Interaction graph edges (2, E)
            edge_weight: Edge weights (E,)
        Returns:
            hL: Interaction embedding tensor of shape (N, out_dim)
        """
        h = self.gcn1(x, edge_index, edge_weight)
        h = F.relu(h)
        h = self.gcn2(h, edge_index, edge_weight)
        h = self.layer_norm(h)
        return h


class GovernanceGNN(nn.Module):
    """
    Governance Graph Encoder.
    Processes agent observation states along the reputation/trust graph.
    Output: governance embedding hG_i
    """
    def __init__(self, in_features: int, hidden_dim: int = 64, out_dim: int = 64):
        super().__init__()
        self.gcn1 = make_gcn_layer(in_features, hidden_dim)
        self.gcn2 = make_gcn_layer(hidden_dim, out_dim)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: Node feature matrix of shape (N, in_features)
            edge_index: Governance graph edges (2, E)
            edge_weight: Reputation edge weights (E,)
        Returns:
            hG: Governance embedding tensor of shape (N, out_dim)
        """
        h = self.gcn1(x, edge_index, edge_weight)
        h = F.relu(h)
        h = self.gcn2(h, edge_index, edge_weight)
        h = self.layer_norm(h)
        return h


class DirectedGraphConv(nn.Module):
    """
    Directed graph convolution layer with row-stochastic incoming-degree normalization.

    Edge convention:
        Edge (src, dst) = (j, i) means node i (destination) receives a message from node j (source).
        Adjacency orientation: A[i, j] = w_{j->i} >= 0.
        Incoming weighted degree: d_in[i] = sum_j A[i, j].
        Self-loops (i, i) with weight 1.0 are added automatically if absent.
        Normalized matrix: A_tilde[i, j] = A[i, j] / max(d_in[i], eps).
        Output: h_out = A_tilde @ (X W) + b.

    PurePyTorchGCNConv is preserved unchanged for Option B checkpoint compatibility.
    """

    def __init__(self, in_channels: int, out_channels: int, eps: float = 1e-8):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.eps = float(eps)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        device = x.device
        dtype = x.dtype

        adj = torch.zeros((num_nodes, num_nodes), device=device, dtype=dtype)
        if edge_index is not None and edge_index.numel() > 0:
            src = edge_index[0].long()
            dst = edge_index[1].long()
            weights = (
                edge_weight.to(device=device, dtype=dtype)
                if edge_weight is not None
                else torch.ones(src.size(0), device=device, dtype=dtype)
            )
            # A[dst, src] = w_{src -> dst}
            adj[dst, src] = weights

        # Ensure self-loop (i, i) = 1.0 if absent
        diag_idx = torch.arange(num_nodes, device=device)
        missing_self = adj[diag_idx, diag_idx] == 0
        adj[diag_idx[missing_self], diag_idx[missing_self]] = 1.0

        # Row-stochastic incoming-degree normalization: A_tilde = D_in^{-1} A
        deg_in = adj.sum(dim=1, keepdim=True).clamp(min=self.eps)
        norm_adj = adj / deg_in

        # Transform features and aggregate incoming messages
        msg = self.linear(x)
        out = norm_adj @ msg + self.bias
        return out


class DirectedGovernanceGNN(nn.Module):
    """
    Two-layer directed governance graph encoder using DirectedGraphConv.
    Preserves oversight directionality j -> i (destination i receives from source j).
    """

    def __init__(self, in_features: int, hidden_dim: int = 64, out_dim: int = 64):
        super().__init__()
        self.conv1 = DirectedGraphConv(in_features, hidden_dim)
        self.conv2 = DirectedGraphConv(hidden_dim, out_dim)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        h = self.conv1(x, edge_index, edge_weight)
        h = F.relu(h)
        h = self.conv2(h, edge_index, edge_weight)
        h = self.layer_norm(h)
        return h

