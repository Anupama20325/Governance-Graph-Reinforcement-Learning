"""
Graph Fusion Module (Phase 2B).

Implements the manuscript's exact graph fusion equation:
    hF_i = sigma(WF [hL_i || hG_i] + bF)

Concatenates the local interaction embedding hL_i and the governance
reputation embedding hG_i, projecting through a learnable weight matrix WF
with non-linear activation sigma and gradient propagation to both branches.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphFusion(nn.Module):
    """
    Concatenation-projection graph fusion layer.
    """
    def __init__(self, interaction_dim: int = 64, governance_dim: int = 64, out_dim: int = 64):
        super().__init__()
        in_dim = interaction_dim + governance_dim
        self.wf = nn.Linear(in_dim, out_dim)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(self, h_l: torch.Tensor, h_g: torch.Tensor) -> torch.Tensor:
        """
        Compute fused representation hF_i = sigma(WF [hL_i || hG_i] + bF).

        Args:
            h_l: Interaction embeddings of shape (N, interaction_dim) or (Batch, N, interaction_dim)
            h_g: Governance embeddings of shape (N, governance_dim) or (Batch, N, governance_dim)

        Returns:
            h_f: Fused representations of shape (N, out_dim) or (Batch, N, out_dim)
        """
        # Concatenate along feature dimension
        concat = torch.cat([h_l, h_g], dim=-1)
        # Linear projection + bias
        projected = self.wf(concat)
        # Non-linear activation sigma (ReLU) with layer normalization
        h_f = F.relu(projected)
        h_f = self.layer_norm(h_f)
        return h_f


class ResidualGovernanceFusion(nn.Module):
    """
    Residual graph fusion with an explicit unsmoothed ego-governance skip connection:
        z_i = LayerNorm(ReLU(W_F [hL_i || hG_i || phi_i^ego] + b_F))

    GraphFusion is preserved unchanged for Option B checkpoint compatibility.
    """

    def __init__(
        self,
        interaction_dim: int = 64,
        governance_dim: int = 64,
        ego_gov_dim: int = 4,
        out_dim: int = 64
    ):
        super().__init__()
        self.use_ego_skip = ego_gov_dim > 0
        self.ego_gov_dim = int(ego_gov_dim)
        in_dim = interaction_dim + governance_dim + self.ego_gov_dim
        self.wf = nn.Linear(in_dim, out_dim)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        h_l: torch.Tensor,
        h_g: torch.Tensor,
        phi_ego: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.use_ego_skip:
            if phi_ego is None:
                raise ValueError("phi_ego must be provided when ResidualGovernanceFusion has ego_gov_dim > 0.")
            concat = torch.cat([h_l, h_g, phi_ego], dim=-1)
        else:
            concat = torch.cat([h_l, h_g], dim=-1)
        projected = self.wf(concat)
        z = F.relu(projected)
        z = self.layer_norm(z)
        return z

