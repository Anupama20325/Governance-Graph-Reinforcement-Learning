"""
Shared-Parameter Actor-Critic Components for Task 4 (Parameter Sharing Study).

Provides:
- SharedObservationEncoder: Single shared MLP encoder across homogeneous/heterogeneous agents
  with optional agent-ID one-hot and/or permission/governance state concatenation.
- SharedDecentralizedActor: Single shared policy network pi(a | h_i) across all agents.
Preserves CentralizedCritic identically.
"""

from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
from torch.distributions import Categorical


class SharedObservationEncoder(nn.Module):
    """
    Shared linear-LayerNorm-ReLU encoder across all agents.
    Input dimension is uniform: base_obs_dim + extra_dim (e.g. one-hot ID and/or permission).
    """
    def __init__(self, in_dim: int, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU()
        )

    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        sorted_keys = sorted(list(obs_dict.keys()))
        stacked = torch.stack([obs_dict[k] for k in sorted_keys], dim=0)
        return self.encoder(stacked)


class SharedDecentralizedActor(nn.Module):
    """
    Shared decentralized policy head across all agents.
    """
    def __init__(self, in_dim: int = 64, act_dim: int = 5, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim)
        )

    def forward(self, h_i: torch.Tensor) -> torch.Tensor:
        return self.net(h_i)

    def get_action(
        self,
        h_i: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.forward(h_i)
        dist = Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), dist.entropy()

    def evaluate_action(
        self,
        h_i: torch.Tensor,
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward(h_i)
        dist = Categorical(logits=logits)
        return dist.log_prob(action), dist.entropy()
