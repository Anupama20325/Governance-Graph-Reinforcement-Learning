"""
Actor-Critic Networks (Phase 2B).

Architecture:
1. Heterogeneous Observation Encoder: Projects role-specific observation vectors
   (e.g., 20 for adversary, 22 for good agent) into a common latent feature dimension.
2. Decentralized Actor: Evaluates agent-specific policy pi_i(a_i | h_i).
3. Centralized Critic: Evaluates global/centralized state baseline V(s) or V_i(s).
"""

from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
from torch.distributions import Categorical


class ObservationEncoder(nn.Module):
    """
    Role-specific linear projection mapping heterogeneous agent observations
    to a standardized latent feature dimension.
    """
    def __init__(self, agent_obs_dims: Dict[str, int], latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoders = nn.ModuleDict({
            aid: nn.Sequential(
                nn.Linear(dim, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.ReLU()
            )
            for aid, dim in agent_obs_dims.items()
        })

    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Encode dictionary of agent observations into a node feature matrix (N, latent_dim).
        Keys are ordered deterministically.
        """
        sorted_keys = sorted(list(obs_dict.keys()))
        encoded_list = [self.encoders[k](obs_dict[k]) for k in sorted_keys]
        # Stack into (N, latent_dim)
        return torch.stack(encoded_list, dim=0)


class DecentralizedActor(nn.Module):
    """
    Decentralized policy network for discrete action spaces.
    Input: Agent latent or fused embedding h_i.
    Output: Categorical distribution over actions.
    """
    def __init__(self, in_dim: int = 64, act_dim: int = 5, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim)
        )

    def forward(self, h_i: torch.Tensor) -> torch.Tensor:
        """Compute action logits."""
        return self.net(h_i)

    def get_action(
        self,
        h_i: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from categorical distribution.

        Returns:
            action: Selected action integer
            log_prob: Log probability of the action
            entropy: Shannon policy entropy H(pi)
        """
        logits = self.forward(h_i)
        dist = Categorical(logits=logits)
        if deterministic:
            action = torch.argmax(logits, dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy

    def evaluate_action(
        self,
        h_i: torch.Tensor,
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log probability and entropy for given actions.
        """
        logits = self.forward(h_i)
        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return log_prob, entropy


class CentralizedCritic(nn.Module):
    """
    Centralized baseline value network.
    Evaluates global multi-agent state or concatenated embeddings of all agents.
    Outputs baseline value for each agent or global team value.
    """
    def __init__(self, total_in_dim: int, num_agents: int = 5, hidden_dim: int = 128):
        super().__init__()
        self.num_agents = num_agents
        self.net = nn.Sequential(
            nn.Linear(total_in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_agents)
        )

    def forward(self, centralized_rep: torch.Tensor) -> torch.Tensor:
        """
        Args:
            centralized_rep: Flattened state or concatenated embeddings of shape (total_in_dim,)
                             or batch of shape (Batch, total_in_dim).
        Returns:
            values: Baseline values of shape (num_agents,) or (Batch, num_agents).
        """
        return self.net(centralized_rep)

