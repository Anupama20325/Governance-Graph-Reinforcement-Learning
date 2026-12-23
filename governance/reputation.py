"""
Individual Reputation Management and Governance Graph Construction (Phase 2B).

Key Principles:
1. Individual Attribution: Penalties apply strictly to violating agents; compliant
   agents are not subjected to collective punishment.
2. String Identifiers: Direct alignment with PettingZoo agent names ('agent_0', etc.).
3. Governance Graph: Constructs symmetric edge weights W_ij = R_i * R_j.
"""

from typing import Dict, List, Any, Optional, Tuple, Union
import numpy as np
import torch


class ReputationLedger:
    """
    Maintains individual agent reputation states and builds governance graph structures.
    """

    def __init__(
        self,
        agents: Union[int, List[str]],
        initial_reputation: float = 1.0,
        penalty: float = 0.10,
        reward_bonus: float = 0.02,
        min_reputation: float = 0.0,
        max_reputation: float = 2.0,
        decay: float = 0.995
    ):
        """
        Args:
            agents: Number of agents (int) or list of agent name strings.
            initial_reputation: Starting score for each agent (default 1.0).
            penalty: Reputation deduction for an attributed violation.
            reward_bonus: Reputation increment for compliant behaviour.
            min_reputation: Minimum allowable reputation.
            max_reputation: Maximum allowable reputation.
            decay: Per-step passive decay toward baseline 1.0.
        """
        if isinstance(agents, int):
            self.agent_ids = [f"agent_{i}" for i in range(agents)]
        else:
            self.agent_ids = [str(a) for a in agents]

        self.num_agents = len(self.agent_ids)
        self.initial_reputation = float(initial_reputation)
        self.penalty = float(penalty)
        self.reward_bonus = float(reward_bonus)
        self.min_reputation = float(min_reputation)
        self.max_reputation = float(max_reputation)
        self.decay = float(decay)

        # Mapping between agent string ID and matrix index
        self.id_to_idx = {aid: idx for idx, aid in enumerate(self.agent_ids)}
        self.idx_to_id = {idx: aid for idx, aid in enumerate(self.agent_ids)}

        # Active reputation registry
        self.reputations: Dict[str, float] = {
            aid: self.initial_reputation for aid in self.agent_ids
        }
        self.history: List[Dict[str, float]] = []

    def update_reputation(
        self,
        agent_violations: Dict[str, int],
        is_applicable: bool = True
    ) -> Dict[str, float]:
        """
        Update individual agent reputations based on attributed violations.

        Args:
            agent_violations: Dict mapping agent_id -> binary violation indicator (1=violation, 0=compliant).
            is_applicable: If False, step is non-applicable and reputations are unchanged.

        Returns:
            Updated reputations dict.
        """
        if not is_applicable:
            return self.reputations.copy()

        for aid in self.agent_ids:
            current_rep = self.reputations.get(aid, self.initial_reputation)
            # Gentle passive drift toward baseline
            drifted = self.decay * current_rep + (1.0 - self.decay) * self.initial_reputation

            viol = agent_violations.get(aid, 0)
            if viol > 0:
                # Individual penalty for violating agent
                new_rep = max(self.min_reputation, drifted - self.penalty)
            else:
                # Reward for compliant agent
                new_rep = min(self.max_reputation, drifted + self.reward_bonus)

            self.reputations[aid] = float(new_rep)

        self.history.append(self.reputations.copy())
        return self.reputations.copy()

    def build_governance_graph(
        self,
        device: Optional[torch.device] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Construct governance graph edge index and normalized edge weights.

        Edge weight between agent i and agent j is defined as:
            W_ij = (R_i * R_j) / (max_reputation^2)

        Returns:
            edge_index: LongTensor of shape (2, num_edges)
            edge_weight: FloatTensor of shape (num_edges,)
        """
        num_nodes = self.num_agents
        src_nodes = []
        dst_nodes = []
        weights = []

        norm_factor = max(self.max_reputation ** 2, 1e-6)

        for i in range(num_nodes):
            aid_i = self.idx_to_id[i]
            rep_i = self.reputations.get(aid_i, self.initial_reputation)
            for j in range(num_nodes):
                aid_j = self.idx_to_id[j]
                rep_j = self.reputations.get(aid_j, self.initial_reputation)

                src_nodes.append(i)
                dst_nodes.append(j)
                # Symmetrical interaction weight based on mutual trustworthiness
                w = (rep_i * rep_j) / norm_factor
                weights.append(w)

        edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
        edge_weight = torch.tensor(weights, dtype=torch.float32)

        if device is not None:
            edge_index = edge_index.to(device)
            edge_weight = edge_weight.to(device)

        return edge_index, edge_weight

    def get_reputation_vector(
        self,
        device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Return vector of current agent reputations ordered by index."""
        reps = [self.reputations[self.idx_to_id[i]] for i in range(self.num_agents)]
        t = torch.tensor(reps, dtype=torch.float32)
        if device is not None:
            t = t.to(device)
        return t

    def reset(self) -> None:
        """Reset reputations to initial default."""
        self.reputations = {aid: self.initial_reputation for aid in self.agent_ids}
        self.history.clear()

