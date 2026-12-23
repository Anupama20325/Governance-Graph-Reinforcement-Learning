"""
Governance Graph Construction Module.

Constructs explicit governance relationship topology (G_gov = (V, E_gov, W_gov)):
1. Nodes represent agents.
2. Node features: [reputation, permission_code, violation_count, warning_count].
3. Edge weights represent structured governance authority:
   - Mutual Trust: T_ij = (R_i * R_j) / R_max^2
   - Shared Permission: P_ij = 1.0 - |p_i - p_j| / 2.0
   - Oversight / Accountability: O_ij (directed authority / compliance accountability)
   - Composite Weight: W_ij = alpha_T * T_ij + alpha_P * P_ij + alpha_O * O_ij
4. Completely decoupled from physical Euclidean proximity.
"""

from typing import Dict, List, Tuple, Optional, Any, Union
import numpy as np
import torch
from governance.governance_manager import GovernanceManager, PermissionLevel


def build_governance_graph(
    governance_manager: GovernanceManager,
    theta_edge: float = 0.20,
    alpha_trust: float = 0.40,
    alpha_perm: float = 0.30,
    alpha_oversight: float = 0.30,
    device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Construct the governance graph from the current GovernanceManager state.

    Args:
        governance_manager: Active GovernanceManager instance.
        theta_edge: Minimum weight threshold to instantiate an edge (default 0.20).
        alpha_trust: Weight for mutual trust component (default 0.40).
        alpha_perm: Weight for shared permission alignment (default 0.30).
        alpha_oversight: Weight for oversight authority (default 0.30).
        device: PyTorch device.

    Returns:
        node_features: FloatTensor of shape (N, 4)
        edge_index: LongTensor of shape (2, E)
        edge_weight: FloatTensor of shape (E,)
    """
    num_agents = governance_manager.num_agents
    agent_ids = governance_manager.agent_ids
    r_max = governance_manager.max_reputation

    # 1. Node features: [R, Perm, Viols, Warnings]
    node_features = governance_manager.get_governance_node_features(device=device)

    # 2. Edge construction
    src_list = []
    dst_list = []
    weight_list = []

    for i in range(num_agents):
        aid_i = agent_ids[i]
        prof_i = governance_manager.profiles[aid_i]
        r_i = prof_i.reputation
        p_i = int(prof_i.permission)

        for j in range(num_agents):
            aid_j = agent_ids[j]
            prof_j = governance_manager.profiles[aid_j]
            r_j = prof_j.reputation
            p_j = int(prof_j.permission)

            if i == j:
                # Self-loop with unit authority
                src_list.append(i)
                dst_list.append(j)
                weight_list.append(1.0)
                continue

            # Component 1: Mutual trust
            t_ij = (r_i * r_j) / max(r_max ** 2, 1e-6)

            # Component 2: Shared permission alignment
            p_ij = 1.0 - (abs(p_i - p_j) / 2.0)

            # Component 3: Oversight authority
            if p_i >= p_j:
                o_ij = 1.0
            else:
                o_ij = r_j / max(r_max, 1e-6)

            # Composite weight
            w_ij = (
                alpha_trust * t_ij
                + alpha_perm * p_ij
                + alpha_oversight * o_ij
            )
            w_ij = float(np.clip(w_ij, 0.0, 1.0))

            if w_ij >= theta_edge:
                src_list.append(i)
                dst_list.append(j)
                weight_list.append(w_ij)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_weight = torch.tensor(weight_list, dtype=torch.float32)

    if device is not None:
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)

    return node_features, edge_index, edge_weight

