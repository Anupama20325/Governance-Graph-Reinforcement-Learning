"""
Graph Utility Functions (Phase 2B).

Constructs:
1. Interaction Graph: Dynamic spatial proximity graph based on agent coordinates.
2. Complete / K-NN Adjacency: Fallback or dense topology.
"""

from typing import Dict, List, Tuple, Optional, Union
import numpy as np
import torch


def build_interaction_graph(
    positions: Union[Dict[str, np.ndarray], np.ndarray, torch.Tensor],
    comm_radius: float = 0.80,
    device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build dynamic interaction graph based on Euclidean distance threshold.

    Edge exists if d(i, j) < comm_radius. Self-loops are always included.
    Edge weight is normalized inverse distance: w_ij = exp(-d_ij / comm_radius).

    Args:
        positions: Dict mapping agent_id -> (2,) array, or tensor/array of shape (N, 2).
        comm_radius: Communication/interaction radius.
        device: PyTorch device.

    Returns:
        edge_index: LongTensor of shape (2, num_edges)
        edge_weight: FloatTensor of shape (num_edges,)
    """
    if isinstance(positions, dict):
        # Sort keys to ensure deterministic ordering
        sorted_keys = sorted(list(positions.keys()))
        pos_array = np.array([positions[k] for k in sorted_keys], dtype=np.float32)
    elif isinstance(positions, torch.Tensor):
        pos_array = positions.detach().cpu().numpy()
    else:
        pos_array = np.array(positions, dtype=np.float32)

    num_agents = pos_array.shape[0]
    src_list = []
    dst_list = []
    weight_list = []

    for i in range(num_agents):
        for j in range(num_agents):
            if i == j:
                # Self-loop with unit weight
                src_list.append(i)
                dst_list.append(j)
                weight_list.append(1.0)
            else:
                dist = float(np.linalg.norm(pos_array[i] - pos_array[j]))
                if dist < comm_radius:
                    src_list.append(i)
                    dst_list.append(j)
                    # Gaussian distance kernel
                    weight_list.append(float(np.exp(-dist / max(comm_radius, 1e-4))))

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_weight = torch.tensor(weight_list, dtype=torch.float32)

    if device is not None:
        edge_index = edge_index.to(device)
        edge_weight = edge_weight.to(device)

    return edge_index, edge_weight

