"""
Shared separated gradient-clipping utility for Option B models.

Clips three strictly disjoint parameter groups independently:
1. actor_params:  Decentralized actor heads (pure policy-gradient norm)
2. shared_params: Shared encoder / GNN / fusion parameters (actor + critic grads retained)
3. critic_params: Centralized critic head

Records exact L2 pre-clipping and post-clipping gradient norms for each group.
"""

from typing import Dict, Iterable, List
import torch
import torch.nn as nn


def compute_group_grad_norm(params: List[nn.Parameter]) -> float:
    """Compute exact L2 gradient norm over a parameter list."""
    sq_sum = 0.0
    for p in params:
        if p.grad is not None:
            sq_sum += float(p.grad.detach().data.norm(2).item() ** 2)
    return float(sq_sum ** 0.5)


def clip_separated_grad_norms(
    actor_params: Iterable[nn.Parameter],
    shared_params: Iterable[nn.Parameter],
    critic_params: Iterable[nn.Parameter],
    max_grad_norm: float,
) -> Dict[str, float]:
    """
    Independently clip actor-head, shared-encoder, and critic-head gradients.

    Raises:
        ValueError: if any parameter appears in more than one group.
    """
    actor_list = list(actor_params)
    shared_list = list(shared_params)
    critic_list = list(critic_params)

    actor_ids = {id(p) for p in actor_list}
    shared_ids = {id(p) for p in shared_list}
    critic_ids = {id(p) for p in critic_list}
    if (actor_ids & shared_ids) or (actor_ids & critic_ids) or (shared_ids & critic_ids):
        raise ValueError("Gradient-clipping parameter groups must be strictly disjoint.")

    actor_pre = float(nn.utils.clip_grad_norm_(actor_list, max_grad_norm).item())
    actor_post = compute_group_grad_norm(actor_list)

    shared_pre = float(nn.utils.clip_grad_norm_(shared_list, max_grad_norm).item())
    shared_post = compute_group_grad_norm(shared_list)

    critic_pre = float(nn.utils.clip_grad_norm_(critic_list, max_grad_norm).item())
    critic_post = compute_group_grad_norm(critic_list)

    return {
        "grad_norm_actor_pre": actor_pre,
        "grad_norm_actor_post": actor_post,
        "grad_norm_shared_pre": shared_pre,
        "grad_norm_shared_post": shared_post,
        "grad_norm_critic_pre": critic_pre,
        "grad_norm_critic_post": critic_post,
    }
