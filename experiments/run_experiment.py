"""
Experiment Runner for GGRL, MAPPO, GNN-MARL, and ConstrainedRL (Phase 2B).

Executes reproducible training and independent evaluation across PettingZoo MPE
environments (Spread, Adversary, Reference) with strict metric separation.
"""

import os
import sys
import argparse
import random
from typing import Optional, Dict, List, Any
import numpy as np
import pandas as pd
import torch

# Ensure repository root is on sys.path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from environments.env_factory import make_env, get_env_spaces, extract_agent_positions
from governance.evaluator import GovernanceEvaluator
from governance.metrics import calculate_episode_metrics, jains_fairness_index
from algorithms.mappo import MAPPO
from algorithms.gnn_marl import GNNMARL
from algorithms.constrained_rl import ConstrainedPPO
from algorithms.ggrl import GGRL


def set_seed(seed: int):
    """Set global random seeds for deterministic reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_algorithm(
    algo_name: str,
    env_name: str,
    agent_obs_dims: dict,
    agent_act_dims: dict,
    args: argparse.Namespace,
    device: torch.device
):
    """Instantiate selected MARL algorithm."""
    common_kwargs = {
        "agent_obs_dims": agent_obs_dims,
        "agent_act_dims": agent_act_dims,
        "latent_dim": args.latent_dim,
        "hidden_dim": args.hidden_dim,
        "lr_actor": args.lr_actor,
        "lr_critic": args.lr_critic,
        "clip_param": args.clip_param,
        "ppo_epochs": args.ppo_epochs,
        "batch_size": args.batch_size,
        "entropy_coef": args.entropy_coef,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "device": device
    }

    if algo_name == "mappo":
        return MAPPO(**common_kwargs)
    elif algo_name == "gnn_marl":
        return GNNMARL(comm_radius=args.comm_radius, **common_kwargs)
    elif algo_name == "constrained_rl":
        is_applicable = (env_name == "Spread")
        return ConstrainedPPO(
            cost_budget=args.cost_budget,
            initial_lambda=args.initial_lambda,
            lr_dual=args.lr_dual,
            is_applicable=is_applicable,
            **common_kwargs
        )
    elif algo_name == "ggrl":
        return GGRL(
            comm_radius=args.comm_radius,
            lambda_penalty=args.lambda_penalty,
            delta_rep=args.delta_rep,
            beta_entropy=args.beta_entropy,
            **common_kwargs
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}. Must be mappo, gnn_marl, constrained_rl, or ggrl.")


def run_experiment(
    algo_name: str = "ggrl",
    env_name: str = "Spread",
    episodes: int = 50,
    num_agents: int = 5,
    max_cycles: int = 25,
    seed: int = 42,
    output_dir: str = "results_phase2b",
    args: Optional[argparse.Namespace] = None
) -> pd.DataFrame:
    """
    Run full training and independent evaluation for an algorithm-environment pair.
    """
    if args is None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--latent_dim", type=int, default=64)
        parser.add_argument("--hidden_dim", type=int, default=64)
        parser.add_argument("--lr_actor", type=float, default=5e-4)
        parser.add_argument("--lr_critic", type=float, default=1e-3)
        parser.add_argument("--clip_param", type=float, default=0.2)
        parser.add_argument("--ppo_epochs", type=int, default=4)
        parser.add_argument("--batch_size", type=int, default=32)
        parser.add_argument("--entropy_coef", type=float, default=0.01)
        parser.add_argument("--gamma", type=float, default=0.99)
        parser.add_argument("--gae_lambda", type=float, default=0.95)
        parser.add_argument("--comm_radius", type=float, default=0.80)
        parser.add_argument("--lambda_penalty", type=float, default=1.0)
        parser.add_argument("--delta_rep", type=float, default=0.10)
        parser.add_argument("--beta_entropy", type=float, default=0.10)
        parser.add_argument("--cost_budget", type=float, default=0.05)
        parser.add_argument("--initial_lambda", type=float, default=1.0)
        parser.add_argument("--lr_dual", type=float, default=0.05)
        args, _ = parser.parse_known_args()

    set_seed(seed)
    device = torch.device("cpu")

    os.makedirs(output_dir, exist_ok=True)
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 1. Environment and space inspection
    env = make_env(env_name=env_name, num_agents=num_agents, max_cycles=max_cycles, seed=seed)
    spaces = get_env_spaces(env)
    agent_obs_dims = {aid: spaces[aid]["obs_dim"] for aid in env.possible_agents}
    agent_act_dims = {aid: spaces[aid]["act_dim"] for aid in env.possible_agents}
    agent_ids = sorted(list(env.possible_agents))

    # 2. Algorithm & Independent Evaluator
    algo = create_algorithm(algo_name, env_name, agent_obs_dims, agent_act_dims, args, device)
    evaluator = GovernanceEvaluator(env_name=env_name, collision_threshold=0.30)

    episode_records = []

    for ep in range(episodes):
        ep_seed = seed + ep * 1000
        obs_dict, _ = env.reset(seed=ep_seed)
        step_entropies = []
        agent_raw_returns = {aid: 0.0 for aid in agent_ids}
        last_losses = {}

        for step in range(max_cycles):
            positions = extract_agent_positions(env)
            if not positions:
                positions = {aid: np.zeros(2, dtype=np.float32) for aid in agent_ids}

            # Algorithm Action Selection
            if algo_name == "mappo":
                actions, lps, vals, ent = algo.act(obs_dict)
                cost_vals = np.zeros(len(agent_ids), dtype=np.float32)
            elif algo_name == "gnn_marl":
                actions, lps, vals, ent = algo.act(obs_dict, positions)
                cost_vals = np.zeros(len(agent_ids), dtype=np.float32)
            elif algo_name == "constrained_rl":
                actions, lps, vals, cost_vals, ent = algo.act(obs_dict)
            elif algo_name == "ggrl":
                actions, lps, vals, ent = algo.act(obs_dict, positions)
                cost_vals = np.zeros(len(agent_ids), dtype=np.float32)

            step_entropies.append(ent)

            # Environment Transition
            next_obs_dict, rewards_dict, terminations, truncations, infos = env.step(actions)
            step_positions = extract_agent_positions(env)
            if not step_positions:
                step_positions = positions

            # Independent Governance Evaluation
            eval_res = evaluator.evaluate_step(actions, positions=step_positions, env=env)

            # Reward Accounting
            for aid, r in rewards_dict.items():
                agent_raw_returns[aid] += float(r)

            done = any(terminations.values()) or any(truncations.values()) or (step == max_cycles - 1)

            # Compute algorithm-specific costs/augmentations
            costs = {aid: float(eval_res.agent_violations.get(aid, 0)) for aid in agent_ids}

            if algo_name == "ggrl":
                aug_rewards = algo.compute_step_augmented_rewards(
                    raw_rewards=rewards_dict,
                    agent_violations=eval_res.agent_violations,
                    policy_entropies={aid: ent for aid in agent_ids},
                    is_applicable=eval_res.is_applicable
                )
                algo.update_reputation(eval_res.agent_violations, is_applicable=eval_res.is_applicable)
            else:
                aug_rewards = rewards_dict.copy()

            # Insert into rollout buffer
            algo.buffer.insert(
                obs_dict=obs_dict,
                positions=positions,
                actions=actions,
                log_probs=lps,
                raw_rewards=rewards_dict,
                aug_rewards=aug_rewards,
                values=vals,
                done=done,
                costs=costs,
                cost_values=cost_vals
            )

            obs_dict = next_obs_dict

            if done:
                break

        # Periodic PPO updates
        losses = algo.update()
        if losses:
            last_losses = losses

        # Assemble independent evaluation metrics
        eval_summary = evaluator.reset_episode()
        metrics = calculate_episode_metrics(
            agent_raw_returns=agent_raw_returns,
            evaluator_summary=eval_summary,
            policy_entropies=step_entropies
        )

        record = {
            "Episode": ep + 1,
            "Environment": env_name,
            "Algorithm": algo_name.upper(),
            "Seed": seed,
            "Raw_Return_Total": round(metrics["raw_return_total"], 3),
            "Raw_Return_Mean": round(metrics["raw_return_mean"], 3),
            "Jains_Fairness": round(metrics["jains_fairness"], 4),
            "Jains_Fairness_Shifted": round(metrics["jains_fairness_shifted"], 4),
            "Collision_Events": metrics.get("collision_events", 0),
            "Violation_Steps": metrics.get("violation_steps", 0),
            "Violation_Rate": (
                round(metrics["violation_rate"], 4) if metrics["violation_rate"] is not None else "N/A"
            ),
            "Compliance_Rate": (
                round(metrics["compliance_rate"], 2) if metrics["compliance_rate"] is not None else "N/A"
            ),
            "Compliance_Status": metrics["compliance_formatted"],
            "Policy_Entropy": round(metrics["policy_entropy"], 4),
            "Episode_Length": metrics["episode_length"],
            "Actor_Loss": round(last_losses.get("actor_loss", 0.0), 4),
            "Critic_Loss": round(last_losses.get("critic_loss", 0.0), 4),
        }
        if algo_name == "constrained_rl":
            record["Lagrange_Multiplier"] = round(algo.lagrange_multiplier, 4)

        episode_records.append(record)

        if (ep + 1) % max(episodes // 5, 1) == 0 or (ep + 1) == episodes:
            print(
                f"[{algo_name.upper()} | {env_name} | Seed {seed}] Episode {ep+1:3d}/{episodes:3d} | "
                f"Raw Return: {metrics['raw_return_total']:7.2f} | "
                f"Fairness: {metrics['jains_fairness']:5.3f} | "
                f"Compliance: {metrics['compliance_formatted']}"
            )

    env.close()
    df_results = pd.DataFrame(episode_records)

    # Save per-seed CSV
    csv_path = os.path.join(output_dir, f"{env_name}_{algo_name.upper()}_seed{seed}_results.csv")
    df_results.to_csv(csv_path, index=False)
    # Also save standard un-seeded name for backwards compatibility
    compat_csv_path = os.path.join(output_dir, f"{env_name}_{algo_name.upper()}_results.csv")
    df_results.to_csv(compat_csv_path, index=False)
    print(f"Saved experiment log to: {csv_path}")

    # Save Complete Checkpoint
    ckpt_path = os.path.join(checkpoint_dir, f"{env_name}_{algo_name.upper()}_seed{seed}_final.pt")
    save_checkpoint(algo, algo_name, env_name, episodes, seed, ckpt_path)
    compat_ckpt_path = os.path.join(checkpoint_dir, f"{env_name}_{algo_name.upper()}_final.pt")
    save_checkpoint(algo, algo_name, env_name, episodes, seed, compat_ckpt_path)
    print(f"Saved model checkpoint to: {ckpt_path}")

    return df_results


def save_checkpoint(algo, algo_name: str, env_name: str, episodes: int, seed: int, ckpt_path: str):
    """
    Save complete model state including all GNN encoders, fusion layer, actors, and critics.
    """
    ckpt = {
        "algo_name": algo_name,
        "env_name": env_name,
        "episodes": episodes,
        "seed": seed,
        "actors": algo.actors.state_dict() if hasattr(algo, "actors") else None,
        "critic": algo.critic.state_dict() if hasattr(algo, "critic") else None,
        "obs_encoder": algo.obs_encoder.state_dict() if hasattr(algo, "obs_encoder") else None,
        "interaction_gnn": algo.interaction_gnn.state_dict() if hasattr(algo, "interaction_gnn") else None,
        "governance_gnn": algo.governance_gnn.state_dict() if hasattr(algo, "governance_gnn") else None,
        "fusion": algo.fusion.state_dict() if hasattr(algo, "fusion") else None,
        "reward_critic": algo.reward_critic.state_dict() if hasattr(algo, "reward_critic") else None,
        "cost_critic": algo.cost_critic.state_dict() if hasattr(algo, "cost_critic") else None,
        "lagrange_multiplier": getattr(algo, "lagrange_multiplier", None),
    }
    torch.save(ckpt, ckpt_path)


def load_checkpoint(algo, ckpt_path: str):
    """
    Load complete model state including all GNN encoders, fusion layer, actors, and critics.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if hasattr(algo, "actors") and ckpt.get("actors") is not None:
        algo.actors.load_state_dict(ckpt["actors"])
    if hasattr(algo, "critic") and ckpt.get("critic") is not None:
        algo.critic.load_state_dict(ckpt["critic"])
    if hasattr(algo, "obs_encoder") and ckpt.get("obs_encoder") is not None:
        algo.obs_encoder.load_state_dict(ckpt["obs_encoder"])
    if hasattr(algo, "interaction_gnn") and ckpt.get("interaction_gnn") is not None:
        algo.interaction_gnn.load_state_dict(ckpt["interaction_gnn"])
    if hasattr(algo, "governance_gnn") and ckpt.get("governance_gnn") is not None:
        algo.governance_gnn.load_state_dict(ckpt["governance_gnn"])
    if hasattr(algo, "fusion") and ckpt.get("fusion") is not None:
        algo.fusion.load_state_dict(ckpt["fusion"])
    if hasattr(algo, "reward_critic") and ckpt.get("reward_critic") is not None:
        algo.reward_critic.load_state_dict(ckpt["reward_critic"])
    if hasattr(algo, "cost_critic") and ckpt.get("cost_critic") is not None:
        algo.cost_critic.load_state_dict(ckpt["cost_critic"])
    if ckpt.get("lagrange_multiplier") is not None and hasattr(algo, "lagrange_multiplier"):
        algo.lagrange_multiplier = ckpt["lagrange_multiplier"]
    return algo


def main():
    parser = argparse.ArgumentParser(description="GGRL Phase 2B Experiment Runner")
    parser.add_argument("--algo", type=str, default="ggrl", choices=["mappo", "gnn_marl", "constrained_rl", "ggrl"])
    parser.add_argument("--env", type=str, default="Spread", choices=["Spread", "Adversary", "Reference"])
    parser.add_argument("--episodes", type=int, default=10, help="Number of training episodes")
    parser.add_argument("--num_agents", type=int, default=5, help="Number of agents")
    parser.add_argument("--max_cycles", type=int, default=25, help="Steps per episode")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_dir", type=str, default="results_phase2b", help="Output directory")

    # Hyperparameters
    parser.add_argument("--latent_dim", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--lr_actor", type=float, default=5e-4)
    parser.add_argument("--lr_critic", type=float, default=1e-3)
    parser.add_argument("--clip_param", type=float, default=0.2)
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--comm_radius", type=float, default=0.80)
    parser.add_argument("--lambda_penalty", type=float, default=1.0)
    parser.add_argument("--delta_rep", type=float, default=0.10)
    parser.add_argument("--beta_entropy", type=float, default=0.10)
    parser.add_argument("--cost_budget", type=float, default=0.05)
    parser.add_argument("--initial_lambda", type=float, default=1.0)
    parser.add_argument("--lr_dual", type=float, default=0.05)

    args = parser.parse_args()

    run_experiment(
        algo_name=args.algo,
        env_name=args.env,
        episodes=args.episodes,
        num_agents=args.num_agents,
        max_cycles=args.max_cycles,
        seed=args.seed,
        output_dir=args.output_dir,
        args=args
    )


if __name__ == "__main__":
    main()
