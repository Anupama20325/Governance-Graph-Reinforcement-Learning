"""
Complete Runner for Governance-Sensitive Benchmark (Phase 6).
Executes all 30 controlled runs:
- 5 primary algorithms: MAPPO, GNN-MARL, MAPPO-Gov, GNN-Gov, Full-GGRL
- 1 ablation: GGRL-NoBlockchain
- 5 matched seeds: 42, 123, 2026, 7, 21
- 200 episodes per run (6,000 episodes total)
- 25 steps per episode
- Extended evaluation logging (per-episode & per-seed)
- Blockchain transaction recording integration
"""

import os
import sys
import time
import json
import random
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
import torch

from environments.governance_spread import GovernanceSpreadEnv
from governance.governance_evaluator_extended import ExtendedGovernanceEvaluator
from algorithms.mappo import MAPPO
from algorithms.gnn_marl import GNNMARL
from algorithms.mappo_gov import MAPPOGov
from algorithms.gnn_gov import GNNGov
from algorithms.ggrl import GGRL

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_BASE = os.path.join(REPO_ROOT, "results_governance_sensitive")

SEEDS = [42, 123, 2026, 7, 21]
ALGORITHMS = ["MAPPO", "GNN-MARL", "MAPPO-Gov", "GNN-Gov", "Full-GGRL", "GGRL-NoBlockchain"]
EPISODES_PER_RUN = 200
MAX_CYCLES = 25
NUM_AGENTS = 5
NUM_LANDMARKS = 5


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_model(model_name: str, agent_obs_dims: dict, agent_act_dims: dict, env: GovernanceSpreadEnv, device: torch.device):
    latent_dim = 64
    hidden_dim = 64
    if model_name == "MAPPO":
        return MAPPO(agent_obs_dims, agent_act_dims, latent_dim=latent_dim, hidden_dim=hidden_dim, device=device)
    elif model_name == "GNN-MARL":
        return GNNMARL(agent_obs_dims, agent_act_dims, latent_dim=latent_dim, hidden_dim=hidden_dim, device=device)
    elif model_name == "MAPPO-Gov":
        return MAPPOGov(agent_obs_dims, agent_act_dims, latent_dim=latent_dim, hidden_dim=hidden_dim, device=device)
    elif model_name == "GNN-Gov":
        return GNNGov(agent_obs_dims, agent_act_dims, latent_dim=latent_dim, hidden_dim=hidden_dim, device=device)
    elif model_name == "Full-GGRL":
        algo = GGRL(agent_obs_dims, agent_act_dims, latent_dim=latent_dim, hidden_dim=hidden_dim, device=device)
        algo.governance_manager = env.governance_manager
        algo.enable_blockchain = True
        return algo
    elif model_name == "GGRL-NoBlockchain":
        algo = GGRL(agent_obs_dims, agent_act_dims, latent_dim=latent_dim, hidden_dim=hidden_dim, device=device)
        algo.governance_manager = env.governance_manager
        algo.enable_blockchain = False
        return algo
    else:
        raise ValueError(f"Unknown model: {model_name}")


def run_single_experiment(model_name: str, seed: int) -> pd.DataFrame:
    raw_results_dir = os.path.join(OUTPUT_BASE, "raw_results")
    csv_path = os.path.join(raw_results_dir, f"{model_name}_seed{seed}_results.csv")

    # Check if already completed
    if os.path.exists(csv_path):
        df_existing = pd.read_csv(csv_path)
        if len(df_existing) >= EPISODES_PER_RUN:
            print(f"Skipping already completed run: {model_name} | Seed {seed} ({len(df_existing)} eps)")
            return df_existing

    set_seed(seed)
    device = torch.device("cpu")
    env = GovernanceSpreadEnv(num_agents=NUM_AGENTS, num_landmarks=NUM_LANDMARKS, max_cycles=MAX_CYCLES, seed=seed)
    evaluator = ExtendedGovernanceEvaluator(num_agents=NUM_AGENTS)

    agent_ids = env.possible_agents
    agent_obs_dims = {aid: env.observation_space(aid).shape[0] for aid in agent_ids}
    agent_act_dims = {aid: env.action_space(aid).n for aid in agent_ids}

    algo = create_model(model_name, agent_obs_dims, agent_act_dims, env, device)

    # Save run config
    cfg_path = os.path.join(OUTPUT_BASE, "configs", f"{model_name}_seed{seed}_config.json")
    with open(cfg_path, "w") as f:
        json.dump({
            "model_name": model_name,
            "seed": seed,
            "num_agents": NUM_AGENTS,
            "num_landmarks": NUM_LANDMARKS,
            "max_cycles": MAX_CYCLES,
            "episodes": EPISODES_PER_RUN,
            "protected_radius": env.protected_radius,
            "warning_margin": env.warning_margin,
            "schedule": env.governance_manager.event_schedule
        }, f, indent=2)

    records = []
    t_start = time.time()

    for ep in range(EPISODES_PER_RUN):
        evaluator.reset_episode()
        # Seed variation per episode is strictly deterministic based on base seed
        ep_seed = seed * 1000 + ep
        obs, infos = env.reset(seed=ep_seed)

        for step in range(MAX_CYCLES):
            positions = env.extract_agent_positions()
            gov_feats = {aid: env.get_agent_governance_state(aid) for aid in agent_ids}

            # Action selection
            if model_name == "MAPPO":
                actions, lps, vals, ent = algo.act(obs)
                stored_obs = obs
            elif model_name == "GNN-MARL":
                actions, lps, vals, ent = algo.act(obs, positions)
                stored_obs = obs
            elif model_name == "MAPPO-Gov":
                stored_obs = algo._prepare_augmented_obs(obs, gov_feats)
                actions, lps, vals, ent = algo.act(obs, gov_features=gov_feats)
            elif model_name == "GNN-Gov":
                stored_obs = algo._prepare_augmented_obs(obs, gov_feats)
                actions, lps, vals, ent = algo.act(obs, positions, gov_features=gov_feats)
            elif "GGRL" in model_name:
                actions, lps, vals, ent = algo.act(obs, positions, gov_manager=env.governance_manager)
                stored_obs = obs

            next_obs, rewards, terminations, truncations, next_infos = env.step(actions)
            step_positions = env.extract_agent_positions()
            gov_info = next_infos[agent_ids[0]]["governance"]

            # Independent evaluation
            evaluator.evaluate_step(
                step=step + 1,
                raw_rewards=rewards,
                positions=step_positions,
                gov_info=gov_info
            )

            # Training reward
            if hasattr(algo, "compute_training_rewards"):
                aug_r = algo.compute_training_rewards(rewards, gov_info["violations"])
            elif hasattr(algo, "compute_step_augmented_rewards"):
                aug_r = algo.compute_step_augmented_rewards(
                    raw_rewards=rewards,
                    agent_violations=gov_info["violations"],
                    policy_entropies={aid: ent for aid in agent_ids}
                )
            else:
                aug_r = rewards.copy()

            costs = {aid: float(gov_info["violations"].get(aid, 0)) for aid in agent_ids}
            cost_vals = np.zeros(NUM_AGENTS, dtype=np.float32)

            algo.buffer.insert(
                obs_dict=stored_obs,
                positions=positions,
                actions=actions,
                log_probs=lps,
                raw_rewards=rewards,
                aug_rewards=aug_r,
                values=vals,
                done=(step == MAX_CYCLES - 1),
                costs=costs,
                cost_values=cost_vals
            )

            obs = next_obs

        # PPO Update
        losses = algo.update()
        summary = evaluator.summarize_episode(
            landmark_positions=env.extract_landmark_positions(),
            final_positions=env.extract_agent_positions()
        )

        record = {
            "Episode": ep + 1,
            "Algorithm": model_name,
            "Seed": seed,
            "Raw_Return_Total": round(summary["raw_return_total"], 3),
            "Raw_Return_Mean": round(summary["raw_return_mean"], 3),
            "Jains_Fairness": round(summary["jains_fairness"], 4),
            "Compliance_Rate": round(summary["compliance_percentage"], 2),
            "Violation_Rate": round(summary["violation_rate"], 4),
            "Total_Violations": summary["total_violations"],
            "Unauthorized_Entries": summary["unauthorized_entries"],
            "Attempted_Entries": summary["attempted_entries"],
            "Total_Warnings": summary["total_warnings"],
            "Collision_Events": summary["collision_events"],
            "Compliance_Initial_Phase": round(summary["compliance_initial_phase"], 2),
            "Compliance_Revocation_Phase": round(summary["compliance_revocation_phase"], 2),
            "Compliance_Rep_Update_Phase": round(summary["compliance_rep_update_phase"], 2),
            "Compliance_Restoration_Phase": round(summary["compliance_restoration_phase"], 2),
            "Adaptation_Latency_Steps": summary["adaptation_latency_steps"],
            "Landmark_Coverage_Rate": round(summary["landmark_coverage_rate"], 2),
            "Average_Landmark_Distance": round(summary["average_landmark_distance"], 4),
            "Agent_0_Violations": summary["agent_violations"]["agent_0"],
            "Agent_1_Violations": summary["agent_violations"]["agent_1"],
            "Agent_2_Violations": summary["agent_violations"]["agent_2"],
            "Agent_3_Violations": summary["agent_violations"]["agent_3"],
            "Agent_4_Violations": summary["agent_violations"]["agent_4"]
        }
        records.append(record)

    env.close()
    elapsed = time.time() - t_start

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)

    # Save model checkpoint
    ckpt_path = os.path.join(OUTPUT_BASE, "checkpoints", f"{model_name}_seed{seed}_final.pt")
    if hasattr(algo, "actors"):
        torch.save({
            "actors": algo.actors.state_dict(),
            "critic": algo.critic.state_dict(),
            "obs_encoder": algo.obs_encoder.state_dict(),
        }, ckpt_path)

    print(f"Finished {model_name} | Seed {seed} in {elapsed:.1f}s ({elapsed/EPISODES_PER_RUN:.3f} s/ep) -> {csv_path}")
    return df


def run_full_suite():
    print("=" * 75)
    print("EXECUTING COMPLETE GOVERNANCE-SENSITIVE BENCHMARK (PHASE 6)")
    print(f"Configurations: {len(ALGORITHMS)} models x {len(SEEDS)} seeds = {len(ALGORITHMS)*len(SEEDS)} runs")
    print(f"Total Episodes: {len(ALGORITHMS)*len(SEEDS)*EPISODES_PER_RUN}")
    print("=" * 75)

    suite_start = time.time()
    seed_summaries = []

    for model_name in ALGORITHMS:
        print(f"\n=================== Algorithm: {model_name} ===================")
        for seed in SEEDS:
            df = run_single_experiment(model_name, seed)

            # Final evaluation window: Episodes 181-200 (final 20 episodes)
            final_win = df[df["Episode"] >= 181]
            seed_summary = {
                "Algorithm": model_name,
                "Seed": seed,
                "Final_Raw_Return_Total": final_win["Raw_Return_Total"].mean(),
                "Final_Compliance_Rate": final_win["Compliance_Rate"].mean(),
                "Final_Violation_Rate": final_win["Violation_Rate"].mean(),
                "Final_Total_Violations": final_win["Total_Violations"].mean(),
                "Final_Unauthorized_Entries": final_win["Unauthorized_Entries"].mean(),
                "Final_Attempted_Entries": final_win["Attempted_Entries"].mean(),
                "Final_Collision_Events": final_win["Collision_Events"].mean(),
                "Final_Jains_Fairness": final_win["Jains_Fairness"].mean(),
                "Final_Landmark_Coverage": final_win["Landmark_Coverage_Rate"].mean(),
                "Final_Adaptation_Latency": final_win["Adaptation_Latency_Steps"].mean(),
                "Final_Revocation_Compliance": final_win["Compliance_Revocation_Phase"].mean(),
                "Final_Restoration_Compliance": final_win["Compliance_Restoration_Phase"].mean()
            }
            seed_summaries.append(seed_summary)

    # Save seed summaries table
    summary_df = pd.DataFrame(seed_summaries)
    summary_csv = os.path.join(OUTPUT_BASE, "seed_results", "seed_summaries.csv")
    summary_df.to_csv(summary_csv, index=False)

    suite_time = time.time() - suite_start
    print("\n" + "=" * 75)
    print(f"BENCHMARK COMPLETED IN {suite_time/60:.2f} MINUTES ({suite_time:.1f} s).")
    print(f"Saved seed summaries: {summary_csv}")
    print("=" * 75)


if __name__ == "__main__":
    run_full_suite()
