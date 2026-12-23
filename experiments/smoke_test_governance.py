"""
Smoke Test for Governance-Sensitive Multi-Agent Benchmark.
Validates:
1. All 5 primary algorithms (MAPPO, GNN-MARL, MAPPO-Gov, GNN-Gov, Full GGRL).
2. Additional ablation: GGRL-NoBlockchain.
3. 2-episode forward pass, action selection, environment stepping, reward attribution,
   buffer storage, PPO update, and extended evaluation logging.
4. Identical seed execution and zero memory/runtime errors.
"""

import os
import sys
import numpy as np
import torch

from environments.governance_spread import GovernanceSpreadEnv
from governance.governance_evaluator_extended import ExtendedGovernanceEvaluator
from algorithms.mappo import MAPPO
from algorithms.gnn_marl import GNNMARL
from algorithms.mappo_gov import MAPPOGov
from algorithms.gnn_gov import GNNGov
from algorithms.ggrl import GGRL


def run_smoke_test():
    print("=" * 70)
    print("STARTING GOVERNANCE-SENSITIVE SMOKE TEST (PHASE 5)")
    print("=" * 70)

    num_agents = 5
    num_landmarks = 5
    max_cycles = 25
    episodes = 2
    seed = 42

    models = ["MAPPO", "GNN-MARL", "MAPPO-Gov", "GNN-Gov", "Full-GGRL", "GGRL-NoBlockchain"]

    for model_name in models:
        print(f"\n---> Testing Model: {model_name}...")
        env = GovernanceSpreadEnv(num_agents=num_agents, num_landmarks=num_landmarks, max_cycles=max_cycles, seed=seed)
        obs, infos = env.reset(seed=seed)
        evaluator = ExtendedGovernanceEvaluator(num_agents=num_agents)

        agent_ids = env.possible_agents
        agent_obs_dims = {aid: env.observation_space(aid).shape[0] for aid in agent_ids}
        agent_act_dims = {aid: env.action_space(aid).n for aid in agent_ids}

        # Instantiate algorithm
        if model_name == "MAPPO":
            algo = MAPPO(agent_obs_dims, agent_act_dims, latent_dim=32, hidden_dim=32)
        elif model_name == "GNN-MARL":
            algo = GNNMARL(agent_obs_dims, agent_act_dims, latent_dim=32, hidden_dim=32)
        elif model_name == "MAPPO-Gov":
            algo = MAPPOGov(agent_obs_dims, agent_act_dims, latent_dim=32, hidden_dim=32)
        elif model_name == "GNN-Gov":
            algo = GNNGov(agent_obs_dims, agent_act_dims, latent_dim=32, hidden_dim=32)
        elif model_name == "Full-GGRL":
            algo = GGRL(agent_obs_dims, agent_act_dims, latent_dim=32, hidden_dim=32)
            algo.governance_manager = env.governance_manager
            algo.enable_blockchain = True
        elif model_name == "GGRL-NoBlockchain":
            algo = GGRL(agent_obs_dims, agent_act_dims, latent_dim=32, hidden_dim=32)
            algo.governance_manager = env.governance_manager
            algo.enable_blockchain = False

        for ep in range(episodes):
            evaluator.reset_episode()
            obs, infos = env.reset(seed=seed + ep)
            ep_return = 0.0

            for step in range(max_cycles):
                positions = env.extract_agent_positions()
                gov_feats = {aid: env.get_agent_governance_state(aid) for aid in agent_ids}

                # Act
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

                # Step
                next_obs, rewards, terminations, truncations, next_infos = env.step(actions)
                step_positions = env.extract_agent_positions()
                gov_info = next_infos[agent_ids[0]]["governance"]

                # Evaluate
                res = evaluator.evaluate_step(
                    step=step + 1,
                    raw_rewards=rewards,
                    positions=step_positions,
                    gov_info=gov_info
                )

                # Training reward computation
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
                cost_vals = np.zeros(num_agents, dtype=np.float32)

                algo.buffer.insert(
                    obs_dict=stored_obs,
                    positions=positions,
                    actions=actions,
                    log_probs=lps,
                    raw_rewards=rewards,
                    aug_rewards=aug_r,
                    values=vals,
                    done=(step == max_cycles - 1),
                    costs=costs,
                    cost_values=cost_vals
                )

                obs = next_obs
                ep_return += sum(rewards.values())

            # Update
            losses = algo.update()
            summary = evaluator.summarize_episode(
                landmark_positions=env.extract_landmark_positions(),
                final_positions=env.extract_agent_positions()
            )
            print(f"  Ep {ep+1}: Raw Return={summary['raw_return_total']:.2f}, "
                  f"Compliance={summary['compliance_percentage']:.1f}%, "
                  f"Violations={summary['total_violations']}, "
                  f"Losses={losses.get('actor_loss', 0.0):.4f}")

        env.close()
        print(f"---> {model_name} passed smoke test successfully.")

    print("\n" + "=" * 70)
    print("ALL 6 ALGORITHMIC CONFIGURATIONS PASSED SMOKE TESTING WITH ZERO ERRORS.")
    print("=" * 70)


if __name__ == "__main__":
    run_smoke_test()
