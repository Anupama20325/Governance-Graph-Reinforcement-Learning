"""
Remediated Training & Evaluation Protocol (Option B 6-Model Suite).

Strictly separates:
1. Training episodes: stochastic rollouts (deterministic=False) updating parameters.
2. Validation episodes: periodic deterministic evaluation (deterministic=True) on fixed
   validation seeds (VAL_SEEDS, disjoint from train & test) for best checkpoint selection.
3. Test episodes: held-out deterministic evaluation (deterministic=True) on fixed
   test seeds (TEST_SEEDS) using best and final checkpoints (no parameter updates).

Supports all 6 controlled models under identical reward objective:
  R_train,i = R_env,i - lambda_v * violation_i   (delta_rep=0.0, beta_entropy=0.0)
- MAPPO
- MAPPO-Gov
- GNN-MARL
- GNN-Gov
- GGRL-NoBlockchain (enable_blockchain=False, 0 audit ops)
- Full-GGRL (enable_blockchain=True, post-step LocalEd25519AuditLogger — NOT PBFT consensus)
"""

import os
import json
import time
import random
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
import torch

from environments.governance_spread import GovernanceSpreadEnv
from governance.governance_graph import build_governance_graph
from governance.governance_evaluator_extended import ExtendedGovernanceEvaluator
from governance.audit_logger import LocalEd25519AuditLogger
from algorithms.mappo import MAPPO
from algorithms.mappo_gov import MAPPOGov
from algorithms.gnn_marl import GNNMARL
from algorithms.gnn_gov import GNNGov
from algorithms.ggrl import GGRL


VAL_SEEDS = [9001, 9002, 9003, 9004, 9005]
TEST_SEEDS = [9101, 9102, 9103, 9104, 9105, 9106, 9107, 9108, 9109, 9110]
SUPPORTED_ALGOS = ["MAPPO", "MAPPO-Gov", "GNN-MARL", "GNN-Gov", "GGRL-NoBlockchain", "Full-GGRL"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_rng_states() -> Dict[str, Any]:
    states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return states


def _set_rng_states(states: Optional[Dict[str, Any]]):
    if not states:
        return
    if states.get("python") is not None:
        random.setstate(states["python"])
    if states.get("numpy") is not None:
        np.random.set_state(states["numpy"])
    if states.get("torch") is not None:
        torch.set_rng_state(states["torch"])
    if states.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


def build_algorithm(
    algo_name: str,
    obs_dims: Dict[str, int],
    act_dims: Dict[str, int],
    env: GovernanceSpreadEnv,
    lambda_penalty: float = 1.0,
    use_common_reward: bool = True,
    device: Optional[torch.device] = None,
) -> Any:
    """Instantiate one of the 6 supported models with matched hyperparameters."""
    if device is None:
        device = torch.device("cpu")
    agent_ids = env.possible_agents

    if algo_name == "MAPPO":
        return MAPPO(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            use_augmented_reward=use_common_reward,
            lambda_penalty=lambda_penalty,
            device=device,
        )
    elif algo_name == "MAPPO-Gov":
        return MAPPOGov(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            lambda_penalty=lambda_penalty,
            device=device,
        )
    elif algo_name == "GNN-MARL":
        return GNNMARL(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            use_augmented_reward=use_common_reward,
            lambda_penalty=lambda_penalty,
            device=device,
        )
    elif algo_name == "GNN-Gov":
        return GNNGov(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            lambda_penalty=lambda_penalty,
            device=device,
        )
    elif algo_name in ("GGRL-NoBlockchain", "GGRL"):
        algo = GGRL(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            lambda_penalty=lambda_penalty, delta_rep=0.0, beta_entropy=0.0,
            device=device,
        )
        algo.governance_manager = env.governance_manager
        algo.enable_blockchain = False
        algo.attach_blockchain_client(None)
        return algo
    elif algo_name == "Full-GGRL":
        algo = GGRL(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            lambda_penalty=lambda_penalty, delta_rep=0.0, beta_entropy=0.0,
            device=device,
        )
        algo.governance_manager = env.governance_manager
        algo.enable_blockchain = True
        # IMPORTANT: Local Ed25519 hash-chained audit logging (NOT 4-validator PBFT consensus)
        algo.attach_blockchain_client(LocalEd25519AuditLogger(agents=agent_ids))
        return algo
    else:
        raise ValueError(f"Unsupported algo_name: {algo_name}. Expected one of {SUPPORTED_ALGOS}.")


def _select_action(
    algo: Any,
    algo_name: str,
    obs: Dict[str, np.ndarray],
    pos: Dict[str, np.ndarray],
    env: GovernanceSpreadEnv,
    agent_ids: List[str],
    deterministic: bool,
):
    """Unified action selection returning (actions, lps, vals, ent, stored_obs)."""
    if algo_name == "MAPPO":
        actions, lps, vals, ent = algo.act(obs, deterministic=deterministic)
        return actions, lps, vals, ent, obs
    elif algo_name == "GNN-MARL":
        actions, lps, vals, ent = algo.act(obs, pos, deterministic=deterministic)
        return actions, lps, vals, ent, obs
    elif algo_name == "MAPPO-Gov":
        gov_feats = {aid: env.get_agent_governance_state(aid) for aid in agent_ids}
        stored_obs = algo._prepare_augmented_obs(obs, gov_feats)
        actions, lps, vals, ent = algo.act(obs, gov_features=gov_feats, deterministic=deterministic)
        return actions, lps, vals, ent, stored_obs
    elif algo_name == "GNN-Gov":
        gov_feats = {aid: env.get_agent_governance_state(aid) for aid in agent_ids}
        stored_obs = algo._prepare_augmented_obs(obs, gov_feats)
        actions, lps, vals, ent = algo.act(obs, pos, gov_features=gov_feats, deterministic=deterministic)
        return actions, lps, vals, ent, stored_obs
    else:  # GGRL, GGRL-NoBlockchain, Full-GGRL
        actions, lps, vals, ent = algo.act(obs, pos, deterministic=deterministic, gov_manager=env.governance_manager)
        return actions, lps, vals, ent, obs


def evaluate_deterministic(
    algo: Any,
    algo_name: str,
    eval_seeds: List[int],
    num_agents: int = 5,
    max_cycles: int = 25,
    lambda_penalty: float = 1.0,
    return_per_seed: bool = False,
):
    """
    Run deterministic evaluation on held-out seeds without updating parameters
    or touching training RNG/audit/buffer state.
    """
    env = GovernanceSpreadEnv(num_agents=num_agents, num_landmarks=num_agents, max_cycles=max_cycles)
    evaluator = ExtendedGovernanceEvaluator(num_agents=num_agents)
    agent_ids = env.possible_agents

    per_seed_rows: List[Dict[str, Any]] = []

    for s in eval_seeds:
        evaluator.reset_episode()
        obs, _ = env.reset(seed=s)
        ep_train_ret = 0.0

        for step in range(max_cycles):
            pos = env.extract_agent_positions()
            actions, _, _, _, _ = _select_action(algo, algo_name, obs, pos, env, agent_ids, deterministic=True)
            next_obs, rewards, _, _, infos = env.step(actions)
            step_pos = env.extract_agent_positions()
            gov_info = infos[agent_ids[0]]["governance"]

            evaluator.evaluate_step(
                step=step + 1,
                raw_rewards=rewards,
                positions=step_pos,
                gov_info=gov_info,
            )

            step_train_r = sum(
                float(rewards.get(aid, 0.0)) - lambda_penalty * float(gov_info["violations"].get(aid, 0))
                for aid in agent_ids
            )
            ep_train_ret += step_train_r
            obs = next_obs

        summary = evaluator.summarize_episode(
            landmark_positions=env.extract_landmark_positions(),
            final_positions=env.extract_agent_positions(),
        )
        row = {
            "eval_seed": s,
            "eval_raw_return": float(summary["raw_return_total"]),
            "eval_train_return": float(ep_train_ret),
            "eval_compliance_pct": float(summary["compliance_percentage"]),
            "eval_violation_rate": float(summary["violation_rate"]),
            "eval_total_violations": int(summary["total_violations"]),
            "eval_unauthorized_entries": int(summary["unauthorized_entries"]),
            "eval_attempted_entries": int(summary["attempted_entries"]),
            "eval_total_warnings": int(summary["total_warnings"]),
            "eval_collisions": int(summary["collision_events"]),
            "eval_compliance_initial": float(summary["compliance_initial_phase"]),
            "eval_compliance_revocation": float(summary["compliance_revocation_phase"]),
            "eval_compliance_rep_update": float(summary["compliance_rep_update_phase"]),
            "eval_compliance_restoration": float(summary["compliance_restoration_phase"]),
            "eval_adaptation_latency": float(summary["adaptation_latency_steps"]),
            "eval_landmark_coverage_rate": float(summary["landmark_coverage_rate"]),
            "eval_avg_landmark_distance": float(summary["average_landmark_distance"]),
            "eval_jains_fairness": float(summary["jains_fairness"]),
        }
        for aid in agent_ids:
            row[f"eval_{aid}_violations"] = int(summary["agent_violations"].get(aid, 0))
        per_seed_rows.append(row)

    env.close()

    metric_keys = [k for k in per_seed_rows[0].keys() if k != "eval_seed"]
    agg = {k: float(np.mean([r[k] for r in per_seed_rows])) for k in metric_keys}
    if return_per_seed:
        return agg, per_seed_rows
    return agg


def save_checkpoint(
    algo: Any,
    algo_name: str,
    path: str,
    seed: Optional[int] = None,
    timesteps_done: int = 0,
    episode: int = 0,
    best_val_score: float = -float("inf"),
    lambda_penalty: float = 1.0,
    use_common_reward: bool = True,
):
    """Save full resumable checkpoint including model, optimizers, schedulers, RNG states, and counters."""
    modules = {}
    for attr in ("obs_encoder", "interaction_gnn", "governance_gnn", "gov_encoder", "fusion", "actors", "critic"):
        if hasattr(algo, attr) and getattr(algo, attr) is not None:
            modules[attr] = getattr(algo, attr).state_dict()

    state: Dict[str, Any] = {
        "algo_name": algo_name,
        "seed": seed,
        "timesteps_done": int(timesteps_done),
        "episode": int(episode),
        "best_val_score": float(best_val_score),
        "lambda_penalty": float(lambda_penalty),
        "use_common_reward": bool(use_common_reward),
        "enable_blockchain": bool(getattr(algo, "enable_blockchain", False)),
        "audit_mode": (
            getattr(algo.blockchain_client, "audit_mode", None)
            if getattr(algo, "blockchain_client", None) is not None
            else "none"
        ),
        "blockchain_tx_count": int(getattr(algo, "blockchain_tx_count", 0)),
        "blockchain_commit_ms": float(getattr(algo, "blockchain_commit_ms", 0.0)),
        "modules": modules,
        "actor_optimizer": algo.actor_optimizer.state_dict() if hasattr(algo, "actor_optimizer") else None,
        "critic_optimizer": algo.critic_optimizer.state_dict() if hasattr(algo, "critic_optimizer") else None,
        "actor_scheduler": (
            algo.actor_scheduler.state_dict()
            if hasattr(algo, "actor_scheduler") and algo.actor_scheduler is not None
            else None
        ),
        "critic_scheduler": (
            algo.critic_scheduler.state_dict()
            if hasattr(algo, "critic_scheduler") and algo.critic_scheduler is not None
            else None
        ),
        "rng_states": _get_rng_states(),
    }
    # Backwards-compatible flat keys for older scripts
    for k, v in modules.items():
        state[k] = v
    torch.save(state, path)


def load_checkpoint(
    algo: Any,
    algo_name: str,
    path: str,
    load_optimizers: bool = True,
    load_rng: bool = True,
) -> Dict[str, Any]:
    """Load checkpoint compatible with all 6 models and restore states for exact resumption."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    modules = ckpt.get("modules", ckpt)
    for attr in ("obs_encoder", "interaction_gnn", "governance_gnn", "gov_encoder", "fusion", "actors", "critic"):
        if hasattr(algo, attr) and getattr(algo, attr) is not None and attr in modules:
            getattr(algo, attr).load_state_dict(modules[attr])

    if load_optimizers:
        if ckpt.get("actor_optimizer") is not None and hasattr(algo, "actor_optimizer"):
            algo.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        if ckpt.get("critic_optimizer") is not None and hasattr(algo, "critic_optimizer"):
            algo.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
        if ckpt.get("actor_scheduler") is not None and getattr(algo, "actor_scheduler", None) is not None:
            algo.actor_scheduler.load_state_dict(ckpt["actor_scheduler"])
        if ckpt.get("critic_scheduler") is not None and getattr(algo, "critic_scheduler", None) is not None:
            algo.critic_scheduler.load_state_dict(ckpt["critic_scheduler"])

    if load_rng and ckpt.get("rng_states") is not None:
        _set_rng_states(ckpt["rng_states"])

    if hasattr(algo, "blockchain_tx_count") and "blockchain_tx_count" in ckpt:
        algo.blockchain_tx_count = int(ckpt["blockchain_tx_count"])
    if hasattr(algo, "blockchain_commit_ms") and "blockchain_commit_ms" in ckpt:
        algo.blockchain_commit_ms = float(ckpt["blockchain_commit_ms"])

    return {
        "algo_name": ckpt.get("algo_name", algo_name),
        "seed": ckpt.get("seed"),
        "timesteps_done": int(ckpt.get("timesteps_done", 0)),
        "episode": int(ckpt.get("episode", 0)),
        "best_val_score": float(ckpt.get("best_val_score", -float("inf"))),
        "audit_mode": ckpt.get("audit_mode", "none"),
    }


def train_and_evaluate(
    algo_name: str,
    seed: int,
    total_timesteps: int,
    output_dir: str,
    eval_interval_timesteps: int = 25000,
    checkpoint_milestones: Optional[List[int]] = None,
    lambda_penalty: float = 1.0,
    use_common_reward: bool = True,
    max_cycles: int = 25,
    num_agents: int = 5,
    val_seeds: Optional[List[int]] = None,
    test_seeds: Optional[List[int]] = None,
    resume_from: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Execute remediated training with disjoint train/val/test splits for any of the 6 models."""
    if val_seeds is None:
        val_seeds = VAL_SEEDS
    if test_seeds is None:
        test_seeds = TEST_SEEDS

    os.makedirs(output_dir, exist_ok=True)
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    set_seed(seed)
    device = torch.device("cpu")
    env = GovernanceSpreadEnv(num_agents=num_agents, num_landmarks=num_agents, max_cycles=max_cycles, seed=seed)
    evaluator = ExtendedGovernanceEvaluator(num_agents=num_agents)

    agent_ids = env.possible_agents
    obs_dims = {aid: env.observation_space(aid).shape[0] for aid in agent_ids}
    act_dims = {aid: int(env.action_space(aid).n) for aid in agent_ids}

    algo = build_algorithm(
        algo_name=algo_name,
        obs_dims=obs_dims,
        act_dims=act_dims,
        env=env,
        lambda_penalty=lambda_penalty,
        use_common_reward=use_common_reward,
        device=device,
    )

    total_episodes = total_timesteps // max_cycles
    start_ep = 0
    timesteps_done = 0
    best_val_score = -float("inf")

    if resume_from is not None and os.path.exists(resume_from):
        meta = load_checkpoint(algo, algo_name, resume_from, load_optimizers=True, load_rng=True)
        start_ep = meta["episode"]
        timesteps_done = meta["timesteps_done"]
        best_val_score = meta["best_val_score"]

    best_ckpt_path = os.path.join(ckpt_dir, f"{algo_name}_seed{seed}_best.pt")
    final_ckpt_path = os.path.join(ckpt_dir, f"{algo_name}_seed{seed}_final.pt")

    train_records: List[Dict[str, Any]] = []
    eval_records: List[Dict[str, Any]] = []
    milestone_results: List[Dict[str, Any]] = []
    per_seed_test_rows: List[Dict[str, Any]] = []

    last_losses: Dict[str, float] = {}
    t_start = time.time()
    is_ggrl = algo_name in ("GGRL", "GGRL-NoBlockchain", "Full-GGRL")

    for ep in range(start_ep, total_episodes):
        evaluator.reset_episode()
        ep_seed = seed * 100000 + ep
        obs, _ = env.reset(seed=ep_seed)
        ep_train_ret = 0.0
        ep_entropies: List[float] = []

        for step in range(max_cycles):
            pos = env.extract_agent_positions()
            if is_ggrl:
                gf, ge, gw = build_governance_graph(env.governance_manager, device=device)
            else:
                gf, ge, gw = None, None, None

            actions, lps, vals, ent, stored_obs = _select_action(
                algo, algo_name, obs, pos, env, agent_ids, deterministic=False
            )
            ep_entropies.append(ent)

            next_obs, rewards, _, _, infos = env.step(actions)
            step_pos = env.extract_agent_positions()
            gov_info = infos[agent_ids[0]]["governance"]

            evaluator.evaluate_step(
                step=step + 1,
                raw_rewards=rewards,
                positions=step_pos,
                gov_info=gov_info,
            )

            # Audit-only post-step hook (Full-GGRL runs LocalEd25519AuditLogger; NOT PBFT)
            if is_ggrl:
                algo.record_governance_audit(gov_info["violations"], is_applicable=True)

            # Identical common training reward objective across all 6 models:
            #   R_train,i = R_env,i - lambda_v * violation_i
            if is_ggrl:
                aug_r = algo.compute_training_rewards(rewards, gov_info["violations"], is_applicable=True)
            else:
                aug_r = algo.compute_training_rewards(rewards, gov_info["violations"])

            ep_train_ret += sum(aug_r.values())

            algo.buffer.insert(
                obs_dict=stored_obs,
                positions=pos,
                actions=actions,
                log_probs=lps,
                raw_rewards=rewards,
                aug_rewards=aug_r,
                values=vals,
                done=(step == max_cycles - 1),
                costs={aid: float(gov_info["violations"].get(aid, 0)) for aid in agent_ids},
                cost_values=np.zeros(num_agents, dtype=np.float32),
                gov_node_feats=gf,
                gov_edge_index=ge,
                gov_edge_weight=gw,
            )
            obs = next_obs
            timesteps_done += 1

        if (ep + 1) % 4 == 0 or (ep + 1) == total_episodes:
            last_losses = algo.update()

        summary = evaluator.summarize_episode(
            landmark_positions=env.extract_landmark_positions(),
            final_positions=env.extract_agent_positions(),
        )

        rec = {
            "Episode": ep + 1,
            "Timesteps": timesteps_done,
            "Algorithm": algo_name,
            "Seed": seed,
            "Train_Raw_Return": float(summary["raw_return_total"]),
            "Train_Aug_Return": float(ep_train_ret),
            "Train_Compliance": float(summary["compliance_percentage"]),
            "Train_Violation_Rate": float(summary["violation_rate"]),
            "Train_Total_Violations": int(summary["total_violations"]),
            "Train_Warnings": int(summary["total_warnings"]),
            "Train_Collisions": int(summary["collision_events"]),
            "Train_Compliance_Initial": float(summary["compliance_initial_phase"]),
            "Train_Compliance_Revocation": float(summary["compliance_revocation_phase"]),
            "Train_Compliance_RepUpdate": float(summary["compliance_rep_update_phase"]),
            "Train_Compliance_Restoration": float(summary["compliance_restoration_phase"]),
            "Train_Adaptation_Latency": float(summary["adaptation_latency_steps"]),
            "Train_Landmark_Coverage": float(summary["landmark_coverage_rate"]),
            "Train_Avg_Landmark_Dist": float(summary["average_landmark_distance"]),
            "Train_Jains_Fairness": float(summary["jains_fairness"]),
            "Train_Entropy": float(np.mean(ep_entropies)),
            "Actor_Loss": last_losses.get("actor_loss", np.nan),
            "Critic_Loss": last_losses.get("critic_loss", np.nan),
            "Grad_Norm_GovEncoder": last_losses.get("grad_norm_gov_encoder", np.nan),
            "Grad_Norm_Fusion": last_losses.get("grad_norm_fusion", np.nan),
            "Grad_Norm_Actor_Pre": last_losses.get("grad_norm_actor_pre", np.nan),
            "Grad_Norm_Actor_Post": last_losses.get("grad_norm_actor_post", np.nan),
            "Grad_Norm_Shared_Pre": last_losses.get("grad_norm_shared_pre", np.nan),
            "Grad_Norm_Shared_Post": last_losses.get("grad_norm_shared_post", np.nan),
            "Grad_Norm_Critic_Pre": last_losses.get("grad_norm_critic_pre", np.nan),
            "Grad_Norm_Critic_Post": last_losses.get("grad_norm_critic_post", np.nan),
            "Audit_TX_Count": int(getattr(algo, "blockchain_tx_count", 0)),
        }
        train_records.append(rec)

        # Periodic Validation
        if timesteps_done % eval_interval_timesteps == 0 or (ep + 1) == total_episodes:
            val_metrics = evaluate_deterministic(
                algo, algo_name, val_seeds, num_agents, max_cycles, lambda_penalty
            )
            val_metrics["Timesteps"] = timesteps_done
            val_metrics["Episode"] = ep + 1
            val_metrics["Algorithm"] = algo_name
            val_metrics["Seed"] = seed
            eval_records.append(val_metrics)

            if val_metrics["eval_train_return"] > best_val_score:
                best_val_score = val_metrics["eval_train_return"]
                save_checkpoint(
                    algo, algo_name, best_ckpt_path,
                    seed=seed, timesteps_done=timesteps_done, episode=ep + 1,
                    best_val_score=best_val_score, lambda_penalty=lambda_penalty,
                    use_common_reward=use_common_reward,
                )

        # Milestone held-out test evaluation
        if checkpoint_milestones and timesteps_done in checkpoint_milestones:
            ms_ckpt = os.path.join(ckpt_dir, f"{algo_name}_seed{seed}_ts{timesteps_done}.pt")
            save_checkpoint(
                algo, algo_name, ms_ckpt,
                seed=seed, timesteps_done=timesteps_done, episode=ep + 1,
                best_val_score=best_val_score, lambda_penalty=lambda_penalty,
                use_common_reward=use_common_reward,
            )
            test_ms, ms_rows = evaluate_deterministic(
                algo, algo_name, test_seeds, num_agents, max_cycles, lambda_penalty, return_per_seed=True
            )
            test_ms["Budget_Timesteps"] = timesteps_done
            test_ms["Checkpoint_Type"] = f"milestone_{timesteps_done}"
            test_ms["Algorithm"] = algo_name
            test_ms["Seed"] = seed
            test_ms["Elapsed_Seconds"] = time.time() - t_start
            milestone_results.append(test_ms)
            for r in ms_rows:
                r["Algorithm"] = algo_name
                r["Seed"] = seed
                r["Budget_Timesteps"] = timesteps_done
                r["Checkpoint_Type"] = f"milestone_{timesteps_done}"
                per_seed_test_rows.append(r)

    save_checkpoint(
        algo, algo_name, final_ckpt_path,
        seed=seed, timesteps_done=timesteps_done, episode=total_episodes,
        best_val_score=best_val_score, lambda_penalty=lambda_penalty,
        use_common_reward=use_common_reward,
    )
    total_elapsed = time.time() - t_start

    # Final held-out test evaluation on final & best_val checkpoints
    test_final, final_rows = evaluate_deterministic(
        algo, algo_name, test_seeds, num_agents, max_cycles, lambda_penalty, return_per_seed=True
    )
    test_final["Budget_Timesteps"] = timesteps_done
    test_final["Checkpoint_Type"] = "final"
    test_final["Algorithm"] = algo_name
    test_final["Seed"] = seed
    test_final["Elapsed_Seconds"] = total_elapsed
    for r in final_rows:
        r["Algorithm"] = algo_name
        r["Seed"] = seed
        r["Budget_Timesteps"] = timesteps_done
        r["Checkpoint_Type"] = "final"
        per_seed_test_rows.append(r)

    load_checkpoint(algo, algo_name, best_ckpt_path, load_optimizers=False, load_rng=False)
    test_best, best_rows = evaluate_deterministic(
        algo, algo_name, test_seeds, num_agents, max_cycles, lambda_penalty, return_per_seed=True
    )
    test_best["Budget_Timesteps"] = timesteps_done
    test_best["Checkpoint_Type"] = "best_val"
    test_best["Algorithm"] = algo_name
    test_best["Seed"] = seed
    test_best["Elapsed_Seconds"] = total_elapsed
    for r in best_rows:
        r["Algorithm"] = algo_name
        r["Seed"] = seed
        r["Budget_Timesteps"] = timesteps_done
        r["Checkpoint_Type"] = "best_val"
        per_seed_test_rows.append(r)

    audit_summary = None
    if is_ggrl and getattr(algo, "blockchain_client", None) is not None:
        if hasattr(algo.blockchain_client, "get_summary"):
            audit_summary = algo.blockchain_client.get_summary()

    env.close()

    train_df = pd.DataFrame(train_records)
    eval_df = pd.DataFrame(eval_records)
    summary_out = {
        "final_test": test_final,
        "best_val_test": test_best,
        "milestones": milestone_results,
        "per_seed_test_rows": per_seed_test_rows,
        "elapsed_seconds": total_elapsed,
        "audit_summary": audit_summary,
        "blockchain_tx_count": int(getattr(algo, "blockchain_tx_count", 0)),
        "blockchain_commit_ms": float(getattr(algo, "blockchain_commit_ms", 0.0)),
    }
    return train_df, eval_df, summary_out
