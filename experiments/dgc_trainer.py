"""
Stage 3 & Stage 4 Trainer for the DGC-GGRL Redesign Benchmark.

Supports all 9 approved variants without touching experiments/remediated_trainer.py
or any frozen Option B model file:
  Batch 4A (7 core models):
    MAPPO, MAPPO-Gov, MAPPO-Gov-PID-L, GNN-MARL, GNN-Gov-PID-L, GGRL, DGC-GGRL-PID-L
  Batch 4B (2 controller-ablation variants on identical DGC-GGRL architecture):
    DGC-GGRL-Fixed, DGC-GGRL-DualAscent

Saves resumable checkpoints (including PIDLagrangianController state_dict and RNG states),
per-episode training CSVs, validation CSVs, held-out test CSVs (TEST_SEEDS=[9101..9200],
100 deterministic episodes/seed for stable CVaR_0.9), and per-seed diagnostics.
"""

import csv
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from environments.governance_spread import GovernanceSpreadEnv
from governance.governance_graph import build_governance_graph
from governance.governance_evaluator_extended import ExtendedGovernanceEvaluator
from algorithms.mappo import MAPPO
from algorithms.mappo_gov import MAPPOGov
from algorithms.gnn_marl import GNNMARL
from algorithms.ggrl import GGRL
from algorithms.dgc_ggrl import DGCGGRL
from algorithms.mappo_gov_pidl import MAPPOGovPIDL
from algorithms.gnn_gov_pidl import GNNGovPIDL


BATCH_4A_ALGOS = [
    "MAPPO",
    "MAPPO-Gov",
    "MAPPO-Gov-PID-L",
    "GNN-MARL",
    "GNN-Gov-PID-L",
    "GGRL",
    "DGC-GGRL-PID-L",
]
BATCH_4B_ALGOS = [
    "DGC-GGRL-Fixed",
    "DGC-GGRL-DualAscent",
]
ALL_SUPPORTED_ALGOS = BATCH_4A_ALGOS + BATCH_4B_ALGOS

PIDL_ALGOS = {
    "MAPPO-Gov-PID-L",
    "GNN-Gov-PID-L",
    "DGC-GGRL-PID-L",
    "DGC-GGRL-Fixed",
    "DGC-GGRL-DualAscent",
}
DGC_ALGOS = {"DGC-GGRL-PID-L", "DGC-GGRL-Fixed", "DGC-GGRL-DualAscent"}

DEFAULT_VAL_SEEDS = [9001, 9002, 9003, 9004, 9005]
DEFAULT_TEST_SEEDS = list(range(9101, 9201))  # 100 held-out test episodes per training seed


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_algo(
    algo_name: str,
    env: GovernanceSpreadEnv,
    lambda_penalty: float = 1.0,
    target_budget: float = 0.03,
    lambda_init: float = 0.0,
    kp: float = 0.5,
    ki: float = 0.05,
    kd: float = 0.1,
    alpha_d: float = 0.2,
    rho_i: float = 1.0,
    lambda_max: float = 20.0,
    device: Optional[torch.device] = None,
) -> Any:
    agent_ids = env.possible_agents
    obs_dims = {aid: env.observation_space(aid).shape[0] for aid in agent_ids}
    act_dims = {aid: env.action_space(aid).n for aid in agent_ids}
    dev = device if device is not None else torch.device("cpu")

    if algo_name == "MAPPO":
        return MAPPO(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            use_augmented_reward=True, lambda_penalty=lambda_penalty, device=dev,
        )
    elif algo_name == "MAPPO-Gov":
        return MAPPOGov(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            lambda_penalty=lambda_penalty, device=dev,
        )
    elif algo_name == "GNN-MARL":
        return GNNMARL(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            use_augmented_reward=True, lambda_penalty=lambda_penalty, device=dev,
        )
    elif algo_name == "GGRL":
        algo = GGRL(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            lambda_penalty=lambda_penalty, delta_rep=0.0, beta_entropy=0.0, device=dev,
        )
        algo.governance_manager = env.governance_manager
        algo.enable_blockchain = False
        algo.attach_blockchain_client(None)
        return algo
    elif algo_name == "MAPPO-Gov-PID-L":
        return MAPPOGovPIDL(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            target_budget=target_budget, lambda_init=lambda_init,
            kp=kp, ki=ki, kd=kd, alpha_d=alpha_d, rho_i=rho_i, lambda_max=lambda_max,
            device=dev,
        )
    elif algo_name == "GNN-Gov-PID-L":
        return GNNGovPIDL(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            target_budget=target_budget, lambda_init=lambda_init,
            kp=kp, ki=ki, kd=kd, alpha_d=alpha_d, rho_i=rho_i, lambda_max=lambda_max,
            device=dev,
        )
    elif algo_name in DGC_ALGOS:
        mode = {
            "DGC-GGRL-PID-L": "pid",
            "DGC-GGRL-DualAscent": "dual_ascent",
            "DGC-GGRL-Fixed": "fixed",
        }[algo_name]
        return DGCGGRL(
            obs_dims, act_dims, latent_dim=64, hidden_dim=64,
            controller_mode=mode,
            target_budget=target_budget, lambda_init=lambda_init,
            kp=kp, ki=ki, kd=kd, alpha_d=alpha_d, rho_i=rho_i, lambda_max=lambda_max,
            fixed_lambda=lambda_penalty, eta_lambda=ki,
            device=dev,
        )
    else:
        raise ValueError(f"Unsupported algo_name '{algo_name}'. Expected one of {ALL_SUPPORTED_ALGOS}.")


def _get_applicable_masks(env: GovernanceSpreadEnv, agent_ids: List[str]) -> Dict[str, float]:
    """FULL -> 0.0, RESTRICTED/LIMITED -> 1.0 from active post-event GovernanceManager profiles."""
    return {
        aid: (0.0 if env.governance_manager.profiles[aid].permission.name == "FULL" else 1.0)
        for aid in agent_ids
    }


def _select_action(
    algo: Any,
    algo_name: str,
    obs: Dict[str, np.ndarray],
    pos: Dict[str, np.ndarray],
    env: GovernanceSpreadEnv,
    agent_ids: List[str],
    deterministic: bool,
):
    if algo_name in ("MAPPO",):
        actions, lps, vals, ent = algo.act(obs, deterministic=deterministic)
        return actions, lps, vals, None, ent, obs, None, None, None
    elif algo_name == "GNN-MARL":
        actions, lps, vals, ent = algo.act(obs, pos, deterministic=deterministic)
        return actions, lps, vals, None, ent, obs, None, None, None
    elif algo_name == "MAPPO-Gov":
        gov_feats = {aid: env.get_agent_governance_state(aid) for aid in agent_ids}
        stored_obs = algo._prepare_augmented_obs(obs, gov_feats)
        actions, lps, vals, ent = algo.act(obs, gov_features=gov_feats, deterministic=deterministic)
        return actions, lps, vals, None, ent, stored_obs, None, None, None
    elif algo_name == "GGRL":
        gov_f, gov_e, gov_w = build_governance_graph(env.governance_manager, device=algo.device)
        actions, lps, vals, ent = algo.act(obs, pos, deterministic=deterministic, gov_manager=env.governance_manager)
        return actions, lps, vals, None, ent, obs, gov_f, gov_e, gov_w
    elif algo_name == "MAPPO-Gov-PID-L":
        gov_feats = {aid: env.get_agent_governance_state(aid) for aid in agent_ids}
        stored_obs = algo._prepare_augmented_obs(obs, gov_feats)
        actions, lps, r_vals, c_vals, ent = algo.act(obs, gov_features=gov_feats, deterministic=deterministic)
        return actions, lps, r_vals, c_vals, ent, stored_obs, None, None, None
    elif algo_name == "GNN-Gov-PID-L":
        gov_feats = {aid: env.get_agent_governance_state(aid) for aid in agent_ids}
        stored_obs = algo._prepare_augmented_obs(obs, gov_feats)
        actions, lps, r_vals, c_vals, ent = algo.act(obs, pos, gov_features=gov_feats, deterministic=deterministic)
        return actions, lps, r_vals, c_vals, ent, stored_obs, None, None, None
    else:  # DGC_ALGOS
        gov_f, gov_e, gov_w = build_governance_graph(env.governance_manager, device=algo.device)
        actions, lps, r_vals, c_vals, ent = algo.act(
            obs, pos, gov_f, gov_e, gov_w, deterministic=deterministic, compute_values=True
        )
        return actions, lps, r_vals, c_vals, ent, obs, gov_f, gov_e, gov_w


def save_dgc_checkpoint(
    algo: Any,
    algo_name: str,
    path: str,
    seed: int,
    timesteps_done: int,
    episode: int,
    best_val_score: float,
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    modules: Dict[str, Any] = {}
    for attr in [
        "obs_encoder", "shared_obs_encoder", "interaction_gnn", "governance_gnn",
        "gov_encoder", "fusion", "actors", "shared_actor", "critic",
        "reward_critic", "cost_critic",
    ]:
        mod = getattr(algo, attr, None)
        if mod is not None and hasattr(mod, "state_dict"):
            modules[attr] = mod.state_dict()

    opts: Dict[str, Any] = {}
    for opt_name in ["actor_optimizer", "critic_optimizer", "reward_critic_optimizer", "cost_critic_optimizer"]:
        opt = getattr(algo, opt_name, None)
        if opt is not None:
            opts[opt_name] = opt.state_dict()

    payload = {
        "algo_name": algo_name,
        "seed": seed,
        "timesteps_done": timesteps_done,
        "episode": episode,
        "best_val_score": float(best_val_score),
        "modules": modules,
        "optimizers": opts,
        "pid_state": algo.pid_controller.state_dict() if hasattr(algo, "pid_controller") else None,
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
    }
    torch.save(payload, path)


def load_dgc_checkpoint(algo: Any, path: str, restore_rng: bool = True) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=algo.device, weights_only=False)
    for attr, sd in ckpt["modules"].items():
        mod = getattr(algo, attr, None)
        if mod is not None:
            mod.load_state_dict(sd)
    for opt_name, sd in ckpt["optimizers"].items():
        opt = getattr(algo, opt_name, None)
        if opt is not None:
            opt.load_state_dict(sd)
    if ckpt.get("pid_state") is not None and hasattr(algo, "pid_controller"):
        algo.pid_controller.load_state_dict(ckpt["pid_state"])
    if restore_rng:
        random.setstate(ckpt["rng_python"])
        np.random.set_state(ckpt["rng_numpy"])
        torch.set_rng_state(ckpt["rng_torch"])
    return ckpt


def evaluate_deterministic(
    algo: Any,
    algo_name: str,
    eval_seeds: List[int],
    num_agents: int = 5,
    max_cycles: int = 25,
    lambda_penalty: float = 1.0,
) -> Dict[str, float]:
    env = GovernanceSpreadEnv(num_agents=num_agents, num_landmarks=num_agents, max_cycles=max_cycles)
    evaluator = ExtendedGovernanceEvaluator(num_agents=num_agents)
    agent_ids = env.possible_agents
    ep_rows: List[Dict[str, float]] = []

    for s in eval_seeds:
        evaluator.reset_episode()
        obs, _ = env.reset(seed=s)
        ep_train_ret = 0.0
        for step in range(max_cycles):
            pos = env.extract_agent_positions()
            actions, _, _, _, _, _, _, _, _ = _select_action(
                algo, algo_name, obs, pos, env, agent_ids, deterministic=True
            )
            next_obs, rewards, _, _, infos = env.step(actions)
            step_pos = env.extract_agent_positions()
            gov_info = infos[agent_ids[0]]["governance"]
            evaluator.evaluate_step(step=step + 1, raw_rewards=rewards, positions=step_pos, gov_info=gov_info)
            ep_train_ret += sum(
                float(rewards.get(aid, 0.0)) - lambda_penalty * float(gov_info["violations"].get(aid, 0))
                for aid in agent_ids
            )
            obs = next_obs

        summary = evaluator.summarize_episode(
            landmark_positions=env.extract_landmark_positions(),
            final_positions=env.extract_agent_positions(),
        )
        row = {
            "eval_raw_return": float(summary["raw_return_total"]),
            "eval_train_return": float(ep_train_ret),
            "eval_compliance_pct": float(summary["compliance_percentage"]),
            "eval_violation_rate": float(summary["violation_rate"]),
            "eval_total_violations": float(summary["total_violations"]),
            "eval_collisions": float(summary["collision_events"]),
            "eval_compliance_initial": float(summary["compliance_initial_phase"]),
            "eval_compliance_revocation": float(summary["compliance_revocation_phase"]),
            "eval_compliance_rep_update": float(summary["compliance_rep_update_phase"]),
            "eval_compliance_restoration": float(summary["compliance_restoration_phase"]),
            "eval_adaptation_latency": float(summary["adaptation_latency_steps"]),
            "eval_revocation_window_viol": float(summary["revocation_window_violation_count"]),
            "eval_true_recovery_steps": float(summary["true_revocation_recovery_steps"]),
            "eval_restoration_success": float(summary["restoration_success"]),
            "eval_applicable_violation_rate": float(summary["applicable_violation_rate"]),
            "eval_discounted_masked_cost": float(summary["discounted_masked_cost"]),
            "eval_landmark_coverage_rate": float(summary["landmark_coverage_rate"]),
            "eval_avg_landmark_distance": float(summary["average_landmark_distance"]),
            "eval_jains_fairness": float(summary["jains_fairness"]),
            "eval_violation_parity": float(summary["violation_parity"]),
            "eval_coverage_parity": float(summary["coverage_parity"]),
        }
        for aid in agent_ids:
            row[f"eval_{aid}_violations"] = float(summary["agent_violations"].get(aid, 0))
        ep_rows.append(row)

    env.close()

    keys = list(ep_rows[0].keys())
    agg = {k: float(np.mean([r[k] for r in ep_rows])) for k in keys}
    agg["eval_cvar_09_violation_rate"] = ExtendedGovernanceEvaluator.compute_cvar_alpha(
        [r["eval_applicable_violation_rate"] for r in ep_rows], alpha=0.9
    )
    agg["eval_n_episodes"] = float(len(ep_rows))
    return agg


def train_and_evaluate(
    algo_name: str,
    seed: int,
    total_timesteps: int,
    output_dir: str,
    eval_interval: int = 25000,
    update_every_episodes: int = 4,
    num_agents: int = 5,
    max_cycles: int = 25,
    val_seeds: Optional[List[int]] = None,
    test_seeds: Optional[List[int]] = None,
    lambda_penalty: float = 1.0,
    target_budget: float = 0.03,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    val_s = DEFAULT_VAL_SEEDS if val_seeds is None else val_seeds
    test_s = DEFAULT_TEST_SEEDS if test_seeds is None else test_seeds

    set_global_seed(seed)
    env = GovernanceSpreadEnv(num_agents=num_agents, num_landmarks=num_agents, max_cycles=max_cycles)
    evaluator = ExtendedGovernanceEvaluator(num_agents=num_agents)
    agent_ids = env.possible_agents
    algo = build_algo(
        algo_name, env,
        lambda_penalty=lambda_penalty,
        target_budget=target_budget,
        device=torch.device("cpu"),
    )

    train_csv = os.path.join(output_dir, f"{algo_name}_seed{seed}_train.csv")
    eval_csv = os.path.join(output_dir, f"{algo_name}_seed{seed}_eval.csv")

    train_fields = [
        "Episode", "Timesteps", "Train_Raw_Return", "Train_Shaped_Return",
        "Train_Compliance_Pct", "Train_Applicable_Viol_Rate", "Train_Disc_Masked_Cost",
        "Train_True_Recovery_Steps", "Actor_Loss", "Critic_Loss", "Reward_Critic_Loss",
        "Cost_Critic_Loss", "Entropy", "Lambda_Multiplier", "Constraint_Cost_Est",
        "PID_Error", "PID_P", "PID_I", "PID_D", "PID_Integral",
        "Grad_Actor_Pre", "Grad_Actor_Post", "Grad_Shared_Pre", "Grad_Shared_Post",
        "Grad_RCritic_Pre", "Grad_RCritic_Post", "Grad_CCritic_Pre", "Grad_CCritic_Post",
    ]

    best_val_score = -1e18
    best_ckpt = os.path.join(ckpt_dir, f"{algo_name}_seed{seed}_best.pt")
    final_ckpt = os.path.join(ckpt_dir, f"{algo_name}_seed{seed}_final.pt")

    timesteps_done = 0
    episode = 0
    next_eval_ts = eval_interval
    eval_rows: List[Dict[str, Any]] = []
    t0 = time.time()

    with open(train_csv, "w", newline="") as tf:
        tw = csv.DictWriter(tf, fieldnames=train_fields)
        tw.writeheader()

        while timesteps_done < total_timesteps:
            episode += 1
            evaluator.reset_episode()
            obs, _ = env.reset(seed=seed * 100000 + episode)
            ep_shaped = 0.0

            for step in range(max_cycles):
                pos = env.extract_agent_positions()
                pre_masks = _get_applicable_masks(env, agent_ids)
                actions, lps, r_vals, c_vals, _, stored_obs, gov_f, gov_e, gov_w = _select_action(
                    algo, algo_name, obs, pos, env, agent_ids, deterministic=False
                )
                next_obs, raw_rewards, _, _, infos = env.step(actions)
                step_pos = env.extract_agent_positions()
                gov_info = infos[agent_ids[0]]["governance"]
                viols = gov_info["violations"]

                # Post-event mask matches GovernanceManager violation check exactly
                post_masks = _get_applicable_masks(env, agent_ids)
                masked_costs = {
                    aid: float(post_masks[aid] * float(viols.get(aid, 0)))
                    for aid in agent_ids
                }

                if algo_name in PIDL_ALGOS:
                    # PID-L models optimize raw R_env; cost enters strictly via lambda * A^C
                    train_rewards = {aid: float(raw_rewards.get(aid, 0.0)) for aid in agent_ids}
                else:
                    train_rewards = {
                        aid: float(raw_rewards.get(aid, 0.0)) - lambda_penalty * float(viols.get(aid, 0))
                        for aid in agent_ids
                    }

                ep_shaped += sum(train_rewards.values())
                done = (step == max_cycles - 1)

                algo.buffer.insert(
                    stored_obs, pos, actions, lps,
                    raw_rewards, train_rewards,
                    r_vals, done,
                    costs=masked_costs,
                    cost_values=c_vals,
                    gov_node_feats=gov_f,
                    gov_edge_index=gov_e,
                    gov_edge_weight=gov_w,
                    applicable_masks=post_masks,
                )
                evaluator.evaluate_step(step=step + 1, raw_rewards=raw_rewards, positions=step_pos, gov_info=gov_info)
                obs = next_obs
                timesteps_done += 1

            upd: Dict[str, float] = {}
            if episode % update_every_episodes == 0 or timesteps_done >= total_timesteps:
                upd = algo.update() or {}

            summary = evaluator.summarize_episode(
                landmark_positions=env.extract_landmark_positions(),
                final_positions=env.extract_agent_positions(),
            )

            tw.writerow({
                "Episode": episode,
                "Timesteps": timesteps_done,
                "Train_Raw_Return": float(summary["raw_return_total"]),
                "Train_Shaped_Return": float(ep_shaped),
                "Train_Compliance_Pct": float(summary["compliance_percentage"]),
                "Train_Applicable_Viol_Rate": float(summary["applicable_violation_rate"]),
                "Train_Disc_Masked_Cost": float(summary["discounted_masked_cost"]),
                "Train_True_Recovery_Steps": int(summary["true_revocation_recovery_steps"]),
                "Actor_Loss": upd.get("actor_loss", float("nan")),
                "Critic_Loss": upd.get("critic_loss", float("nan")),
                "Reward_Critic_Loss": upd.get("reward_critic_loss", upd.get("critic_loss", float("nan"))),
                "Cost_Critic_Loss": upd.get("cost_critic_loss", float("nan")),
                "Entropy": upd.get("entropy", float("nan")),
                "Lambda_Multiplier": upd.get("lagrange_multiplier", float("nan")),
                "Constraint_Cost_Est": upd.get("constraint_cost_est", float("nan")),
                "PID_Error": upd.get("pid_error", float("nan")),
                "PID_P": upd.get("pid_p_term", float("nan")),
                "PID_I": upd.get("pid_i_term", float("nan")),
                "PID_D": upd.get("pid_d_term", float("nan")),
                "PID_Integral": upd.get("pid_integral_state", float("nan")),
                "Grad_Actor_Pre": upd.get("grad_norm_actor_pre", float("nan")),
                "Grad_Actor_Post": upd.get("grad_norm_actor_post", float("nan")),
                "Grad_Shared_Pre": upd.get("grad_norm_shared_pre", float("nan")),
                "Grad_Shared_Post": upd.get("grad_norm_shared_post", float("nan")),
                "Grad_RCritic_Pre": upd.get("grad_norm_reward_critic_pre", upd.get("grad_norm_critic_pre", float("nan"))),
                "Grad_RCritic_Post": upd.get("grad_norm_reward_critic_post", upd.get("grad_norm_critic_post", float("nan"))),
                "Grad_CCritic_Pre": upd.get("grad_norm_cost_critic_pre", float("nan")),
                "Grad_CCritic_Post": upd.get("grad_norm_cost_critic_post", float("nan")),
            })

            if timesteps_done >= next_eval_ts or timesteps_done >= total_timesteps:
                val_agg = evaluate_deterministic(algo, algo_name, val_s, num_agents, max_cycles, lambda_penalty)
                val_score = val_agg["eval_train_return"]
                val_row = {"Timesteps": timesteps_done, "Episode": episode, "Val_Score": val_score, **val_agg}
                eval_rows.append(val_row)
                if val_score > best_val_score:
                    best_val_score = val_score
                    save_dgc_checkpoint(algo, algo_name, best_ckpt, seed, timesteps_done, episode, best_val_score)
                next_eval_ts += eval_interval

    save_dgc_checkpoint(algo, algo_name, final_ckpt, seed, timesteps_done, episode, best_val_score)
    env.close()

    if eval_rows:
        with open(eval_csv, "w", newline="") as ef:
            ew = csv.DictWriter(ef, fieldnames=list(eval_rows[0].keys()))
            ew.writeheader()
            ew.writerows(eval_rows)

    # Final held-out test evaluation (both final and best_val checkpoints)
    final_test = evaluate_deterministic(algo, algo_name, test_s, num_agents, max_cycles, lambda_penalty)
    final_test.update({"Algorithm": algo_name, "Seed": seed, "Checkpoint_Type": "final", "Budget_Timesteps": total_timesteps})

    load_dgc_checkpoint(algo, best_ckpt, restore_rng=False)
    best_test = evaluate_deterministic(algo, algo_name, test_s, num_agents, max_cycles, lambda_penalty)
    best_test.update({"Algorithm": algo_name, "Seed": seed, "Checkpoint_Type": "best_val", "Budget_Timesteps": total_timesteps})

    elapsed = time.time() - t0
    final_test["Elapsed_Seconds"] = elapsed
    best_test["Elapsed_Seconds"] = elapsed

    # Save per-run JSON summary for safe parallel aggregation / resume
    meta_path = os.path.join(output_dir, f"{algo_name}_seed{seed}_summary.json")
    with open(meta_path, "w") as mf:
        json.dump({
            "algo": algo_name,
            "seed": seed,
            "timesteps": total_timesteps,
            "elapsed_seconds": elapsed,
            "best_val_score": float(best_val_score),
            "final_test": final_test,
            "best_test": best_test,
        }, mf, indent=2)

    print(
        f"[DONE] {algo_name} seed={seed} ts={total_timesteps} "
        f"raw={final_test['eval_raw_return']:.2f} "
        f"app_viol={final_test['eval_applicable_violation_rate']:.4f} "
        f"comp={final_test['eval_compliance_pct']:.1f}% "
        f"cvar90={final_test['eval_cvar_09_violation_rate']:.4f} "
        f"time={elapsed:.1f}s",
        flush=True,
    )
    return {"final_test": final_test, "best_test": best_test, "elapsed_seconds": elapsed}
