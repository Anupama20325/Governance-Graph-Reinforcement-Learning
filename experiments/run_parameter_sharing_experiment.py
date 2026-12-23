"""
Controlled Parameter Sharing Experiment (Task 4).

Compares three encoder/actor parameter configurations on GovernanceSpreadEnv:
A. Independent: Separate ObservationEncoder & DecentralizedActor per agent.
B. Shared + Agent ID: SharedObservationEncoder & SharedDecentralizedActor with 5-D one-hot ID.
C. Shared + Agent ID + Permission: SharedObservationEncoder & SharedDecentralizedActor with
   5-D one-hot ID + 4-D governance state vector.

All three preserve CentralizedCritic over concatenated agent embeddings and use identical
common training reward (R_train = R_env - lambda_v * violation) and held-out deterministic test.
"""

import os
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from environments.governance_spread import GovernanceSpreadEnv
from governance.governance_evaluator_extended import ExtendedGovernanceEvaluator
from models.actor_critic import ObservationEncoder, DecentralizedActor, CentralizedCritic
from models.shared_actor_critic import SharedObservationEncoder, SharedDecentralizedActor
from algorithms.buffer import MultiAgentRolloutBuffer
from experiments.remediated_trainer import set_seed, VAL_SEEDS, TEST_SEEDS


class ConfigurableMAPPO:
    """MAPPO supporting Independent (A), Shared+ID (B), and Shared+ID+Gov (C)."""

    def __init__(
        self,
        agent_obs_dims: dict,
        agent_act_dims: dict,
        mode: str = "A_independent",
        latent_dim: int = 64,
        hidden_dim: int = 64,
        lambda_penalty: float = 1.0,
        lr_actor: float = 5e-4,
        lr_critic: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_param: float = 0.2,
        ppo_epochs: int = 4,
        batch_size: int = 32,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
    ):
        self.agent_ids = sorted(list(agent_obs_dims.keys()))
        self.num_agents = len(self.agent_ids)
        self.id_to_idx = {aid: i for i, aid in enumerate(self.agent_ids)}
        self.mode = mode
        self.lambda_penalty = lambda_penalty
        self.clip_param = clip_param
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.device = torch.device("cpu")

        base_dim = agent_obs_dims[self.agent_ids[0]]
        act_dim = agent_act_dims[self.agent_ids[0]]

        if mode == "A_independent":
            self.obs_encoder = ObservationEncoder(agent_obs_dims, latent_dim=latent_dim)
            self.actors = nn.ModuleDict({
                aid: DecentralizedActor(in_dim=latent_dim, act_dim=act_dim, hidden_dim=hidden_dim)
                for aid in self.agent_ids
            })
            self.shared = False
        elif mode == "B_shared_id":
            in_dim = base_dim + self.num_agents
            self.obs_encoder = SharedObservationEncoder(in_dim=in_dim, latent_dim=latent_dim)
            self.actor = SharedDecentralizedActor(in_dim=latent_dim, act_dim=act_dim, hidden_dim=hidden_dim)
            self.shared = True
        elif mode == "C_shared_id_perm":
            in_dim = base_dim + self.num_agents + 4
            self.obs_encoder = SharedObservationEncoder(in_dim=in_dim, latent_dim=latent_dim)
            self.actor = SharedDecentralizedActor(in_dim=latent_dim, act_dim=act_dim, hidden_dim=hidden_dim)
            self.shared = True
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.critic = CentralizedCritic(total_in_dim=self.num_agents * latent_dim, num_agents=self.num_agents, hidden_dim=128)

        actor_modules = [self.obs_encoder, self.actor] if self.shared else [self.obs_encoder, self.actors]
        actor_params = [p for m in actor_modules for p in m.parameters()]
        self.actor_optimizer = optim.Adam(actor_params, lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.buffer = MultiAgentRolloutBuffer(128, self.agent_ids, gamma=gamma, gae_lambda=gae_lambda, device=self.device)

    def count_parameters(self) -> int:
        actor_p = sum(p.numel() for p in self.obs_encoder.parameters())
        if self.shared:
            actor_p += sum(p.numel() for p in self.actor.parameters())
        else:
            actor_p += sum(p.numel() for p in self.actors.parameters())
        critic_p = sum(p.numel() for p in self.critic.parameters())
        return actor_p + critic_p

    def prepare_obs(self, obs_dict: dict, gov_feats: dict) -> dict:
        if self.mode == "A_independent":
            return obs_dict
        out = {}
        for aid in self.agent_ids:
            one_hot = np.zeros(self.num_agents, dtype=np.float32)
            one_hot[self.id_to_idx[aid]] = 1.0
            base = np.asarray(obs_dict[aid], dtype=np.float32)
            if self.mode == "B_shared_id":
                out[aid] = np.concatenate([base, one_hot], axis=-1)
            else:
                g = np.asarray(gov_feats[aid], dtype=np.float32)
                out[aid] = np.concatenate([base, one_hot, g], axis=-1)
        return out

    def act(self, obs_dict: dict, gov_feats: dict, deterministic: bool = False):
        p_obs = self.prepare_obs(obs_dict, gov_feats)
        obs_t = {k: torch.tensor(v, dtype=torch.float32) for k, v in p_obs.items()}
        with torch.no_grad():
            latents = self.obs_encoder(obs_t)
            values = self.critic(latents.view(-1)).cpu().numpy()
            actions, lps, ents = {}, {}, []
            for i, aid in enumerate(self.agent_ids):
                head = self.actor if self.shared else self.actors[aid]
                a, lp, e = head.get_action(latents[i], deterministic=deterministic)
                actions[aid] = int(a.item())
                lps[aid] = float(lp.item())
                ents.append(float(e.item()))
        return actions, lps, values, float(np.mean(ents)), p_obs

    def update(self):
        if len(self.buffer.dones_storage) == 0:
            return {}
        last_obs = self.buffer.obs_storage[-1]
        with torch.no_grad():
            last_t = {k: torch.tensor(v, dtype=torch.float32) for k, v in last_obs.items()}
            next_val = self.critic(self.obs_encoder(last_t).view(-1)).cpu().numpy()

        advs, rets, _, _ = self.buffer.compute_gae(next_val, use_augmented_reward=True)
        norm_advs = (advs - np.mean(advs)) / (np.std(advs) + 1e-8)

        for _ in range(self.ppo_epochs):
            for b in self.buffer.get_batches(norm_advs, rets, batch_size=self.batch_size):
                B = len(b["obs"])
                pol_losses, ents, val_preds = [], [], []
                for idx in range(B):
                    st = {k: torch.tensor(v, dtype=torch.float32) for k, v in b["obs"][idx].items()}
                    lats = self.obs_encoder(st)
                    val_preds.append(self.critic(lats.view(-1)))
                    for i, aid in enumerate(self.agent_ids):
                        head = self.actor if self.shared else self.actors[aid]
                        act_t = torch.tensor(b["actions"][idx][aid], dtype=torch.long)
                        old_lp = torch.tensor(b["old_log_probs"][idx][aid], dtype=torch.float32)
                        lp, ent = head.evaluate_action(lats[i], act_t)
                        ratio = torch.exp(lp - old_lp)
                        adv_i = b["advantages"][idx, i]
                        pol_losses.append(-torch.min(ratio * adv_i, torch.clamp(ratio, 0.8, 1.2) * adv_i))
                        ents.append(ent)

                c_loss = nn.functional.mse_loss(torch.stack(val_preds, dim=0), b["returns"])
                t_loss = torch.stack(pol_losses).mean() - self.entropy_coef * torch.stack(ents).mean()

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                t_loss.backward(retain_graph=True)
                c_loss.backward()
                self.actor_optimizer.step()
                self.critic_optimizer.step()
        self.buffer.clear()


def run_parameter_sharing_experiment(episodes: int = 1000, seeds=(42, 123, 2026)):
    out_dir = "results_phase1_remediation/parameter_sharing"
    os.makedirs(out_dir, exist_ok=True)
    modes = ["A_independent", "B_shared_id", "C_shared_id_perm"]
    rows = []

    for mode in modes:
        for seed in seeds:
            set_seed(seed)
            env = GovernanceSpreadEnv(num_agents=5, num_landmarks=5, max_cycles=25, seed=seed)
            agent_ids = env.possible_agents
            obs_dims = {aid: env.observation_space(aid).shape[0] for aid in agent_ids}
            act_dims = {aid: env.action_space(aid).n for aid in agent_ids}

            algo = ConfigurableMAPPO(obs_dims, act_dims, mode=mode)
            n_params = algo.count_parameters()
            t0 = time.time()

            for ep in range(episodes):
                obs, _ = env.reset(seed=seed * 10000 + ep)
                for step in range(25):
                    gf = {aid: env.get_agent_governance_state(aid) for aid in agent_ids}
                    acts, lps, vals, _, stored_obs = algo.act(obs, gf, deterministic=False)
                    next_obs, rewards, _, _, infos = env.step(acts)
                    gov_info = infos[agent_ids[0]]["governance"]
                    aug_r = {aid: float(rewards[aid]) - 1.0 * float(gov_info["violations"][aid]) for aid in agent_ids}
                    algo.buffer.insert(stored_obs, env.extract_agent_positions(), acts, lps, rewards, aug_r, vals, (step == 24))
                    obs = next_obs
                if (ep + 1) % 4 == 0:
                    algo.update()

            elapsed = time.time() - t0
            # Held-out deterministic test evaluation
            evaluator = ExtendedGovernanceEvaluator(num_agents=5)
            test_rets, test_comps = [], []
            for ts in TEST_SEEDS:
                evaluator.reset_episode()
                obs, _ = env.reset(seed=ts)
                for step in range(25):
                    gf = {aid: env.get_agent_governance_state(aid) for aid in agent_ids}
                    acts, _, _, _, _ = algo.act(obs, gf, deterministic=True)
                    obs, rewards, _, _, infos = env.step(acts)
                    evaluator.evaluate_step(step + 1, rewards, env.extract_agent_positions(), infos[agent_ids[0]]["governance"])
                summ = evaluator.summarize_episode(env.extract_landmark_positions(), env.extract_agent_positions())
                test_rets.append(summ["raw_return_total"])
                test_comps.append(summ["compliance_percentage"])
            env.close()

            rows.append({
                "Mode": mode,
                "Seed": seed,
                "Total_Parameters": n_params,
                "Train_Seconds": round(elapsed, 2),
                "Test_Raw_Return": float(np.mean(test_rets)),
                "Test_Compliance_Pct": float(np.mean(test_comps)),
            })
            print(f"[{mode} | Seed {seed}] Params={n_params}, Time={elapsed:.1f}s, TestRet={np.mean(test_rets):.2f}, TestComp={np.mean(test_comps):.1f}%")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "parameter_sharing_results.csv"), index=False)
    print("\nSummary across seeds:")
    print(df.groupby("Mode").agg({"Total_Parameters": "first", "Train_Seconds": "mean", "Test_Raw_Return": ["mean", "std"], "Test_Compliance_Pct": ["mean", "std"]}))


if __name__ == "__main__":
    run_parameter_sharing_experiment()
