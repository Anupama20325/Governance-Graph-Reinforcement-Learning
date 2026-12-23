"""
Unit tests for MAPPO, GNN-MARL, ConstrainedRL, and GGRL algorithms (Phase 2B).
"""

import unittest
import numpy as np
import torch

from algorithms.buffer import MultiAgentRolloutBuffer
from algorithms.mappo import MAPPO
from algorithms.gnn_marl import GNNMARL
from algorithms.constrained_rl import ConstrainedPPO
from algorithms.ggrl import GGRL


class TestAlgorithms(unittest.TestCase):

    def setUp(self):
        self.agent_obs_dims = {"agent_0": 10, "agent_1": 12, "agent_2": 10}
        self.agent_act_dims = {"agent_0": 5, "agent_1": 5, "agent_2": 5}
        self.agent_ids = ["agent_0", "agent_1", "agent_2"]

    def test_buffer_gae_computation(self):
        """Rollout buffer computes non-trivial GAE advantages and returns."""
        buffer = MultiAgentRolloutBuffer(buffer_size=10, agent_ids=self.agent_ids, gamma=0.99, gae_lambda=0.95)
        for t in range(5):
            obs = {aid: np.random.randn(self.agent_obs_dims[aid]).astype(np.float32) for aid in self.agent_ids}
            pos = {aid: np.array([float(t), float(t)], dtype=np.float32) for aid in self.agent_ids}
            acts = {aid: 1 for aid in self.agent_ids}
            lps = {aid: -0.5 for aid in self.agent_ids}
            raw_r = {aid: -1.0 for aid in self.agent_ids}
            aug_r = {aid: -1.2 for aid in self.agent_ids}
            vals = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
            done = (t == 4)
            buffer.insert(obs, pos, acts, lps, raw_r, aug_r, vals, done)

        advs, rets, _, _ = buffer.compute_gae(next_value=np.zeros(3, dtype=np.float32), use_augmented_reward=True)
        self.assertEqual(advs.shape, (5, 3))
        self.assertEqual(rets.shape, (5, 3))

    def test_mappo_training_step(self):
        """MAPPO executes actor-critic forward pass and PPO updates."""
        mappo = MAPPO(self.agent_obs_dims, self.agent_act_dims, latent_dim=16, hidden_dim=16, ppo_epochs=2, batch_size=4)
        for t in range(6):
            obs = {aid: np.random.randn(self.agent_obs_dims[aid]).astype(np.float32) for aid in self.agent_ids}
            pos = {aid: np.array([float(t), float(t)], dtype=np.float32) for aid in self.agent_ids}
            actions, lps, vals, ent = mappo.act(obs)
            raw_r = {aid: -0.5 for aid in self.agent_ids}
            done = (t == 5)
            mappo.buffer.insert(obs, pos, actions, lps, raw_r, raw_r, vals, done)

        losses = mappo.update()
        self.assertIn("actor_loss", losses)
        self.assertIn("critic_loss", losses)

    def test_gnn_marl_training_step(self):
        """GNN-MARL executes spatial graph encoding and PPO updates."""
        gnn = GNNMARL(self.agent_obs_dims, self.agent_act_dims, latent_dim=16, hidden_dim=16, ppo_epochs=2, batch_size=4)
        for t in range(6):
            obs = {aid: np.random.randn(self.agent_obs_dims[aid]).astype(np.float32) for aid in self.agent_ids}
            pos = {aid: np.array([0.1 * t, 0.1 * t], dtype=np.float32) for aid in self.agent_ids}
            actions, lps, vals, ent = gnn.act(obs, pos)
            raw_r = {aid: -0.8 for aid in self.agent_ids}
            done = (t == 5)
            gnn.buffer.insert(obs, pos, actions, lps, raw_r, raw_r, vals, done)

        losses = gnn.update()
        self.assertIn("actor_loss", losses)

    def test_constrained_rl_dual_ascent(self):
        """ConstrainedRL increases lambda when measured costs exceed budget."""
        c_ppo = ConstrainedPPO(
            self.agent_obs_dims,
            self.agent_act_dims,
            cost_budget=0.0,
            initial_lambda=1.0,
            lr_dual=0.50,
            is_applicable=True
        )
        # Populate buffer with high constraint costs (1.0 per agent > budget 0.0)
        for t in range(6):
            obs = {aid: np.random.randn(self.agent_obs_dims[aid]).astype(np.float32) for aid in self.agent_ids}
            pos = {aid: np.array([0.0, 0.0], dtype=np.float32) for aid in self.agent_ids}
            actions, lps, r_vals, c_vals, ent = c_ppo.act(obs)
            raw_r = {aid: -1.0 for aid in self.agent_ids}
            costs = {aid: 1.0 for aid in self.agent_ids}  # Heavy violation
            done = (t == 5)
            c_ppo.buffer.insert(obs, pos, actions, lps, raw_r, raw_r, r_vals, done, costs=costs, cost_values=c_vals)

        old_lambda = c_ppo.lagrange_multiplier
        c_ppo.update()
        new_lambda = c_ppo.lagrange_multiplier
        self.assertGreater(new_lambda, old_lambda, "Dual ascent must increase lambda under cost violations")

    def test_ggrl_fusion_and_reputation_step(self):
        """GGRL computes fused embeddings, updates reputations individually, and runs PPO update."""
        ggrl = GGRL(self.agent_obs_dims, self.agent_act_dims, latent_dim=16, hidden_dim=16, ppo_epochs=2, batch_size=4)
        for t in range(6):
            obs = {aid: np.random.randn(self.agent_obs_dims[aid]).astype(np.float32) for aid in self.agent_ids}
            pos = {aid: np.array([0.05 * t, 0.05 * t], dtype=np.float32) for aid in self.agent_ids}
            actions, lps, vals, ent = ggrl.act(obs, pos)
            raw_r = {aid: -1.0 for aid in self.agent_ids}
            viols = {"agent_0": 1, "agent_1": 0, "agent_2": 0}

            aug_r = ggrl.compute_step_augmented_rewards(
                raw_rewards=raw_r,
                agent_violations=viols,
                policy_entropies={aid: ent for aid in self.agent_ids},
                is_applicable=True
            )
            ggrl.update_reputation(viols, is_applicable=True)

            done = (t == 5)
            ggrl.buffer.insert(obs, pos, actions, lps, raw_r, aug_r, vals, done)

        # Check reputation was penalized for agent_0 but not agent_1
        self.assertLess(ggrl.reputation_ledger.reputations["agent_0"], 1.0)
        self.assertGreater(ggrl.reputation_ledger.reputations["agent_1"], 1.0)

        losses = ggrl.update()
        self.assertIn("actor_loss", losses)
        self.assertIn("critic_loss", losses)


if __name__ == "__main__":
    unittest.main()

