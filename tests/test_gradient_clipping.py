"""
Targeted regression tests for separated gradient clipping and value_loss_coef
across all six Option B model configurations.
"""

import math
import unittest
import numpy as np
import torch
import torch.nn as nn

from algorithms.grad_utils import clip_separated_grad_norms
from environments.governance_spread import GovernanceSpreadEnv
from governance.governance_graph import build_governance_graph
from experiments.remediated_trainer import SUPPORTED_ALGOS, build_algorithm, set_seed


class TestSeparatedGradientClipping(unittest.TestCase):

    def setUp(self):
        self.env = GovernanceSpreadEnv(num_agents=5, num_landmarks=5, max_cycles=25, seed=42)
        self.agent_ids = self.env.possible_agents
        self.obs_dims = {aid: self.env.observation_space(aid).shape[0] for aid in self.agent_ids}
        self.act_dims = {aid: int(self.env.action_space(aid).n) for aid in self.agent_ids}

    def tearDown(self):
        self.env.close()

    def test_overlap_detection_raises(self):
        layer = nn.Linear(4, 4)
        with self.assertRaises(ValueError):
            clip_separated_grad_norms(layer.parameters(), layer.parameters(), [], 0.5)

    def test_disjoint_coverage_and_post_clip_bounds_all_6_models(self):
        for name in SUPPORTED_ALGOS:
            set_seed(42)
            algo = build_algorithm(name, self.obs_dims, self.act_dims, self.env, lambda_penalty=1.0, use_common_reward=True)
            self.assertAlmostEqual(algo.value_loss_coef, 0.5, places=6, msg=f"{name} missing value_loss_coef=0.5")

            # Verify exact disjoint union == all optimizer parameters
            actor_ids = {id(p) for p in algo.actors.parameters()}
            critic_ids = {id(p) for p in algo.critic.parameters()}
            shared_mods = [
                m for m in ("obs_encoder", "interaction_gnn", "gov_encoder", "governance_gnn", "fusion")
                if hasattr(algo, m)
            ]
            shared_ids = {id(p) for m in shared_mods for p in getattr(algo, m).parameters()}
            self.assertEqual(len(actor_ids & shared_ids), 0)
            self.assertEqual(len(actor_ids & critic_ids), 0)
            self.assertEqual(len(shared_ids & critic_ids), 0)

            opt_ids = (
                {id(p) for g in algo.actor_optimizer.param_groups for p in g["params"]}
                | {id(p) for g in algo.critic_optimizer.param_groups for p in g["params"]}
            )
            self.assertEqual(actor_ids | shared_ids | critic_ids, opt_ids, f"{name} parameter coverage mismatch")

            obs, _ = self.env.reset(seed=42)
            pos = self.env.extract_agent_positions()
            gf, ge, gw = build_governance_graph(self.env.governance_manager)
            stored = (
                algo._prepare_augmented_obs(obs, {aid: self.env.get_agent_governance_state(aid) for aid in self.agent_ids})
                if name in ("MAPPO-Gov", "GNN-Gov")
                else obs
            )
            algo.buffer.insert(
                stored, pos, {aid: 0 for aid in self.agent_ids}, {aid: -1.6 for aid in self.agent_ids},
                {aid: -20.0 for aid in self.agent_ids}, {aid: -20.0 for aid in self.agent_ids},
                np.zeros(5, dtype=np.float32), done=True,
                gov_node_feats=gf if "GGRL" in name else None,
                gov_edge_index=ge if "GGRL" in name else None,
                gov_edge_weight=gw if "GGRL" in name else None,
            )
            losses = algo.update()
            for grp in ("actor", "shared", "critic"):
                pre = losses[f"grad_norm_{grp}_pre"]
                post = losses[f"grad_norm_{grp}_post"]
                self.assertTrue(math.isfinite(pre) and math.isfinite(post), f"{name} non-finite {grp} norm")
                self.assertGreater(pre, 0.0, f"{name} zero pre-clip {grp} norm")
                self.assertLessEqual(post, algo.max_grad_norm + 1e-5, f"{name} {grp} post-clip exceeded max_grad_norm")

    def test_actor_post_clip_independent_of_critic_scale(self):
        """Actor-head post-clip gradient must NOT change when critic_loss is scaled."""
        a = nn.Linear(4, 2)
        s = nn.Linear(4, 4)
        c = nn.Linear(4, 1)
        x = torch.randn(3, 4)

        def run_once(scale):
            a.zero_grad(); s.zero_grad(); c.zero_grad()
            h = torch.relu(s(x))
            actor_loss = a(h).sum()
            critic_loss = scale * (c(h) ** 2).mean()
            actor_loss.backward(retain_graph=True)
            critic_loss.backward()
            norms = clip_separated_grad_norms(a.parameters(), s.parameters(), c.parameters(), 0.5)
            return norms, a.weight.grad.clone()

        n1, g1 = run_once(1.0)
        n2, g2 = run_once(1000.0)
        self.assertTrue(torch.allclose(g1, g2, atol=1e-6))
        self.assertAlmostEqual(n1["grad_norm_actor_post"], n2["grad_norm_actor_post"], places=6)
        self.assertGreater(n2["grad_norm_shared_pre"], n1["grad_norm_shared_pre"])

    def test_value_loss_coef_scales_critic_gradient(self):
        """Verify value_loss_coef actually scales critic loss and gradients."""
        set_seed(42)
        algo_half = build_algorithm("GGRL-NoBlockchain", self.obs_dims, self.act_dims, self.env)
        algo_half.value_loss_coef = 0.5
        set_seed(42)
        algo_one = build_algorithm("GGRL-NoBlockchain", self.obs_dims, self.act_dims, self.env)
        algo_one.value_loss_coef = 1.0

        obs, _ = self.env.reset(seed=42)
        pos = self.env.extract_agent_positions()
        gf, ge, gw = build_governance_graph(self.env.governance_manager)
        for algo in (algo_half, algo_one):
            algo.buffer.insert(
                obs, pos, {aid: 0 for aid in self.agent_ids}, {aid: -1.6 for aid in self.agent_ids},
                {aid: -10.0 for aid in self.agent_ids}, {aid: -10.0 for aid in self.agent_ids},
                np.zeros(5, dtype=np.float32), done=True,
                gov_node_feats=gf, gov_edge_index=ge, gov_edge_weight=gw,
            )
        l_half = algo_half.update()
        l_one = algo_one.update()
        self.assertAlmostEqual(l_half["critic_loss"] * 2.0, l_one["critic_loss"], places=3)
        self.assertAlmostEqual(l_half["grad_norm_critic_pre"] * 2.0, l_one["grad_norm_critic_pre"], places=2)


if __name__ == "__main__":
    unittest.main()
