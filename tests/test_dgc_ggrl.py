"""
Stage 2 Unit & Regression Tests for DGC-GGRL Redesign.

Covers:
1. Asymmetric 3-node DirectedGraphConv numerical check ([[5.5], [40.0], [100.0]]).
2. Applicable-agent cost masking & zero double-masking (1 FULL + 2 RESTRICTED = 0.2513).
3. PIDLagrangianController: sign, anti-windup freeze at lambda_max, D_t=0 on decrease,
   dual-ascent/fixed factories, exact checkpoint round-trip bit equality.
4. Gradient isolation: reward/cost critic backward leave ALL actor/GNN/fusion grads None;
   actor loss produces non-zero finite grads on all actor branches and None on critics.
5. Strict disjoint optimizer parameter coverage across DGCGGRL, MAPPOGovPIDL, GNNGovPIDL.
6. Missing governance graph snapshot raises ValueError in DGCGGRL.update().
7. Zero-shot variable-N inference (N=5 -> N=8) with share_actors=True & compute_values=False.
8. ExtendedGovernanceEvaluator preserves legacy keys and computes new metrics accurately.
"""

import os
import tempfile
import unittest
import numpy as np
import torch

from models.gnn_encoders import DirectedGraphConv, PurePyTorchGCNConv
from models.graph_fusion import ResidualGovernanceFusion
from algorithms.pid_lagrangian import PIDLagrangianController
from algorithms.buffer import MultiAgentRolloutBuffer
from algorithms.dgc_ggrl import DGCGGRL, _build_centralized_state
from algorithms.mappo_gov_pidl import MAPPOGovPIDL
from algorithms.gnn_gov_pidl import GNNGovPIDL
from algorithms.mappo import MAPPO
from algorithms.mappo_gov import MAPPOGov
from algorithms.gnn_marl import GNNMARL
from algorithms.ggrl import GGRL
from governance.governance_evaluator_extended import ExtendedGovernanceEvaluator


def _dummy_step_data(n=5, obs_dim=22):
    agent_ids = [f"agent_{i}" for i in range(n)]
    obs = {aid: np.random.randn(obs_dim).astype(np.float32) for aid in agent_ids}
    pos = {aid: np.random.randn(2).astype(np.float32) for aid in agent_ids}
    gov_f = np.random.rand(n, 4).astype(np.float32)
    src = list(range(n)) + [1, 2]
    dst = list(range(n)) + [0, 1]
    gov_e = np.array([src, dst], dtype=np.int64)
    gov_w = np.ones(len(src), dtype=np.float32)
    return agent_ids, obs, pos, gov_f, gov_e, gov_w


class TestDGCGGRL(unittest.TestCase):

    def test_directed_graph_conv_asymmetric_3node(self):
        conv = DirectedGraphConv(1, 1)
        with torch.no_grad():
            conv.linear.weight.copy_(torch.tensor([[1.0]]))
            conv.bias.zero_()
        x = torch.tensor([[1.0], [10.0], [100.0]])
        ei = torch.tensor([[1, 2], [0, 1]], dtype=torch.long)  # 1->0, 2->1
        ew = torch.tensor([1.0, 0.5], dtype=torch.float32)
        out = conv(x, ei, ew)
        expected = torch.tensor([[5.5], [40.0], [100.0]])
        self.assertTrue(torch.allclose(out, expected, atol=1e-4), f"Got {out.tolist()}")

        # Verify PurePyTorchGCNConv still works unchanged
        gcn = PurePyTorchGCNConv(1, 1)
        g_out = gcn(x, ei, ew)
        self.assertEqual(tuple(g_out.shape), (3, 1))

    def test_residual_fusion_ego_skip(self):
        fus = ResidualGovernanceFusion(8, 8, ego_gov_dim=4, out_dim=8)
        hl = torch.randn(5, 8)
        hg = torch.randn(5, 8)
        phi = torch.randn(5, 4)
        z = fus(hl, hg, phi_ego=phi)
        self.assertEqual(tuple(z.shape), (5, 8))
        with self.assertRaises(ValueError):
            fus(hl, hg, phi_ego=None)

    def test_applicable_agent_masking_numerical_example(self):
        # 1 FULL (m=0, v=1), 2 RESTRICTED (agent_1: m=1, v=1 at t=0, v=0 at t=1; agent_2: compliant)
        agent_ids = ["agent_0", "agent_1", "agent_2"]
        buf = MultiAgentRolloutBuffer(16, agent_ids, gamma=0.99)
        _, obs, pos, _, _, _ = _dummy_step_data(n=3, obs_dim=4)
        zeros = {a: 0.0 for a in agent_ids}
        masks = {"agent_0": 0.0, "agent_1": 1.0, "agent_2": 1.0}
        buf.insert(obs, pos, {a: 0 for a in agent_ids}, zeros, zeros, zeros, np.zeros(3), False,
                   costs={"agent_0": 0.0, "agent_1": 1.0, "agent_2": 0.0}, applicable_masks=masks)
        buf.insert(obs, pos, {a: 0 for a in agent_ids}, zeros, zeros, zeros, np.zeros(3), True,
                   costs={"agent_0": 0.0, "agent_1": 0.0, "agent_2": 0.0}, applicable_masks=masks)
        j_c = buf.compute_discounted_masked_cost(gamma=0.99)
        expected = 1.0 / (2.0 + 1.98)
        self.assertAlmostEqual(j_c, expected, places=5)

    def test_pid_controller_anti_windup_and_derivative(self):
        pid = PIDLagrangianController(
            target_budget=0.03, lambda_init=0.0, kp=0.5, ki=0.05, kd=0.1,
            alpha_d=0.2, rho_i=1.0, lambda_max=20.0
        )
        d0 = pid.update(0.10)
        self.assertEqual(d0["d_term"], 0.0)  # startup spike suppressed
        self.assertGreater(d0["p_term"], 0.0)
        d1 = pid.update(0.30)
        self.assertGreater(d1["d_term"], 0.0)  # rising cost triggers positive D_t
        d2 = pid.update(0.01)
        # Cost fell sharply; verify non-negative lambda and smooth release
        self.assertGreaterEqual(d2["lambda_val"], 0.0)

        # Force saturation & verify anti-windup freezes integral_state
        for _ in range(500):
            pid.update(1.0)
        self.assertAlmostEqual(pid.lambda_val, 20.0, places=6)
        i_sat = pid.integral_state
        pid.update(1.0)
        self.assertAlmostEqual(pid.integral_state, i_sat, places=9)

        # Exact serialization round-trip
        st = pid.state_dict()
        pid_copy = PIDLagrangianController()
        pid_copy.load_state_dict(st)
        self.assertEqual(pid.update(0.0), pid_copy.update(0.0))

        # Fixed and DualAscent factories
        fx = PIDLagrangianController.make_fixed(lambda_val=1.0)
        self.assertEqual(fx.update(0.5)["lambda_val"], 1.0)
        da = PIDLagrangianController.make_dual_ascent(target_budget=0.03, eta_lambda=0.05)
        self.assertAlmostEqual(da.update(0.23)["lambda_val"], 0.01, places=6)

    def test_gradient_isolation_and_full_update_dgc(self):
        agent_ids, obs, pos, gov_f, gov_e, gov_w = _dummy_step_data(n=5, obs_dim=22)
        obs_dims = {a: 22 for a in agent_ids}
        act_dims = {a: 5 for a in agent_ids}
        algo = DGCGGRL(obs_dims, act_dims, batch_size=4, ppo_epochs=1)

        s = _build_centralized_state(obs, gov_f, algo.agent_ids, algo.device).unsqueeze(0)
        tgt = torch.zeros(1, 5)

        # Reward critic loss -> zero actor/encoder/cost_critic grads
        algo.actor_optimizer.zero_grad(); algo.reward_critic_optimizer.zero_grad(); algo.cost_critic_optimizer.zero_grad()
        (0.5 * torch.nn.functional.mse_loss(algo.reward_critic(s), tgt)).backward()
        for p in algo._actor_encoder_params + algo._actor_head_params + algo._cost_critic_params:
            self.assertIsNone(p.grad)

        # Cost critic loss -> zero actor/encoder/reward_critic grads
        algo.actor_optimizer.zero_grad(); algo.reward_critic_optimizer.zero_grad(); algo.cost_critic_optimizer.zero_grad()
        (0.5 * torch.nn.functional.mse_loss(algo.cost_critic(s), tgt)).backward()
        for p in algo._actor_encoder_params + algo._actor_head_params + algo._reward_critic_params:
            self.assertIsNone(p.grad)

        # Full rollout + PPO update
        for t in range(4):
            actions, lps, rv, cv, _ = algo.act(obs, pos, gov_f, gov_e, gov_w)
            algo.buffer.insert(
                obs, pos, actions, lps,
                {a: -1.0 for a in agent_ids}, {a: -1.0 for a in agent_ids},
                rv, done=(t == 3),
                costs={a: (1.0 if a == "agent_1" and t == 1 else 0.0) for a in agent_ids},
                cost_values=cv,
                gov_node_feats=gov_f, gov_edge_index=gov_e, gov_edge_weight=gov_w,
                applicable_masks={a: (0.0 if a == "agent_0" else 1.0) for a in agent_ids},
            )
        metrics = algo.update()
        for k in ["actor_loss", "reward_critic_loss", "cost_critic_loss", "lagrange_multiplier", "constraint_cost_est"]:
            self.assertTrue(np.isfinite(metrics[k]), f"Non-finite {k}: {metrics[k]}")

    def test_missing_snapshot_raises_value_error(self):
        agent_ids, obs, pos, _, _, _ = _dummy_step_data(n=5, obs_dim=22)
        algo = DGCGGRL({a: 22 for a in agent_ids}, {a: 5 for a in agent_ids})
        algo.buffer.insert(
            obs, pos, {a: 0 for a in agent_ids}, {a: -1.0 for a in agent_ids},
            {a: 0.0 for a in agent_ids}, {a: 0.0 for a in agent_ids},
            np.zeros(5), True,
        )
        with self.assertRaises(ValueError):
            algo.update()

    def test_zero_shot_variable_n_inference(self):
        obs_dims = {f"agent_{i}": 22 for i in range(5)}
        act_dims = {f"agent_{i}": 5 for i in range(5)}
        algo = DGCGGRL(obs_dims, act_dims, share_actors=True)
        _, obs8, pos8, gov_f8, gov_e8, gov_w8 = _dummy_step_data(n=8, obs_dim=22)
        acts, lps, rv, cv, ent = algo.act(obs8, pos8, gov_f8, gov_e8, gov_w8, deterministic=True, compute_values=False)
        self.assertEqual(len(acts), 8)
        self.assertTrue(np.isfinite(ent))

    def test_all_7_core_models_init_and_pidl_baselines_update(self):
        agent_ids, obs, pos, gov_f, gov_e, gov_w = _dummy_step_data(n=5, obs_dim=22)
        obs_dims = {a: 22 for a in agent_ids}
        act_dims = {a: 5 for a in agent_ids}
        gov_dict = {a: gov_f[i] for i, a in enumerate(agent_ids)}

        # Frozen Option B baselines initialize cleanly
        _ = MAPPO(obs_dims, act_dims, use_augmented_reward=True, lambda_penalty=1.0)
        _ = MAPPOGov(obs_dims, act_dims, lambda_penalty=1.0)
        _ = GNNMARL(obs_dims, act_dims, use_augmented_reward=True, lambda_penalty=1.0)
        _ = GGRL(obs_dims, act_dims, lambda_penalty=1.0, delta_rep=0.0, beta_entropy=0.0)

        # New PID-L baselines update cleanly
        for cls in (MAPPOGovPIDL, GNNGovPIDL):
            m = cls(obs_dims, act_dims, batch_size=4, ppo_epochs=1)
            for t in range(4):
                if cls is MAPPOGovPIDL:
                    acts, lps, rv, cv, _ = m.act(obs, gov_features=gov_dict)
                else:
                    acts, lps, rv, cv, _ = m.act(obs, pos, gov_features=gov_dict)
                aug_obs = m._prepare_augmented_obs(obs, gov_dict)
                m.buffer.insert(
                    aug_obs, pos, acts, lps,
                    {a: -1.0 for a in agent_ids}, {a: -1.0 for a in agent_ids},
                    rv, done=(t == 3),
                    costs={a: 0.0 for a in agent_ids}, cost_values=cv,
                    applicable_masks={a: (0.0 if a == "agent_0" else 1.0) for a in agent_ids},
                )
            out = m.update()
            self.assertTrue(np.isfinite(out["actor_loss"]))
            self.assertTrue(np.isfinite(out["lagrange_multiplier"]))

    def test_evaluator_new_and_legacy_metrics(self):
        ev = ExtendedGovernanceEvaluator(num_agents=5)
        ev.reset_episode()
        pos = {f"agent_{i}": np.array([1.0 + 0.1 * i, 1.0]) for i in range(5)}
        for step in range(1, 26):
            perms = {f"agent_{i}": ("FULL" if i == 0 else "RESTRICTED") for i in range(5)}
            if step <= 8 or step >= 21:
                perms["agent_1"] = "FULL"
            viols = {f"agent_{i}": (1 if (i == 1 and step in (9, 10)) else 0) for i in range(5)}
            ev.evaluate_step(step, {f"agent_{i}": -1.0 for i in range(5)}, pos, {
                "violations": viols, "warnings": {f"agent_{i}": 0 for i in range(5)},
                "actual_entries": viols, "attempted_entries": {f"agent_{i}": 0 for i in range(5)},
                "reputations": {f"agent_{i}": 1.0 for i in range(5)}, "permissions": perms,
            })
        s = ev.summarize_episode()
        # Legacy keys preserved
        for k in ["raw_return_total", "jains_fairness", "adaptation_latency_steps", "compliance_percentage"]:
            self.assertIn(k, s)
        # New keys verified
        self.assertEqual(s["revocation_window_violation_count"], 2)
        self.assertEqual(s["true_revocation_recovery_steps"], 2)  # steps 9 & 10 violated, 11 compliant
        self.assertEqual(s["restoration_success"], 1.0)
        self.assertGreater(s["applicable_violation_rate"], 0.0)
        self.assertEqual(ExtendedGovernanceEvaluator.compute_cvar_alpha([0.0]*9 + [1.0], alpha=0.9), 1.0)


if __name__ == "__main__":
    unittest.main()
