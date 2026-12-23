"""
Regression Tests for Phase 1 Critical Implementation Corrections:
1. Temporal governance graph storage & rollout/update representation parity.
2. Common reward accounting across MAPPO-Gov, GNN-Gov, and GGRL.
3. Optimizer parameter coverage, gradient clipping, and gradient-norm logging.
4. Blockchain ablation (enabled vs. disabled genuinely executes different operations).
"""

import unittest
import numpy as np
import torch

from environments.governance_spread import GovernanceSpreadEnv
from governance.governance_graph import build_governance_graph
from algorithms.ggrl import GGRL
from algorithms.mappo_gov import MAPPOGov
from algorithms.gnn_gov import GNNGov
from blockchain.client.reputation_client import BlockchainReputationClient


class TestPhase1Remediation(unittest.TestCase):

    def setUp(self):
        self.env = GovernanceSpreadEnv(num_agents=5, num_landmarks=5, max_cycles=25, seed=42)
        self.agent_ids = self.env.possible_agents
        self.obs_dims = {aid: self.env.observation_space(aid).shape[0] for aid in self.agent_ids}
        self.act_dims = {aid: self.env.action_space(aid).n for aid in self.agent_ids}

    def tearDown(self):
        self.env.close()

    def test_temporal_governance_graph_storage_and_parity(self):
        """Task 1: Pre-revocation and post-revocation governance graphs are stored independently
        and reconstructed identically during PPO update."""
        ggrl = GGRL(self.obs_dims, self.act_dims, latent_dim=32, hidden_dim=32, batch_size=2)
        ggrl.governance_manager = self.env.governance_manager

        obs, _ = self.env.reset(seed=42)

        # Advance to step 5 (pre-revocation: agent_1 is FULL)
        for s in range(1, 6):
            actions = {aid: 0 for aid in self.agent_ids}
            obs, rewards, _, _, _ = self.env.step(actions)
            pos = self.env.extract_agent_positions()

        gov_feats_5, gov_edges_5, gov_weights_5 = build_governance_graph(self.env.governance_manager)
        with torch.no_grad():
            h_f_rollout_5, _ = ggrl._encode_and_fuse(obs, pos, gov_manager=self.env.governance_manager)

        ggrl.buffer.insert(
            obs_dict=obs, positions=pos, actions={aid: 0 for aid in self.agent_ids},
            log_probs={aid: -1.6 for aid in self.agent_ids},
            raw_rewards=rewards, aug_rewards=rewards, values=np.zeros(5, dtype=np.float32),
            done=False,
            gov_node_feats=gov_feats_5, gov_edge_index=gov_edges_5, gov_edge_weight=gov_weights_5
        )

        # Advance to step 10 (post-revocation: agent_1 is RESTRICTED)
        for s in range(6, 11):
            actions = {aid: 0 for aid in self.agent_ids}
            obs, rewards, _, _, _ = self.env.step(actions)
            pos = self.env.extract_agent_positions()

        gov_feats_10, gov_edges_10, gov_weights_10 = build_governance_graph(self.env.governance_manager)
        with torch.no_grad():
            h_f_rollout_10, _ = ggrl._encode_and_fuse(obs, pos, gov_manager=self.env.governance_manager)

        ggrl.buffer.insert(
            obs_dict=obs, positions=pos, actions={aid: 0 for aid in self.agent_ids},
            log_probs={aid: -1.6 for aid in self.agent_ids},
            raw_rewards=rewards, aug_rewards=rewards, values=np.zeros(5, dtype=np.float32),
            done=True,
            gov_node_feats=gov_feats_10, gov_edge_index=gov_edges_10, gov_edge_weight=gov_weights_10
        )

        # Advance env to step 21 (restoration) so live governance_manager differs from both step 5 and 10
        for s in range(11, 22):
            obs, _, _, _, _ = self.env.step({aid: 0 for aid in self.agent_ids})

        # Verify buffer retained distinct pre- and post-revocation node features
        stored_5 = ggrl.buffer.gov_node_feats_storage[0]
        stored_10 = ggrl.buffer.gov_node_feats_storage[1]
        self.assertAlmostEqual(stored_5[1, 1], 1.0, places=5)   # agent_1 FULL (2/2 = 1.0)
        self.assertAlmostEqual(stored_10[1, 1], 0.5, places=5)  # agent_1 RESTRICTED (1/2 = 0.5)

        # Verify _encode_and_fuse using stored tensors matches rollout h_f bit-for-bit
        # even though live governance_manager is now at step 21!
        with torch.no_grad():
            h_f_update_5, _ = ggrl._encode_and_fuse(
                ggrl.buffer.obs_storage[0], ggrl.buffer.pos_storage[0],
                gov_manager=self.env.governance_manager,
                gov_node_feats=stored_5,
                gov_edges=ggrl.buffer.gov_edge_index_storage[0],
                gov_weights=ggrl.buffer.gov_edge_weight_storage[0]
            )
            h_f_update_10, _ = ggrl._encode_and_fuse(
                ggrl.buffer.obs_storage[1], ggrl.buffer.pos_storage[1],
                gov_manager=self.env.governance_manager,
                gov_node_feats=stored_10,
                gov_edges=ggrl.buffer.gov_edge_index_storage[1],
                gov_weights=ggrl.buffer.gov_edge_weight_storage[1]
            )

        self.assertTrue(torch.allclose(h_f_rollout_5, h_f_update_5, atol=1e-6))
        self.assertTrue(torch.allclose(h_f_rollout_10, h_f_update_10, atol=1e-6))

    def test_common_reward_accounting(self):
        """Task 2: MAPPO-Gov, GNN-Gov, and GGRL produce identical common training rewards."""
        mappo_gov = MAPPOGov(self.obs_dims, self.act_dims, lambda_penalty=1.0)
        gnn_gov = GNNGov(self.obs_dims, self.act_dims, lambda_penalty=1.0)
        ggrl = GGRL(self.obs_dims, self.act_dims, lambda_penalty=1.0)

        raw = {aid: -3.5 for aid in self.agent_ids}
        viols = {"agent_0": 0, "agent_1": 1, "agent_2": 0, "agent_3": 1, "agent_4": 0}

        r_m = mappo_gov.compute_training_rewards(raw, viols)
        r_g = gnn_gov.compute_training_rewards(raw, viols)
        r_d = ggrl.compute_training_rewards(raw, viols, is_applicable=True)

        self.assertEqual(r_m, r_g)
        self.assertEqual(r_g, r_d)
        self.assertAlmostEqual(r_d["agent_1"], -4.5)
        self.assertAlmostEqual(r_d["agent_0"], -3.5)

    def test_optimizer_parameter_coverage_and_grad_norms(self):
        """Task 3: Every trainable parameter in GGRL is in an optimizer and gradient norms are logged."""
        ggrl = GGRL(self.obs_dims, self.act_dims, latent_dim=32, hidden_dim=32, batch_size=4)
        ggrl.governance_manager = self.env.governance_manager

        actor_opt_ids = {id(p) for group in ggrl.actor_optimizer.param_groups for p in group["params"]}
        critic_opt_ids = {id(p) for group in ggrl.critic_optimizer.param_groups for p in group["params"]}
        all_opt_ids = actor_opt_ids | critic_opt_ids

        for name, p in ggrl.obs_encoder.named_parameters():
            self.assertIn(id(p), all_opt_ids, f"Missing obs_encoder.{name}")
        for name, p in ggrl.interaction_gnn.named_parameters():
            self.assertIn(id(p), all_opt_ids, f"Missing interaction_gnn.{name}")
        for name, p in ggrl.gov_encoder.named_parameters():
            self.assertIn(id(p), all_opt_ids, f"Missing gov_encoder.{name}")
        for name, p in ggrl.governance_gnn.named_parameters():
            self.assertIn(id(p), all_opt_ids, f"Missing governance_gnn.{name}")
        for name, p in ggrl.fusion.named_parameters():
            self.assertIn(id(p), all_opt_ids, f"Missing fusion.{name}")
        for name, p in ggrl.actors.named_parameters():
            self.assertIn(id(p), all_opt_ids, f"Missing actors.{name}")
        for name, p in ggrl.critic.named_parameters():
            self.assertIn(id(p), all_opt_ids, f"Missing critic.{name}")

        # Run 4 steps and update to verify grad_norm_* keys are logged and > 0
        obs, _ = self.env.reset(seed=42)
        for s in range(4):
            pos = self.env.extract_agent_positions()
            gf, ge, gw = build_governance_graph(self.env.governance_manager)
            acts, lps, vals, _ = ggrl.act(obs, pos, gov_manager=self.env.governance_manager)
            obs, rewards, _, _, _ = self.env.step(acts)
            ggrl.buffer.insert(
                obs, pos, acts, lps, rewards, rewards, vals, done=(s == 3),
                gov_node_feats=gf, gov_edge_index=ge, gov_edge_weight=gw
            )

        losses = ggrl.update()
        for key in [
            "grad_norm_obs_encoder", "grad_norm_interaction_gnn",
            "grad_norm_gov_encoder", "grad_norm_governance_gnn",
            "grad_norm_fusion", "grad_norm_actors", "grad_norm_critic"
        ]:
            self.assertIn(key, losses)
            self.assertGreater(losses[key], 0.0)

    def test_blockchain_ablation_execution_difference(self):
        """Task 5: enable_blockchain=True genuinely executes signing/queueing, False executes 0."""
        ggrl_bc = GGRL(self.obs_dims, self.act_dims, latent_dim=32, hidden_dim=32)
        ggrl_bc.enable_blockchain = True
        client = BlockchainReputationClient(agents=self.agent_ids, batched_mode=True)
        ggrl_bc.attach_blockchain_client(client)

        ggrl_nobc = GGRL(self.obs_dims, self.act_dims, latent_dim=32, hidden_dim=32)
        ggrl_nobc.enable_blockchain = False
        client_nobc = BlockchainReputationClient(agents=self.agent_ids, batched_mode=True)
        ggrl_nobc.attach_blockchain_client(client_nobc)

        viols = {aid: 0 for aid in self.agent_ids}
        viols["agent_2"] = 1

        res_bc = ggrl_bc.record_governance_audit(viols, is_applicable=True)
        res_nobc = ggrl_nobc.record_governance_audit(viols, is_applicable=True)

        self.assertIsNotNone(res_bc)
        self.assertIsNone(res_nobc)
        self.assertEqual(ggrl_bc.blockchain_tx_count, 1)
        self.assertEqual(len(client._pending_txs), 1)
        self.assertEqual(ggrl_nobc.blockchain_tx_count, 0)
        self.assertEqual(len(client_nobc._pending_txs), 0)


if __name__ == "__main__":
    unittest.main()
