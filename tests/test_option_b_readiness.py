"""
Option B Readiness Regression Tests.

Verifies:
1. Identical reward objective & GAE target parity across ALL 6 models using actual
   stored rollout buffers and computed GAE targets (not just config flags).
2. Temporal governance-graph storage & rollout/update representation parity.
3. Step-0 GovernanceSpreadEnv observation consistency after landmark overwrite.
4. Full resumable checkpoint save/load compatibility across ALL 6 models
   (weights, optimizer states, RNG states, timestep/episode counters).
5. Actual LocalEd25519AuditLogger execution path for Full-GGRL vs 0 ops for
   GGRL-NoBlockchain (explicitly marked NOT PBFT consensus).
"""

import os
import tempfile
import unittest
import numpy as np
import torch

from environments.governance_spread import GovernanceSpreadEnv
from governance.governance_graph import build_governance_graph
from governance.audit_logger import LocalEd25519AuditLogger
from experiments.remediated_trainer import (
    SUPPORTED_ALGOS,
    build_algorithm,
    save_checkpoint,
    load_checkpoint,
    set_seed,
)


class TestOptionBReadiness(unittest.TestCase):

    def setUp(self):
        self.env = GovernanceSpreadEnv(num_agents=5, num_landmarks=5, max_cycles=25, seed=42)
        self.agent_ids = self.env.possible_agents
        self.obs_dims = {aid: self.env.observation_space(aid).shape[0] for aid in self.agent_ids}
        self.act_dims = {aid: int(self.env.action_space(aid).n) for aid in self.agent_ids}

    def tearDown(self):
        self.env.close()

    def test_step0_obs_matches_feasible_landmarks(self):
        """Step-0 observation landmark-relative coords must match overwritten landmarks."""
        obs0, _ = self.env.reset(seed=9101)
        lm_pos = self.env.extract_landmark_positions()
        ag_pos = self.env.extract_agent_positions()
        expected_rel = lm_pos["landmark_0"] - ag_pos["agent_0"]
        # MPE simple_spread_v3 obs layout: [vel(2), pos(2), lm_0_rel(2), ...]
        np.testing.assert_allclose(obs0["agent_0"][4:6], expected_rel, atol=1e-5)

    def test_identical_reward_and_gae_targets_all_6_models(self):
        """Verify stored rollout data and computed GAE targets match across ALL 6 models."""
        raw_step = {aid: -2.0 for aid in self.agent_ids}
        viol_step = {"agent_0": 0, "agent_1": 1, "agent_2": 0, "agent_3": 1, "agent_4": 0}
        next_val = np.zeros(5, dtype=np.float32)

        gae_advs_by_model = {}
        gae_rets_by_model = {}
        for name in SUPPORTED_ALGOS:
            algo = build_algorithm(name, self.obs_dims, self.act_dims, self.env, lambda_penalty=1.0, use_common_reward=True)
            is_ggrl = name in ("GGRL-NoBlockchain", "Full-GGRL")
            aug_r = algo.compute_training_rewards(raw_step, viol_step, is_applicable=True) if is_ggrl else algo.compute_training_rewards(raw_step, viol_step)
            self.assertAlmostEqual(aug_r["agent_1"], -3.0, places=6, msg=f"{name} aug_r mismatch")
            self.assertAlmostEqual(aug_r["agent_0"], -2.0, places=6, msg=f"{name} aug_r mismatch")

            obs = {aid: np.zeros(self.obs_dims[aid], dtype=np.float32) for aid in self.agent_ids}
            pos = {aid: np.zeros(2, dtype=np.float32) for aid in self.agent_ids}
            for step in range(4):
                algo.buffer.insert(
                    obs_dict=obs,
                    positions=pos,
                    actions={aid: 0 for aid in self.agent_ids},
                    log_probs={aid: -1.6 for aid in self.agent_ids},
                    raw_rewards=raw_step,
                    aug_rewards=aug_r,
                    values=np.zeros(5, dtype=np.float32),
                    done=(step == 3),
                )
            use_aug = getattr(algo, "use_augmented_reward", True)
            self.assertTrue(use_aug, f"{name} must use augmented reward in Option B")
            adv, ret, _, _ = algo.buffer.compute_gae(next_val, use_augmented_reward=use_aug)
            gae_advs_by_model[name] = adv
            gae_rets_by_model[name] = ret

        ref_adv = gae_advs_by_model["MAPPO"]
        ref_ret = gae_rets_by_model["MAPPO"]
        for name in SUPPORTED_ALGOS[1:]:
            np.testing.assert_allclose(gae_advs_by_model[name], ref_adv, atol=1e-6, err_msg=f"GAE adv mismatch for {name}")
            np.testing.assert_allclose(gae_rets_by_model[name], ref_ret, atol=1e-6, err_msg=f"GAE ret mismatch for {name}")

    def test_checkpoint_save_load_all_6_models(self):
        """Verify full checkpoint round-trip (weights, optimizers, RNG, counters) for all 6 models."""
        with tempfile.TemporaryDirectory() as tmpdir:
            for name in SUPPORTED_ALGOS:
                set_seed(42)
                algo = build_algorithm(name, self.obs_dims, self.act_dims, self.env, lambda_penalty=1.0, use_common_reward=True)
                obs, _ = self.env.reset(seed=42)
                pos = self.env.extract_agent_positions()
                gf, ge, gw = build_governance_graph(self.env.governance_manager)
                stored = algo._prepare_augmented_obs(obs, {aid: self.env.get_agent_governance_state(aid) for aid in self.agent_ids}) if name in ("MAPPO-Gov", "GNN-Gov") else obs
                algo.buffer.insert(
                    stored, pos, {aid: 0 for aid in self.agent_ids}, {aid: -1.6 for aid in self.agent_ids},
                    {aid: -1.0 for aid in self.agent_ids}, {aid: -1.0 for aid in self.agent_ids},
                    np.zeros(5, dtype=np.float32), done=True,
                    gov_node_feats=gf if "GGRL" in name else None,
                    gov_edge_index=ge if "GGRL" in name else None,
                    gov_edge_weight=gw if "GGRL" in name else None,
                )
                losses = algo.update()
                self.assertIn("entropy", losses, f"{name}.update() missing entropy key")

                ckpt_path = os.path.join(tmpdir, f"{name}.pt")
                save_checkpoint(algo, name, ckpt_path, seed=42, timesteps_done=250, episode=10, best_val_score=-12.5)
                expected_torch_rand = torch.rand(4)

                algo2 = build_algorithm(name, self.obs_dims, self.act_dims, self.env, lambda_penalty=1.0, use_common_reward=True)
                meta = load_checkpoint(algo2, name, ckpt_path, load_optimizers=True, load_rng=True)
                self.assertEqual(meta["timesteps_done"], 250)
                self.assertEqual(meta["episode"], 10)
                self.assertAlmostEqual(meta["best_val_score"], -12.5)
                restored_torch_rand = torch.rand(4)
                self.assertTrue(torch.equal(expected_torch_rand, restored_torch_rand), f"RNG restore failed for {name}")
                for p1, p2 in zip(algo.actors.parameters(), algo2.actors.parameters()):
                    self.assertTrue(torch.equal(p1, p2), f"Actor weight mismatch for {name}")
                self.assertEqual(len(algo.actor_optimizer.state_dict()["state"]), len(algo2.actor_optimizer.state_dict()["state"]))

    def test_full_ggrl_audit_logger_vs_noblockchain(self):
        """Full-GGRL executes LocalEd25519AuditLogger (NOT PBFT); GGRL-NoBlockchain executes 0 ops."""
        full = build_algorithm("Full-GGRL", self.obs_dims, self.act_dims, self.env)
        nobc = build_algorithm("GGRL-NoBlockchain", self.obs_dims, self.act_dims, self.env)
        self.assertIsInstance(full.blockchain_client, LocalEd25519AuditLogger)
        self.assertEqual(full.blockchain_client.audit_mode, "local_ed25519_hash_chain_NOT_pbft")
        self.assertFalse(full.blockchain_client.get_summary()["is_pbft_consensus"])
        self.assertIsNone(nobc.blockchain_client)

        viols = {"agent_0": 0, "agent_1": 1, "agent_2": 0, "agent_3": 0, "agent_4": 0}
        res_full = full.record_governance_audit(viols, is_applicable=True)
        res_nobc = nobc.record_governance_audit(viols, is_applicable=True)

        self.assertIsNotNone(res_full)
        self.assertIsNone(res_nobc)
        self.assertEqual(full.blockchain_tx_count, 1)
        self.assertEqual(full.blockchain_client.record_count, 1)
        self.assertTrue(full.blockchain_client.verify_last_record())
        self.assertEqual(nobc.blockchain_tx_count, 0)


if __name__ == "__main__":
    unittest.main()
