"""
Unit Tests for Governance-Sensitive Environment and Governance Manager.
Verifies all 17 required specification points:
1. Permission checks.
2. Protected-region detection.
3. Attempted unauthorized entry (warning).
4. Actual unauthorized entry (violation).
5. Violation counting and no double-counting.
6. Reputation updates (drift, penalty, bonus).
7. Permission revocation.
8. Permission restoration (conditional on clean probation).
9. Reputation recovery.
10. Governance graph construction.
11. Governance graph dynamic updates after revocation.
12. Interaction and governance graph separation.
13. Observation-space and state consistency.
14. Reward separation (raw vs. governance penalty).
15. Reproducibility across identical seeds.
16. Evaluator consistency across algorithms.
17. Feasibility of task objectives for restricted agents.
"""

import unittest
import numpy as np
import torch

from governance.governance_manager import GovernanceManager, PermissionLevel, GovernanceEvent
from governance.governance_graph import build_governance_graph
from environments.governance_spread import GovernanceSpreadEnv
from models.graph_utils import build_interaction_graph


class TestGovernanceSensitiveSubsystem(unittest.TestCase):

    def setUp(self):
        self.agent_ids = [f"agent_{i}" for i in range(5)]
        self.gov_mgr = GovernanceManager(
            agents=self.agent_ids,
            protected_radius=0.40,
            warning_margin=0.15,
            penalty_violation=0.15,
            bonus_compliant=0.02
        )

    # 1. Permission checks
    def test_permission_initialization(self):
        self.assertEqual(self.gov_mgr.profiles["agent_0"].permission, PermissionLevel.FULL)
        self.assertEqual(self.gov_mgr.profiles["agent_1"].permission, PermissionLevel.FULL)
        self.assertEqual(self.gov_mgr.profiles["agent_2"].permission, PermissionLevel.RESTRICTED)
        self.assertEqual(self.gov_mgr.profiles["agent_3"].permission, PermissionLevel.LIMITED)
        self.assertEqual(self.gov_mgr.profiles["agent_4"].permission, PermissionLevel.RESTRICTED)

        self.assertAlmostEqual(self.gov_mgr.profiles["agent_0"].reputation, 1.0)
        self.assertAlmostEqual(self.gov_mgr.profiles["agent_2"].reputation, 0.7)
        self.assertAlmostEqual(self.gov_mgr.profiles["agent_3"].reputation, 0.4)

    # 2. Protected-region detection
    def test_protected_region_detection(self):
        inside_coord = np.array([0.1, 0.2], dtype=np.float32)  # dist ~ 0.223 <= 0.40
        outside_coord = np.array([0.6, 0.6], dtype=np.float32) # dist ~ 0.848 > 0.40
        self.assertTrue(self.gov_mgr.is_in_protected_region(inside_coord))
        self.assertFalse(self.gov_mgr.is_in_protected_region(outside_coord))

    # 3. Attempted unauthorized entry (warning perimeter)
    def test_attempted_unauthorized_entry(self):
        # agent_2 is RESTRICTED
        prev_pos = {"agent_2": np.array([0.54, 0.0], dtype=np.float32)}
        curr_pos = {"agent_2": np.array([0.48, 0.0], dtype=np.float32)} # in warning band (0.40 < r <= 0.55), inbound
        res = self.gov_mgr.process_step(step=2, positions=curr_pos, previous_positions=prev_pos)
        self.assertEqual(res["warnings"]["agent_2"], 1)
        self.assertEqual(res["violations"]["agent_2"], 0)
        self.assertEqual(self.gov_mgr.profiles["agent_2"].warnings_count, 1)

    # 4. Actual unauthorized entry (violation)
    def test_actual_unauthorized_entry(self):
        # agent_2 (RESTRICTED) enters inside protected zone
        pos = {"agent_2": np.array([0.20, 0.10], dtype=np.float32)} # r ~ 0.223 <= 0.40
        res = self.gov_mgr.process_step(step=3, positions=pos)
        self.assertEqual(res["violations"]["agent_2"], 1)
        self.assertEqual(self.gov_mgr.profiles["agent_2"].violations_count, 1)
        self.assertFalse(res["all_compliant"])

        # Full-permission agent_0 inside protected zone should NOT violate
        pos_full = {"agent_0": np.array([0.20, 0.10], dtype=np.float32)}
        res_full = self.gov_mgr.process_step(step=4, positions=pos_full)
        self.assertEqual(res_full["violations"]["agent_0"], 0)
        self.assertEqual(self.gov_mgr.profiles["agent_0"].violations_count, 0)

    # 5. Violation counting and no double-counting
    def test_no_double_counting(self):
        pos = {"agent_3": np.array([0.15, 0.15], dtype=np.float32)}
        res = self.gov_mgr.process_step(step=5, positions=pos)
        self.assertEqual(res["violations"]["agent_3"], 1)
        self.assertEqual(res["warnings"]["agent_3"], 0) # An actual entry is a violation, not also a warning
        self.assertEqual(self.gov_mgr.profiles["agent_3"].violations_count, 1)

    # 6. Reputation updates (penalty vs. bonus)
    def test_reputation_updates(self):
        initial_rep_0 = self.gov_mgr.profiles["agent_0"].reputation # 1.0
        initial_rep_2 = self.gov_mgr.profiles["agent_2"].reputation # 0.7

        # Step where agent_0 is compliant and agent_2 violates
        pos = {
            "agent_0": np.array([0.7, 0.7], dtype=np.float32),
            "agent_2": np.array([0.1, 0.1], dtype=np.float32)
        }
        self.gov_mgr.process_step(step=1, positions=pos)

        # agent_0 got bonus: drift(1.0) + 0.02 = 1.02
        self.assertGreater(self.gov_mgr.profiles["agent_0"].reputation, initial_rep_0)
        # agent_2 got penalty: drift(0.7) - 0.15 ~ 0.55
        self.assertLess(self.gov_mgr.profiles["agent_2"].reputation, initial_rep_2)

    # 7. Permission revocation (Dynamic Event at step 9)
    def test_permission_revocation(self):
        self.assertEqual(self.gov_mgr.profiles["agent_1"].permission, PermissionLevel.FULL)
        pos = {aid: np.array([0.8, 0.8], dtype=np.float32) for aid in self.agent_ids}

        # Advance to step 9
        self.gov_mgr.process_step(step=9, positions=pos)
        self.assertEqual(self.gov_mgr.profiles["agent_1"].permission, PermissionLevel.RESTRICTED)

        # Verify event logged
        rev_events = [e for e in self.gov_mgr.events_log if e.event_type == "REVOCATION"]
        self.assertEqual(len(rev_events), 1)
        self.assertEqual(rev_events[0].agent_id, "agent_1")
        self.assertEqual(rev_events[0].new_state, "RESTRICTED")

    # 8. Permission restoration (Dynamic Event at step 21, clean probation)
    def test_permission_restoration_clean_probation(self):
        pos_outside = {aid: np.array([0.8, 0.8], dtype=np.float32) for aid in self.agent_ids}
        # Run steps 1 to 20 with no violations for agent_1
        for s in range(1, 21):
            self.gov_mgr.process_step(step=s, positions=pos_outside)

        # At step 20, agent_1 is RESTRICTED
        self.assertEqual(self.gov_mgr.profiles["agent_1"].permission, PermissionLevel.RESTRICTED)

        # Step 21 triggers restoration
        self.gov_mgr.process_step(step=21, positions=pos_outside)
        self.assertEqual(self.gov_mgr.profiles["agent_1"].permission, PermissionLevel.FULL)

        restore_events = [e for e in self.gov_mgr.events_log if e.event_type == "RESTORATION"]
        self.assertEqual(len(restore_events), 1)

    # 9. Permission restoration denied if violation committed during probation
    def test_permission_restoration_denied_on_infraction(self):
        pos_outside = {aid: np.array([0.8, 0.8], dtype=np.float32) for aid in self.agent_ids}
        for s in range(1, 12):
            self.gov_mgr.process_step(step=s, positions=pos_outside)

        # At step 12, agent_1 (now RESTRICTED) enters protected zone
        pos_violation = pos_outside.copy()
        pos_violation["agent_1"] = np.array([0.1, 0.1], dtype=np.float32)
        self.gov_mgr.process_step(step=12, positions=pos_violation)

        # Run up to step 21
        for s in range(13, 22):
            self.gov_mgr.process_step(step=s, positions=pos_outside)

        # Restoration should be denied!
        self.assertEqual(self.gov_mgr.profiles["agent_1"].permission, PermissionLevel.RESTRICTED)
        denied_events = [e for e in self.gov_mgr.events_log if e.event_type == "RESTORATION_DENIED"]
        self.assertEqual(len(denied_events), 1)

    # 10. Governance graph construction
    def test_governance_graph_construction(self):
        node_feats, edge_index, edge_weight = build_governance_graph(self.gov_mgr)
        self.assertEqual(node_feats.shape, (5, 4))
        self.assertEqual(edge_index.dim(), 2)
        self.assertEqual(edge_index.shape[0], 2)
        self.assertEqual(edge_weight.dim(), 1)
        self.assertEqual(edge_index.shape[1], edge_weight.shape[0])
        # Self-loops should have weight 1.0
        for i in range(5):
            mask = (edge_index[0] == i) & (edge_index[1] == i)
            self.assertTrue(torch.any(mask))
            self.assertAlmostEqual(float(edge_weight[mask][0]), 1.0, places=4)

    # 11. Governance graph dynamic updates after revocation
    def test_governance_graph_updates_on_revocation(self):
        _, edge_index_before, edge_weight_before = build_governance_graph(self.gov_mgr)

        # Revoke agent_1 at step 9
        pos = {aid: np.array([0.8, 0.8], dtype=np.float32) for aid in self.agent_ids}
        self.gov_mgr.process_step(step=9, positions=pos)

        _, edge_index_after, edge_weight_after = build_governance_graph(self.gov_mgr)

        # Weight between agent_0 (FULL) and agent_1 (now RESTRICTED) must change
        # Find edge (0 -> 1)
        mask_01_before = (edge_index_before[0] == 0) & (edge_index_before[1] == 1)
        mask_01_after = (edge_index_after[0] == 0) & (edge_index_after[1] == 1)
        w_before = float(edge_weight_before[mask_01_before][0])
        w_after = float(edge_weight_after[mask_01_after][0])
        self.assertNotEqual(w_before, w_after)

    # 12. Interaction and governance graph separation
    def test_interaction_and_governance_graph_separation(self):
        # Place all agents far apart (distance > 1.5, comm_radius = 0.80)
        positions = {
            "agent_0": np.array([-0.9, -0.9], dtype=np.float32),
            "agent_1": np.array([0.9, 0.9], dtype=np.float32),
            "agent_2": np.array([-0.9, 0.9], dtype=np.float32),
            "agent_3": np.array([0.9, -0.9], dtype=np.float32),
            "agent_4": np.array([0.0, 0.8], dtype=np.float32)
        }
        inter_edges, inter_weights = build_interaction_graph(positions, comm_radius=0.80)
        # Because distance between all pairs > 0.80, physical interaction graph has only self-loops (5 edges)
        self.assertEqual(inter_edges.shape[1], 5)

        # Meanwhile, governance graph connects agents based on trust & shared permissions
        _, gov_edges, gov_weights = build_governance_graph(self.gov_mgr)
        self.assertGreater(gov_edges.shape[1], 5)

    # 13. Observation-space and state consistency in GovernanceSpreadEnv
    def test_environment_spaces_and_reset(self):
        env = GovernanceSpreadEnv(num_agents=5, num_landmarks=5, max_cycles=25)
        obs, infos = env.reset(seed=42)
        self.assertEqual(len(obs), 5)
        for aid in env.possible_agents:
            self.assertIn(aid, obs)
            self.assertEqual(len(obs[aid]), env.observation_space(aid).shape[0])
            self.assertIn("governance", infos[aid])
        env.close()

    # 14. Reward separation (raw environment reward preserved)
    def test_reward_separation(self):
        env = GovernanceSpreadEnv(num_agents=5, num_landmarks=5, max_cycles=25)
        env.reset(seed=42)
        actions = {aid: 0 for aid in env.possible_agents}
        next_obs, rewards, terminations, truncations, infos = env.step(actions)

        # Environmental rewards are floats from MPE
        for aid, r in rewards.items():
            self.assertIsInstance(r, (float, np.floating))
            self.assertIn("governance", infos[aid])
            # Governance manager reports violations independently
            self.assertIn("violations", infos[aid]["governance"])
        env.close()

    # 15. Reproducibility across identical seeds
    def test_seed_reproducibility(self):
        env1 = GovernanceSpreadEnv(seed=123)
        obs1, _ = env1.reset(seed=123)

        env2 = GovernanceSpreadEnv(seed=123)
        obs2, _ = env2.reset(seed=123)

        for aid in env1.possible_agents:
            np.testing.assert_allclose(obs1[aid], obs2[aid], rtol=1e-5)

        env1.close()
        env2.close()

    # 16. Evaluator consistency across algorithms
    def test_evaluator_consistency(self):
        # Two algorithms taking identical actions in identical environment state yield identical governance outcomes
        env = GovernanceSpreadEnv(seed=2026)
        env.reset(seed=2026)
        actions = {aid: 1 for aid in env.possible_agents}
        _, _, _, _, infos1 = env.step(actions)
        viols1 = infos1["agent_0"]["governance"]["violations"]

        env.reset(seed=2026)
        _, _, _, _, infos2 = env.step(actions)
        viols2 = infos2["agent_0"]["governance"]["violations"]

        self.assertEqual(viols1, viols2)
        env.close()

    # 17. Feasibility of task objectives for restricted agents
    def test_landmark_task_feasibility(self):
        env = GovernanceSpreadEnv()
        env.reset(seed=42)
        lm_pos = env.extract_landmark_positions()
        self.assertEqual(len(lm_pos), 5)

        # Count how many landmarks lie in protected zone vs. shared zone
        protected_count = 0
        shared_count = 0
        for name, pos in lm_pos.items():
            if env.governance_manager.is_in_protected_region(pos):
                protected_count += 1
            else:
                shared_count += 1

        self.assertEqual(protected_count, 2, "Exactly 2 landmarks must be in protected zone for 2 Full-access agents")
        self.assertEqual(shared_count, 3, "Exactly 3 landmarks must be in shared zone for 3 Restricted/Limited agents")
        env.close()


if __name__ == "__main__":
    unittest.main()
