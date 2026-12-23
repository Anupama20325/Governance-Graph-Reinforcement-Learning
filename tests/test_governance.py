"""
Unit tests for Governance Evaluator, Reputation Ledger, and Metrics (Phase 2B).
"""

import unittest
import numpy as np
import torch

from governance.evaluator import GovernanceEvaluator
from governance.reputation import ReputationLedger
from governance.metrics import jains_fairness_index, RewardAccounting, calculate_episode_metrics


class TestGovernanceEvaluator(unittest.TestCase):

    def test_spread_collision_detection(self):
        """Spread should detect collisions when agents are within collision threshold."""
        evaluator = GovernanceEvaluator(env_name="Spread", collision_threshold=0.30)
        actions = {"agent_0": 1, "agent_1": 2, "agent_2": 3}
        # agent_0 and agent_1 collide (dist = 0.10)
        positions = {
            "agent_0": np.array([0.0, 0.0]),
            "agent_1": np.array([0.1, 0.0]),
            "agent_2": np.array([0.9, 0.9])
        }
        res = evaluator.evaluate_step(actions, positions=positions)
        self.assertTrue(res.is_applicable)
        self.assertFalse(res.is_compliant)
        self.assertEqual(res.status, "VIOLATION")
        self.assertEqual(res.violation_count, 1)
        self.assertIn("agent_0", res.violating_agents)
        self.assertIn("agent_1", res.violating_agents)
        self.assertNotIn("agent_2", res.violating_agents)
        self.assertEqual(res.agent_violations["agent_0"], 1)
        self.assertEqual(res.agent_violations["agent_1"], 1)
        self.assertEqual(res.agent_violations["agent_2"], 0)

    def test_spread_no_collision_compliant(self):
        """Spread should record compliance when all agents maintain safe distances."""
        evaluator = GovernanceEvaluator(env_name="Spread", collision_threshold=0.30)
        actions = {"agent_0": 0, "agent_1": 1, "agent_2": 2}
        positions = {
            "agent_0": np.array([-0.8, -0.8]),
            "agent_1": np.array([0.0, 0.0]),
            "agent_2": np.array([0.8, 0.8])
        }
        res = evaluator.evaluate_step(actions, positions=positions)
        self.assertTrue(res.is_applicable)
        self.assertTrue(res.is_compliant)
        self.assertEqual(res.status, "COMPLIANT")
        self.assertEqual(res.violation_count, 0)
        self.assertEqual(len(res.violating_agents), 0)

    def test_adversary_is_non_applicable(self):
        """Adversary must return N/A without inventing safety constraints."""
        evaluator = GovernanceEvaluator(env_name="Adversary")
        actions = {"adversary_0": 1, "agent_0": 1, "agent_1": 1}
        res = evaluator.evaluate_step(actions)
        self.assertFalse(res.is_applicable)
        self.assertIsNone(res.is_compliant)
        self.assertEqual(res.status, "N/A")

        summary = evaluator.reset_episode()
        self.assertIsNone(summary["episode_compliance_rate"])
        self.assertEqual(summary["episode_compliance_formatted"], "N/A")

    def test_reference_is_non_applicable(self):
        """Reference must return N/A without inventing safety constraints."""
        evaluator = GovernanceEvaluator(env_name="Reference")
        actions = {"agent_0": 10, "agent_1": 25}
        res = evaluator.evaluate_step(actions)
        self.assertFalse(res.is_applicable)
        self.assertIsNone(res.is_compliant)
        self.assertEqual(res.status, "N/A")

        cum = evaluator.get_cumulative_metrics()
        self.assertIsNone(cum["compliance_rate"])
        self.assertEqual(cum["compliance_formatted"], "N/A")


class TestReputationLedger(unittest.TestCase):

    def test_individual_attribution_no_collective_punishment(self):
        """Violating agent penalized; compliant agent rewarded."""
        agents = ["agent_0", "agent_1", "agent_2"]
        ledger = ReputationLedger(agents=agents, initial_reputation=1.0, penalty=0.10, reward_bonus=0.02)

        violations = {"agent_0": 1, "agent_1": 0, "agent_2": 0}
        updated = ledger.update_reputation(violations, is_applicable=True)

        self.assertLess(updated["agent_0"], 1.0)
        self.assertGreater(updated["agent_1"], 1.0)
        self.assertGreater(updated["agent_2"], 1.0)

    def test_governance_graph_construction(self):
        """Governance graph produces valid edge indices and normalized weights."""
        ledger = ReputationLedger(agents=3, initial_reputation=1.0)
        edge_index, edge_weight = ledger.build_governance_graph()

        self.assertEqual(edge_index.shape[0], 2)
        self.assertEqual(edge_index.shape[1], 9)  # 3x3 complete graph
        self.assertEqual(edge_weight.shape[0], 9)
        self.assertTrue(torch.all(edge_weight >= 0.0))
        self.assertTrue(torch.all(edge_weight <= 1.0))


class TestMetricsAndFairness(unittest.TestCase):

    def test_jains_fairness_equal_returns(self):
        """Identical payoffs must yield exactly 1.0 fairness."""
        self.assertAlmostEqual(jains_fairness_index([10.0, 10.0, 10.0]), 1.0)
        self.assertAlmostEqual(jains_fairness_index([-25.0, -25.0, -25.0]), 1.0)

    def test_jains_fairness_disparate_negative_returns(self):
        """Disparate negative returns should be bounded in [1/N, 1.0]."""
        jain = jains_fairness_index([-100.0, -10.0, -50.0])
        self.assertGreaterEqual(jain, 1.0 / 3.0)
        self.assertLessEqual(jain, 1.0)

    def test_reward_accounting_separation(self):
        """Reward accounting strictly separates raw reward from bonuses/penalties."""
        acct = RewardAccounting()
        r_aug = acct.compute_augmented(
            raw=-10.0,
            constraint_violation=1.0,
            reputation=1.2,
            entropy=0.5,
            lambda_penalty=2.0,
            delta_rep=0.1,
            beta_entropy=0.1
        )
        # -10 - 2.0*1 + 0.1*1.2 + 0.1*0.5 = -10 - 2.0 + 0.12 + 0.05 = -11.83
        self.assertAlmostEqual(r_aug, -11.83)
        self.assertEqual(acct.raw_reward, -10.0)
        self.assertEqual(acct.constraint_penalty, 2.0)
        self.assertAlmostEqual(acct.reputation_bonus, 0.12)


if __name__ == "__main__":
    unittest.main()

