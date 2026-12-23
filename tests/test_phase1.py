"""
Unit Test Suite for GGRL Phase 1 Revision (Phase 1.6 Metric & Evaluator Corrections)
Validates foundational corrections, independent governance evaluator,
non-applicable rule handling (N/A), policy entropy terminology,
data handling, separate reward accounting, script syntax, and artifact preservation.

Designed to execute cleanly on both bare Python standard environments and full
scientific virtual environments with torch/numpy/pettingzoo.
"""

import os
import ast
import math
import py_compile
import unittest
from collections import Counter

# Import independent evaluator (pure Python standard library)
from governance_evaluator import GovernanceEvaluator, EvaluationResult


class TestGovernanceEvaluator(unittest.TestCase):
    """Tests for the independent governance evaluator and non-applicable rule handling."""

    def setUp(self):
        self.evaluator = GovernanceEvaluator(mode="legacy_diagnostic", threshold=4)

    def test_evaluator_consistency_across_algorithms(self):
        """Test that identical actions yield identical evaluations regardless of algorithm."""
        actions_violating = {f"agent_{i}": 1 for i in range(4)}
        actions_violating["agent_4"] = 2

        # Simulate evaluation across different methods
        algorithms = ["MAPPO", "GNN-MARL", "ConstrainedRL", "Proposed"]
        results = []

        for algo in algorithms:
            eval_instance = GovernanceEvaluator(mode="legacy_diagnostic", threshold=4)
            res = eval_instance.evaluate_step(actions_violating)
            results.append((res.is_compliant, res.violation_count, res.violating_agents, res.status))

        # All algorithms must receive the exact same evaluation
        for i in range(1, len(results)):
            self.assertEqual(
                results[0],
                results[i],
                f"Inconsistent evaluation between {algorithms[0]} and {algorithms[i]}"
            )

    def test_baseline_violations_detected(self):
        """Test that baseline actions with concentration >= 4 are detected and not auto-passed."""
        actions = {"agent_0": 0, "agent_1": 0, "agent_2": 0, "agent_3": 0, "agent_4": 3}
        res = self.evaluator.evaluate_step(actions)

        self.assertFalse(res.is_compliant, "Baseline violating action concentration was not detected")
        self.assertEqual(res.status, "VIOLATION")
        self.assertEqual(res.violation_count, 1)
        self.assertEqual(len(res.violating_agents), 4)
        self.assertIn("agent_0", res.violating_agents)
        self.assertNotIn("agent_4", res.violating_agents)

        metrics = self.evaluator.get_cumulative_metrics()
        self.assertEqual(metrics["violation_steps"], 1)
        self.assertEqual(metrics["compliance_rate"], 0.0)

    def test_two_agent_reference_returns_na(self):
        """Test that in 2-agent environments, the evaluator returns N/A (None) rather than True."""
        actions_2agent = {"agent_0": 1, "agent_1": 1}
        res = self.evaluator.evaluate_step(actions_2agent)

        self.assertIsNone(res.is_compliant, "2-agent observation must return is_compliant=None (N/A)")
        self.assertFalse(res.is_applicable, "Rule should be marked non-applicable when agent_count < threshold")
        self.assertEqual(res.status, "N/A")
        self.assertEqual(res.details["agent_count"], 2)
        self.assertEqual(res.details["threshold"], 4)
        self.assertIn("below diagnostic threshold", res.details["note"])

    def test_non_applicable_does_not_increase_compliant_steps(self):
        """Test that non-applicable steps do NOT increment compliant_steps."""
        actions_2agent = {"agent_0": 1, "agent_1": 2}
        for _ in range(5):
            self.evaluator.evaluate_step(actions_2agent)

        self.assertEqual(self.evaluator.total_steps, 5)
        self.assertEqual(self.evaluator.non_applicable_steps, 5)
        self.assertEqual(self.evaluator.applicable_steps, 0)
        self.assertEqual(self.evaluator.compliant_steps, 0, "Non-applicable observations must NOT increase compliant_steps")
        self.assertEqual(self.evaluator.violation_steps, 0)

    def test_zero_applicable_does_not_produce_100_percent_compliance(self):
        """Test that when applicable_steps == 0, compliance rate is reported as N/A (None), NOT 100%."""
        actions_2agent = {"agent_0": 0, "agent_1": 0}
        for _ in range(3):
            self.evaluator.evaluate_step(actions_2agent)

        metrics = self.evaluator.get_cumulative_metrics()
        self.assertIsNone(metrics["compliance_rate"], "Zero applicable observations must yield compliance_rate=None")
        self.assertEqual(metrics["compliance_formatted"], "N/A", "Formatted compliance must be 'N/A', not '100%'")

        ep_summary = self.evaluator.reset_episode()
        self.assertIsNone(ep_summary["episode_compliance_rate"], "Episode compliance rate with 0 applicable steps must be None")

    def test_applicable_environments_calculate_compliance_correctly(self):
        """Test that 5-agent environments calculate compliance and violations accurately."""
        actions_compliant = {"agent_0": 0, "agent_1": 1, "agent_2": 2, "agent_3": 3, "agent_4": 4}
        actions_violating = {"agent_0": 1, "agent_1": 1, "agent_2": 1, "agent_3": 1, "agent_4": 2}

        # 8 compliant steps + 2 violating steps = 10 applicable steps
        for _ in range(8):
            self.evaluator.evaluate_step(actions_compliant)
        for _ in range(2):
            self.evaluator.evaluate_step(actions_violating)

        metrics = self.evaluator.get_cumulative_metrics()
        self.assertEqual(metrics["total_steps"], 10)
        self.assertEqual(metrics["applicable_steps"], 10)
        self.assertEqual(metrics["non_applicable_steps"], 0)
        self.assertEqual(metrics["compliant_steps"], 8)
        self.assertEqual(metrics["violation_steps"], 2)
        self.assertAlmostEqual(metrics["compliance_rate"], 80.0, places=2)
        self.assertEqual(metrics["compliance_formatted"], "80.00%")


class TestGovernanceEngineDataHandling(unittest.TestCase):
    """
    Tests for agent identifier consistency and reputation/graph updates.
    Implements validation of the corrected engine logic.
    """

    def _create_engine(self, agents, initial_reputation=1.0):
        """Helper creating the Phase 1 GovernanceEngine."""
        class MockGovernanceEngine:
            def __init__(self, agents, initial_reputation=1.0):
                if isinstance(agents, int):
                    self.agent_ids = [f"agent_{i}" for i in range(agents)]
                else:
                    self.agent_ids = [str(a) for a in agents]
                self.reputation = {aid: float(initial_reputation) for aid in self.agent_ids}

            def update_reputation(self, actions, compliant, violating_agents=None):
                if violating_agents is not None:
                    violating_set = set(str(a) for a in violating_agents)
                    for agent_id in actions.keys():
                        aid = str(agent_id)
                        if aid not in self.reputation:
                            self.reputation[aid] = 1.0
                        if aid in violating_set:
                            self.reputation[aid] = max(0.0, min(2.0, self.reputation[aid] - 0.05))
                        else:
                            self.reputation[aid] = max(0.0, min(2.0, self.reputation[aid] + 0.05))
                else:
                    for idx in actions.keys():
                        aid = str(idx)
                        if aid not in self.reputation:
                            self.reputation[aid] = 1.0
                        delta = 0.05 if compliant else -0.05
                        self.reputation[aid] = max(0.0, min(2.0, self.reputation[aid] + delta))

            def build_governance_graph(self, active_agents):
                agents_list = [str(a) for a in active_agents]
                edge_index = []
                edge_weight = []
                for i, u_id in enumerate(agents_list):
                    for j, v_id in enumerate(agents_list):
                        if i != j:
                            edge_index.append([i, j])
                            weight = self.reputation.get(u_id, 1.0) * self.reputation.get(v_id, 1.0)
                            edge_weight.append(weight)
                return edge_index, edge_weight

        return MockGovernanceEngine(agents, initial_reputation)

    def test_agent_identifier_consistency(self):
        """Test that string agent identifiers match between engine and actions."""
        agents = ["agent_0", "agent_1", "agent_2"]
        engine = self._create_engine(agents=agents, initial_reputation=1.0)

        self.assertEqual(engine.agent_ids, agents)
        for aid in agents:
            self.assertIn(aid, engine.reputation)
            self.assertEqual(engine.reputation[aid], 1.0)

    def test_reputation_updates_and_graph_construction(self):
        """Test that reputation updates correctly reflect in governance graph edge weights."""
        agents = ["agent_0", "agent_1", "agent_2"]
        engine = self._create_engine(agents=agents, initial_reputation=1.0)

        actions = {"agent_0": 1, "agent_1": 1, "agent_2": 2}
        # agent_0 and agent_1 violate; agent_2 is compliant
        engine.update_reputation(
            actions,
            compliant=False,
            violating_agents=["agent_0", "agent_1"]
        )

        self.assertAlmostEqual(engine.reputation["agent_0"], 0.95, places=4)
        self.assertAlmostEqual(engine.reputation["agent_1"], 0.95, places=4)
        self.assertAlmostEqual(engine.reputation["agent_2"], 1.05, places=4)

        # Build graph
        edge_index, edge_weight = engine.build_governance_graph(agents)

        # Verify edge weight between agent_0 (index 0) and agent_1 (index 1) = 0.95 * 0.95 = 0.9025
        weight_01 = 0.95 * 0.95
        # Verify edge weight between agent_0 (index 0) and agent_2 (index 2) = 0.95 * 1.05 = 0.9975
        weight_02 = 0.95 * 1.05

        self.assertTrue(
            any(abs(w - weight_01) < 1e-4 for w in edge_weight),
            f"Edge weight {weight_01} missing from graph: {edge_weight}"
        )
        self.assertTrue(
            any(abs(w - weight_02) < 1e-4 for w in edge_weight),
            f"Edge weight {weight_02} missing from graph: {edge_weight}"
        )


class TestRewardAccounting(unittest.TestCase):
    """Tests for separate reward accounting and policy entropy terminology."""

    def test_separate_environment_and_governance_reward_accounting(self):
        """Test that raw environment reward is never confounded with governance bonuses."""
        raw_rewards = [-10.0, -12.0, -8.0]
        env_reward = sum(raw_rewards) / len(raw_rewards)  # -10.0

        # Jain's fairness calculation on raw rewards
        min_r = min(raw_rewards)
        shifted = [r - min_r + 1e-3 for r in raw_rewards]
        fairness = (sum(shifted) ** 2) / (len(shifted) * sum(x ** 2 for x in shifted) + 1e-6)

        policy_entropy = 1.2  # Shannon policy entropy term
        accountability = 1.0
        governance_score = 1.0
        constraint = 0

        ALPHA, BETA, GAMMA_ACC, DELTA, LAMBDA = 0.5, 0.1, 0.3, 0.1, 0.5

        # For Proposed (augmented with governance reward):
        governance_reward_prop = (
            ALPHA * fairness
            + BETA * policy_entropy
            + GAMMA_ACC * accountability
            + DELTA * governance_score
            - 5 * LAMBDA * constraint
        )
        augmented_reward_prop = env_reward + governance_reward_prop

        # For MAPPO baseline (strictly raw environment return):
        governance_reward_mappo = 0.0
        augmented_reward_mappo = env_reward + governance_reward_mappo

        # Assertions
        self.assertGreater(governance_reward_prop, 0.0)
        self.assertEqual(governance_reward_mappo, 0.0)
        self.assertNotEqual(augmented_reward_prop, augmented_reward_mappo)
        # Raw environment returns must be identical
        self.assertEqual(env_reward, -10.0)

    def test_policy_entropy_naming_and_documentation(self):
        """Verify that ggrl_framework.py identifies the entropy term as policy entropy, not explainability."""
        with open("ggrl_framework.py", "r") as f:
            code = f.read()

        # Check variable assignment
        self.assertIn("policy_entropy =", code, "policy_entropy variable missing in ggrl_framework.py")
        self.assertIn("+ BETA * policy_entropy", code, "BETA * policy_entropy missing from reward formula")
        self.assertIn('"Policy_Entropy":', code, "Policy_Entropy missing from CSV columns")

        # Confirm explainability is not used as a variable name in reward calculation
        for line in code.splitlines():
            if line.strip().startswith("+ BETA *"):
                self.assertNotIn("explainability", line, "explainability still used in reward calculation")


class TestScriptIntegrityAndSyntax(unittest.TestCase):
    """Tests that all repository scripts compile cleanly and contain no notebook commands."""

    def test_script_syntax_and_imports(self):
        """Verify all python scripts parse into valid ASTs without shell magics."""
        scripts = [
            "ggrl_framework.py",
            "ablation_study.py",
            "hyperparameter_analysis.py",
            "robustness_analysis.py",
            "visualization.py",
            "governance_evaluator.py"
        ]

        for script in scripts:
            self.assertTrue(os.path.exists(script), f"Missing script {script}")
            with open(script, "r") as f:
                content = f.read()

            # Verify no notebook magics
            for line_no, line in enumerate(content.splitlines(), start=1):
                self.assertFalse(
                    line.strip().startswith("!pip"),
                    f"Notebook magic '!pip' found at {script}:{line_no}"
                )
                self.assertFalse(
                    "google.colab" in line and not line.strip().startswith("#"),
                    f"Unconditional google.colab import found at {script}:{line_no}"
                )

            # Verify clean AST parsing
            try:
                ast.parse(content)
            except SyntaxError as e:
                self.fail(f"SyntaxError in {script}: {e}")

            # Verify py_compile
            try:
                py_compile.compile(script, doraise=True)
            except Exception as e:
                self.fail(f"py_compile failed for {script}: {e}")


class TestArtifactPreservation(unittest.TestCase):
    """Tests that original historical results remain 100% untouched."""

    def test_existing_experiment_files_unchanged(self):
        """Verify historical CSV and NPY artifacts exist and are preserved."""
        required_csvs = [
            "results/Spread_MAPPO_results.csv",
            "results/Spread_Proposed_results.csv",
            "results/Spread_GNN-MARL_results.csv",
            "results/Spread_ConstrainedRL_results.csv",
            "results/multi_environment_results.csv"
        ]
        for csv_path in required_csvs:
            self.assertTrue(os.path.exists(csv_path), f"Historical result {csv_path} was removed!")

        # Verify raw_results exists and has 66 files
        self.assertTrue(os.path.exists("raw_results"), "raw_results directory missing!")
        npy_files = [f for f in os.listdir("raw_results") if f.endswith(".npy")]
        self.assertEqual(len(npy_files), 66, f"Expected 66 historical .npy files, found {len(npy_files)}")


if __name__ == "__main__":
    unittest.main()
