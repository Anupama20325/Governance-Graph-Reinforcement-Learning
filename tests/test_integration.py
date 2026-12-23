"""
Integration and Smoke Tests across Spread, Adversary, and Reference (Phase 2B).
"""

import unittest
import os
import shutil
import pandas as pd
import numpy as np

from experiments.run_experiment import run_experiment


class TestIntegrationPhase2B(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.test_dir = "results_phase2b_test"
        os.makedirs(cls.test_dir, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.test_dir):
            shutil.rmtree(cls.test_dir)

    def test_spread_smoke_ggrl(self):
        """Smoke test GGRL on Spread (applicable collision governance)."""
        df = run_experiment(
            algo_name="ggrl",
            env_name="Spread",
            episodes=2,
            num_agents=3,
            max_cycles=5,
            seed=101,
            output_dir=self.test_dir
        )
        self.assertEqual(len(df), 2)
        self.assertIn("Raw_Return_Total", df.columns)
        self.assertIn("Compliance_Rate", df.columns)
        self.assertIn("Jains_Fairness", df.columns)
        # In Spread, compliance is evaluated (float or numeric status)
        self.assertNotEqual(df["Compliance_Status"].iloc[0], "N/A")

    def test_adversary_smoke_mappo(self):
        """Smoke test MAPPO on Adversary (compliance must be N/A)."""
        df = run_experiment(
            algo_name="mappo",
            env_name="Adversary",
            episodes=2,
            num_agents=2,
            max_cycles=5,
            seed=202,
            output_dir=self.test_dir
        )
        self.assertEqual(len(df), 2)
        self.assertEqual(df["Compliance_Rate"].iloc[0], "N/A")
        self.assertEqual(df["Compliance_Status"].iloc[0], "N/A")

    def test_reference_smoke_native_actions(self):
        """Smoke test GGRL on Reference (50 actions preserved, compliance is N/A)."""
        df = run_experiment(
            algo_name="ggrl",
            env_name="Reference",
            episodes=2,
            max_cycles=5,
            seed=303,
            output_dir=self.test_dir
        )
        self.assertEqual(len(df), 2)
        self.assertEqual(df["Compliance_Rate"].iloc[0], "N/A")
        self.assertEqual(df["Compliance_Status"].iloc[0], "N/A")

    def test_reproducibility_matched_seeds(self):
        """Matched seeds must produce identical raw returns."""
        df1 = run_experiment(
            algo_name="mappo",
            env_name="Spread",
            episodes=2,
            num_agents=3,
            max_cycles=5,
            seed=777,
            output_dir=self.test_dir
        )
        df2 = run_experiment(
            algo_name="mappo",
            env_name="Spread",
            episodes=2,
            num_agents=3,
            max_cycles=5,
            seed=777,
            output_dir=self.test_dir
        )
        np.testing.assert_allclose(
            df1["Raw_Return_Total"].values,
            df2["Raw_Return_Total"].values,
            rtol=1e-5
        )


if __name__ == "__main__":
    unittest.main()

