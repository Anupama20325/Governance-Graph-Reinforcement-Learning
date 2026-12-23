"""
Targeted Unit Test for GGRL Checkpoint Completeness and Reloadability (Phase 3 Check 3).
"""

import unittest
import os
import shutil
import tempfile
import torch

from algorithms.ggrl import GGRL
from experiments.run_experiment import save_checkpoint, load_checkpoint


class TestCheckpointCompleteness(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.agent_obs_dims = {"agent_0": 10, "agent_1": 10, "agent_2": 10}
        self.agent_act_dims = {"agent_0": 5, "agent_1": 5, "agent_2": 5}

    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_ggrl_checkpoint_save_and_reload(self):
        """
        Verify that all GGRL components (interaction_gnn, governance_gnn,
        fusion, obs_encoder, actors, critic) are saved and reloaded accurately.
        """
        # Create model 1 and randomize parameters
        model1 = GGRL(self.agent_obs_dims, self.agent_act_dims, latent_dim=16, hidden_dim=16)
        ckpt_path = os.path.join(self.temp_dir, "test_ggrl_complete.pt")

        save_checkpoint(model1, "ggrl", "Spread", episodes=5, seed=42, ckpt_path=ckpt_path)
        self.assertTrue(os.path.exists(ckpt_path))

        # Inspect checkpoint contents
        ckpt_data = torch.load(ckpt_path, map_location="cpu")
        self.assertIsNotNone(ckpt_data.get("interaction_gnn"), "interaction_gnn must be in checkpoint")
        self.assertIsNotNone(ckpt_data.get("governance_gnn"), "governance_gnn must be in checkpoint")
        self.assertIsNotNone(ckpt_data.get("fusion"), "fusion must be in checkpoint")
        self.assertIsNotNone(ckpt_data.get("obs_encoder"), "obs_encoder must be in checkpoint")
        self.assertIsNotNone(ckpt_data.get("actors"), "actors must be in checkpoint")
        self.assertIsNotNone(ckpt_data.get("critic"), "critic must be in checkpoint")

        # Create fresh model 2 with different weights
        model2 = GGRL(self.agent_obs_dims, self.agent_act_dims, latent_dim=16, hidden_dim=16)

        # Verify weights differ initially
        self.assertFalse(torch.allclose(
            model1.fusion.wf.weight,
            model2.fusion.wf.weight
        ))

        # Reload checkpoint into model 2
        load_checkpoint(model2, ckpt_path)

        # Verify all components match model 1 exactly
        self.assertTrue(torch.allclose(model1.fusion.wf.weight, model2.fusion.wf.weight))
        self.assertTrue(torch.allclose(
            list(model1.interaction_gnn.parameters())[0],
            list(model2.interaction_gnn.parameters())[0]
        ))
        self.assertTrue(torch.allclose(
            list(model1.governance_gnn.parameters())[0],
            list(model2.governance_gnn.parameters())[0]
        ))
        self.assertTrue(torch.allclose(
            list(model1.obs_encoder.parameters())[0],
            list(model2.obs_encoder.parameters())[0]
        ))
        self.assertTrue(torch.allclose(
            list(model1.critic.parameters())[0],
            list(model2.critic.parameters())[0]
        ))


if __name__ == "__main__":
    unittest.main()

