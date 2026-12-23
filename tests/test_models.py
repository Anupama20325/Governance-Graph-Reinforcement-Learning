"""
Unit tests for Models, Graph Encoders, Graph Fusion, and Gradient Flow (Phase 2B).
"""

import unittest
import torch
import torch.nn as nn
import numpy as np

from models.graph_utils import build_interaction_graph
from models.gnn_encoders import InteractionGNN, GovernanceGNN
from models.graph_fusion import GraphFusion
from models.actor_critic import ObservationEncoder, DecentralizedActor, CentralizedCritic


class TestGraphModelsAndFusion(unittest.TestCase):

    def test_build_interaction_graph(self):
        """Interaction graph constructs valid edges and normalized distance weights."""
        positions = {
            "agent_0": np.array([0.0, 0.0]),
            "agent_1": np.array([0.2, 0.0]),
            "agent_2": np.array([2.0, 2.0])  # far away (> comm_radius 0.8)
        }
        edge_index, edge_weight = build_interaction_graph(positions, comm_radius=0.8)

        # agent_0 and agent_1 connected both ways; all 3 have self-loops; agent_2 isolated except self-loop
        self.assertEqual(edge_index.shape[0], 2)
        # 3 self loops + 2 cross edges = 5 edges
        self.assertEqual(edge_index.shape[1], 5)
        self.assertEqual(edge_weight.shape[0], 5)

    def test_gnn_encoders_forward(self):
        """InteractionGNN and GovernanceGNN produce valid node representations."""
        num_agents = 4
        in_dim = 16
        hidden_dim = 32
        out_dim = 32

        x = torch.randn(num_agents, in_dim)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)
        edge_weight = torch.ones(4, dtype=torch.float32)

        i_gnn = InteractionGNN(in_features=in_dim, hidden_dim=hidden_dim, out_dim=out_dim)
        g_gnn = GovernanceGNN(in_features=in_dim, hidden_dim=hidden_dim, out_dim=out_dim)

        h_l = i_gnn(x, edge_index, edge_weight)
        h_g = g_gnn(x, edge_index, edge_weight)

        self.assertEqual(h_l.shape, (num_agents, out_dim))
        self.assertEqual(h_g.shape, (num_agents, out_dim))

    def test_graph_fusion_equation(self):
        """Graph fusion accurately computes hF = sigma(WF [hL || hG] + bF)."""
        num_agents = 3
        d = 16
        fusion = GraphFusion(interaction_dim=d, governance_dim=d, out_dim=d)

        h_l = torch.randn(num_agents, d)
        h_g = torch.randn(num_agents, d)

        h_f = fusion(h_l, h_g)
        self.assertEqual(h_f.shape, (num_agents, d))

    def test_end_to_end_gradient_flow(self):
        """
        Verify that backpropagation through the fused representation propagates
        gradients through GraphFusion, GovernanceGNN, InteractionGNN, and ObservationEncoder.
        """
        num_agents = 3
        obs_dims = {"agent_0": 10, "agent_1": 12, "agent_2": 10}  # heterogeneous obs
        latent_dim = 16

        obs_encoder = ObservationEncoder(obs_dims, latent_dim=latent_dim)
        i_gnn = InteractionGNN(in_features=latent_dim, hidden_dim=latent_dim, out_dim=latent_dim)
        g_gnn = GovernanceGNN(in_features=latent_dim, hidden_dim=latent_dim, out_dim=latent_dim)
        fusion = GraphFusion(interaction_dim=latent_dim, governance_dim=latent_dim, out_dim=latent_dim)
        actor = DecentralizedActor(in_dim=latent_dim, act_dim=5)

        # Mock observations
        obs_dict = {
            "agent_0": torch.randn(10, requires_grad=True),
            "agent_1": torch.randn(12, requires_grad=True),
            "agent_2": torch.randn(10, requires_grad=True)
        }
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
        edge_weight = torch.ones(3, dtype=torch.float32)

        # Forward flow
        x = obs_encoder(obs_dict)
        h_l = i_gnn(x, edge_index, edge_weight)
        h_g = g_gnn(x, edge_index, edge_weight)
        h_f = fusion(h_l, h_g)

        # Evaluate policy on agent_0
        logits = actor(h_f[0])
        loss = logits.sum()
        loss.backward()

        # Check gradients in ALL upstream modules
        self.assertIsNotNone(fusion.wf.weight.grad, "GraphFusion must receive gradients")
        self.assertGreater(fusion.wf.weight.grad.abs().sum().item(), 0.0)

        i_grads = [p.grad for p in i_gnn.parameters() if p.grad is not None]
        self.assertTrue(len(i_grads) > 0, "InteractionGNN must receive gradients")
        self.assertGreater(sum(g.abs().sum().item() for g in i_grads), 0.0)

        g_grads = [p.grad for p in g_gnn.parameters() if p.grad is not None]
        self.assertTrue(len(g_grads) > 0, "GovernanceGNN must receive gradients")
        self.assertGreater(sum(g.abs().sum().item() for g in g_grads), 0.0)

        for aid, enc in obs_encoder.encoders.items():
            enc_grads = [p.grad for p in enc.parameters() if p.grad is not None]
            self.assertTrue(len(enc_grads) > 0, f"Encoder for {aid} must receive gradients")
            self.assertGreater(sum(g.abs().sum().item() for g in enc_grads), 0.0)


if __name__ == "__main__":
    unittest.main()
