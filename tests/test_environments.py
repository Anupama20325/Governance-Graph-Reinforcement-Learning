"""
Unit tests for Environment Factory and Spaces (Phase 2B).
"""

import unittest
from environments.env_factory import (
    make_env,
    get_env_spaces,
    extract_agent_positions,
    extract_agent_sizes
)


class TestEnvironmentFactory(unittest.TestCase):

    def test_spread_environment(self):
        """Spread should instantiate with N=5 agents and Discrete(5) actions."""
        env = make_env("Spread", num_agents=5)
        obs, infos = env.reset(seed=42)
        self.assertEqual(len(env.possible_agents), 5)
        spaces = get_env_spaces(env)
        for aid in env.possible_agents:
            self.assertEqual(spaces[aid]["act_dim"], 5)
            self.assertEqual(spaces[aid]["obs_dim"], 30)

        positions = extract_agent_positions(env)
        self.assertEqual(len(positions), 5)
        for pos in positions.values():
            self.assertEqual(pos.shape, (2,))

        sizes = extract_agent_sizes(env)
        self.assertEqual(len(sizes), 5)
        for s in sizes.values():
            self.assertAlmostEqual(s, 0.15)
        env.close()

    def test_adversary_environment(self):
        """Adversary should instantiate with N+1=6 agents and heterogeneous observations."""
        env = make_env("Adversary", num_agents=5)
        obs, infos = env.reset(seed=42)
        self.assertEqual(len(env.possible_agents), 6)
        self.assertIn("adversary_0", env.possible_agents)
        spaces = get_env_spaces(env)
        self.assertEqual(spaces["adversary_0"]["obs_dim"], 20)
        self.assertEqual(spaces["agent_0"]["obs_dim"], 22)
        for aid in env.possible_agents:
            self.assertEqual(spaces[aid]["act_dim"], 5)
        env.close()

    def test_reference_native_action_space(self):
        """Reference must preserve native Discrete(50) action space (not clamped to 5)."""
        env = make_env("Reference")
        obs, infos = env.reset(seed=42)
        self.assertEqual(len(env.possible_agents), 2)
        spaces = get_env_spaces(env)
        for aid in env.possible_agents:
            self.assertEqual(spaces[aid]["act_dim"], 50)
            self.assertEqual(spaces[aid]["obs_dim"], 21)
        env.close()


if __name__ == "__main__":
    unittest.main()

