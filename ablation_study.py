# ============================================================
# GOVERNANCE-AWARE MARL
# MULTI-ENVIRONMENT IEEE-STYLE FRAMEWORK random Seed
# ============================================================

# ENVIRONMENTS
# 1. simple_spread_v3
# 2. simple_adversary_v3
# 3. simple_reference_v3

# BASELINES
# 1. MAPPO
# 2. GNN-MARL
# 3. Constrained RL
# 4. Proposed Framework

# ============================================================
# INSTALL DEPENDENCIES
# ============================================================

!pip install -q torch-geometric
!pip install -q pettingzoo
!pip install -q supersuit
!pip install -q mpe2

# ============================================================
# IMPORTS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Categorical
from torch_geometric.nn import GCNConv

from mpe2 import (
    simple_spread_v3,
    simple_adversary_v3,
    simple_reference_v3
)
import random

# ============================================================
# HYPERPARAMETERS
# ============================================================

NUM_AGENTS = 5
MAX_CYCLES = 40
EPISODES = 100

HIDDEN_DIM = 64
ACTION_DIM = 5

LR = 1e-3

ALPHA = 0.2
BETA = 0.1
GAMMA_ACC = 0.3
DELTA = 0.1
LAMBDA = 0.5
# ============================================================
# RANDOM SEEDS
# ============================================================

SEEDS = [42, 123, 456, 789, 999]
# ============================================================
# ENVIRONMENTS
# ============================================================

ENVIRONMENTS = {

    "Spread": simple_spread_v3.parallel_env(
        N=NUM_AGENTS,
        local_ratio=0.5,
        max_cycles=MAX_CYCLES,
        continuous_actions=False
    ),

    "Adversary": simple_adversary_v3.parallel_env(
        N=NUM_AGENTS,
        max_cycles=MAX_CYCLES,
        continuous_actions=False
    ),

    "Reference": simple_reference_v3.parallel_env(
        local_ratio=0.5,
        max_cycles=MAX_CYCLES,
        continuous_actions=False
    )

}

# ============================================================
# BLOCKCHAIN GOVERNANCE ENGINE
# ============================================================

class BlockchainGovernanceEngine:

    def __init__(

        self,

        num_agents,

        initial_reputation=1.0,

        reputation_decay=0.95

    ):

        self.num_agents = num_agents

        self.chain = []

        self.reputation_decay = reputation_decay

        self.reputation = {

            i: initial_reputation

            for i in range(num_agents)

        }

    # ========================================================
    # VALIDATE ACTIONS
    # ========================================================

    def validate_actions(

        self,

        actions

    ):

        action_values = list(

            actions.values()

        )

        unique, counts = np.unique(

            action_values,

            return_counts=True

        )

        max_count = np.max(counts)

        compliant = True

        if max_count >= 4:

            compliant = False

        return compliant

    # ========================================================
    # UPDATE REPUTATION
    # ========================================================

    def update_reputation(

      self,

      actions,

      compliant

    ):

        for idx in actions.keys():

            if idx not in self.reputation:

                self.reputation[idx] = 1.0

            if compliant:

                self.reputation[idx] += 0.05

            else:

                self.reputation[idx] -= 0.05

            self.reputation[idx] = np.clip(

                self.reputation[idx],

                0.0,

                2.0

            )
    # ========================================================
    # ADD BLOCK
    # ========================================================

    def add_block(

        self,

        episode,

        step,

        actions,

        fairness,

        violation

    ):

        block = {

            "episode": episode,

            "step": step,

            "actions": actions,

            "fairness": fairness,

            "violation": violation,

            "reputation":

                self.reputation.copy()

        }

        self.chain.append(

            block

        )

    # ========================================================
    # GOVERNANCE SCORE
    # ========================================================

    def governance_score(self):

        rep_values = np.array(

            list(

                self.reputation.values()

            )

        )

        return np.mean(

            rep_values

        )

    # ========================================================
    # BUILD GOVERNANCE GRAPH
    # ========================================================

    def build_governance_graph(
        self,
        num_agents
    ):

        edge_index = []

        edge_weight = []

        for i in range(num_agents):

            for j in range(num_agents):

                if i != j:

                    edge_index.append(
                        [i, j]
                    )

                    weight = (
                        self.reputation.get(i, 1.0)
                        *
                        self.reputation.get(j, 1.0)
                    )

                    edge_weight.append(
                        weight
                    )

        edge_index = torch.tensor(
            edge_index,
            dtype=torch.long
        ).t().contiguous()

        edge_weight = torch.tensor(
            edge_weight,
            dtype=torch.float32
        )

        return edge_index, edge_weight


# ============================================================
# INTERACTION GNN
# ============================================================

class InteractionGNN(nn.Module):

    def __init__(self, input_dim, hidden_dim):

        super().__init__()

        self.conv1 = GCNConv(
            input_dim,
            hidden_dim
        )

        self.conv2 = GCNConv(
            hidden_dim,
            hidden_dim
        )

    def forward(self, x, edge_index):

        x = self.conv1(x, edge_index)

        x = F.relu(x)

        x = self.conv2(x, edge_index)

        x = F.relu(x)

        return x


# ============================================================
# GOVERNANCE GNN
# ============================================================

class GovernanceGNN(nn.Module):

    def __init__(self, input_dim, hidden_dim):

        super().__init__()

        self.conv1 = GCNConv(
            input_dim,
            hidden_dim
        )

        self.conv2 = GCNConv(
            hidden_dim,
            hidden_dim
        )

    def forward(self, x, gov_edge_index):

        x = self.conv1(
            x,
            gov_edge_index
        )

        x = F.relu(x)

        x = self.conv2(
            x,
            gov_edge_index
        )

        x = F.relu(x)

        return x


# ============================================================
# GRAPH FUSION
# ============================================================

class GraphFusion(nn.Module):

    def __init__(self, hidden_dim):

        super().__init__()

        self.alpha = nn.Parameter(
            torch.tensor(0.5)
        )

    def forward(

        self,

        interaction_embedding,

        governance_embedding

    ):

        fused = (

            self.alpha

            * interaction_embedding

            +

            (1 - self.alpha)

            * governance_embedding

        )

        return fused
# ============================================================
# STANDARD POLICY NETWORK (MAPPO / ConstrainedRL)
# ============================================================

class PolicyNetwork(nn.Module):

    def __init__(self, input_dim, action_dim):

        super().__init__()

        self.fc1 = nn.Linear(input_dim, 128)

        self.fc2 = nn.Linear(128, 64)

        self.fc3 = nn.Linear(64, action_dim)

    def forward(self, x):

        x = F.relu(self.fc1(x))

        x = F.relu(self.fc2(x))

        x = self.fc3(x)

        return F.softmax(x, dim=-1)


# ============================================================
# STANDARD VALUE NETWORK (MAPPO / ConstrainedRL)
# ============================================================

class ValueNetwork(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.fc1 = nn.Linear(input_dim, 128)

        self.fc2 = nn.Linear(128, 64)

        self.fc3 = nn.Linear(64, 1)

    def forward(self, x):

        x = F.relu(self.fc1(x))

        x = F.relu(self.fc2(x))

        x = self.fc3(x)

        return x
# ============================================================
# POLICY NETWORK
# ============================================================

class GovernancePolicyNetwork(nn.Module):

    def __init__(

        self,

        hidden_dim,

        action_dim

    ):

        super().__init__()

        self.fc_interaction = nn.Linear(

            hidden_dim,

            64

        )

        self.fc_governance = nn.Linear(

            hidden_dim,

            64

        )

        self.fc_fusion = nn.Linear(

            128,

            64

        )

        self.fc_out = nn.Linear(

            64,

            action_dim

        )

    def forward(

        self,

        interaction_embedding,

        governance_embedding

    ):

        h_i = F.relu(

            self.fc_interaction(

                interaction_embedding

            )

        )

        h_g = F.relu(

            self.fc_governance(

                governance_embedding

            )

        )

        h = torch.cat(

            [h_i,h_g],

            dim=-1

        )

        h = F.relu(

            self.fc_fusion(h)

        )

        logits = self.fc_out(h)

        return F.softmax(

            logits,

            dim=-1

        )

# ============================================================
# VALUE NETWORK
# ============================================================

class GovernanceValueNetwork(nn.Module):

    def __init__(self, hidden_dim):

        super().__init__()

        self.fc_interaction = nn.Linear(
            hidden_dim,
            64
        )

        self.fc_governance = nn.Linear(
            hidden_dim,
            64
        )

        self.fc_fusion = nn.Linear(
            128,
            64
        )

        self.fc_out = nn.Linear(
            64,
            1
        )

    def forward(

        self,

        interaction_embedding,

        governance_embedding

    ):

        h_i = F.relu(
            self.fc_interaction(
                interaction_embedding
            )
        )

        h_g = F.relu(
            self.fc_governance(
                governance_embedding
            )
        )

        h = torch.cat(
            [h_i, h_g],
            dim=-1
        )

        h = F.relu(
            self.fc_fusion(h)
        )

        value = self.fc_out(h)

        return value
# ============================================================
# FAIRNESS FUNCTION
# ============================================================

def compute_fairness(reward_values):

    reward_values = (

        reward_values
        - np.min(reward_values)
        + 1e-3

    )

    fairness = (

        np.sum(reward_values) ** 2

        /

        (

            len(reward_values)

            * np.sum(reward_values ** 2)

            + 1e-6

        )

    )

    return fairness
# ============================================================
# SEED FUNCTION
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)
# ============================================================
# TRAIN FUNCTION
# ============================================================

def run_experiment(

    env_name,
    env,
    experiment_name,
    USE_GNN,
    USE_BLOCKCHAIN,
    USE_GOVERNANCE,
    USE_GOVERNANCE_GNN=True,
    USE_FUSION=True

):

    print("\n================================================")

    print(
        f"Running {experiment_name} on {env_name}"
    )

    print("================================================")

    # ========================================================
    # DYNAMIC OBSERVATION DIMENSION
    # ========================================================
    observations, infos = env.reset()
    max_obs_dim = 0
    for agent in observations:
      obs_dim = len(observations[agent])
      if obs_dim > max_obs_dim:
        max_obs_dim = obs_dim
    OBS_DIM = max_obs_dim

    # ========================================================
    # MODEL INITIALIZATION
    # ========================================================

    # ========================================================
    # MODEL INITIALIZATION
    # ========================================================

    if USE_GNN:

        interaction_gnn = InteractionGNN(
            OBS_DIM,
            HIDDEN_DIM
        )

        governance_gnn = GovernanceGNN(
            OBS_DIM,
            HIDDEN_DIM
        )

        fusion_module = GraphFusion(
            HIDDEN_DIM
        )

        policy_net = GovernancePolicyNetwork(
            HIDDEN_DIM,
            ACTION_DIM
        )

        value_net = GovernanceValueNetwork(
            HIDDEN_DIM
        )

        INPUT_DIM = HIDDEN_DIM

    else:

        INPUT_DIM = OBS_DIM

        policy_net = PolicyNetwork(
            OBS_DIM,
            ACTION_DIM
        )

        value_net = ValueNetwork(
            OBS_DIM
        )
    # ========================================================
    # OPTIMIZERS
    # ========================================================

    policy_optimizer = torch.optim.Adam(
      policy_net.parameters(),
      lr=LR
    )

    value_optimizer = torch.optim.Adam(
      value_net.parameters(),
      lr=LR
    )

    if USE_GNN:

      interaction_optimizer = torch.optim.Adam(
          interaction_gnn.parameters(),
          lr=LR
      )

      governance_optimizer = torch.optim.Adam(
          governance_gnn.parameters(),
          lr=LR
      )

      fusion_optimizer = torch.optim.Adam(
          fusion_module.parameters(),
          lr=LR
      )

    observations, infos = env.reset()

    governance_engine = BlockchainGovernanceEngine(
      len(observations)
    )
    # ========================================================
    # METRICS
    # ========================================================

    reward_history = []

    fairness_history = []

    violation_history = []

    # ========================================================
    # TRAINING LOOP
    # ========================================================

    for episode in range(EPISODES):

        observations, infos = env.reset()

        episode_reward = 0

        episode_fairness = 0

        episode_violations = 0

        step_count = 0

        while env.agents:

            active_agents = env.agents.copy()

            # ====================================================
            # HANDLE VARIABLE OBSERVATION SIZES
            # ====================================================
            obs_list = []
            max_obs_dim = 0
            # Find maximum observation dimension
            for agent in active_agents:
                obs_dim = len(observations[agent])
                if obs_dim > max_obs_dim:
                  max_obs_dim = obs_dim
            # Pad observations
            for agent in active_agents:
              obs = observations[agent]
              padded_obs = np.pad(obs,(0, max_obs_dim - len(obs)),mode='constant')
              obs_list.append(padded_obs)

            # Create tensor
            x = torch.tensor(np.array(obs_list),dtype=torch.float32)

            # ====================================================
            # GNN EMBEDDINGS
            # ====================================================
            if USE_GNN:

                edge_index = []

                num_agents = len(active_agents)

                for i in range(num_agents):

                    for j in range(num_agents):

                        if i != j:

                            edge_index.append([i, j])

                edge_index = torch.tensor(
                    edge_index,
                    dtype=torch.long
                ).t().contiguous()

                # ====================================================
                # INTERACTION GRAPH
                # ====================================================

                interaction_embedding = interaction_gnn(
                    x,
                    edge_index
                )

                # ====================================================
                # GOVERNANCE GRAPH
                # ====================================================

                num_active = len(active_agents)

                gov_edge_index, gov_edge_weight = (
                    governance_engine.build_governance_graph(
                        len(active_agents)
                    )
                )
                # Remove edges referring to inactive agents

                mask = (
                    (gov_edge_index[0] < num_active)
                    &
                    (gov_edge_index[1] < num_active)
                )

                gov_edge_index = gov_edge_index[:, mask]
                if USE_GOVERNANCE_GNN:

                  governance_embedding = governance_gnn(
                      x,
                      gov_edge_index
                  )

                else:

                  governance_embedding = torch.zeros_like(
                      interaction_embedding
                  )

                # ====================================================
                # GRAPH FUSION
                # ====================================================

                  if USE_FUSION:

                      embeddings = fusion_module(
                          interaction_embedding,
                          governance_embedding
                      )

                  else:

                      embeddings = (
                          interaction_embedding
                          + governance_embedding
                      ) / 2

            else:

                embeddings = x

            # ====================================================
            # ACTION SELECTION
            # ====================================================

            # ====================================================
            # ACTION SELECTION
            # ====================================================

            actions = {}

            log_probs = []

            for idx, agent in enumerate(active_agents):

                if USE_GNN:

                    probs = policy_net(

                        interaction_embedding[idx],

                        governance_embedding[idx]

                    )

                else:

                    probs = policy_net(

                        embeddings[idx]

                    )

                dist = Categorical(probs)

                action = dist.sample()

                actions[agent] = action.item()

                log_probs.append(

                    dist.log_prob(action)

                )
            # ====================================================
            # BLOCKCHAIN VALIDATION
            # ====================================================
            if USE_BLOCKCHAIN:

                compliant = governance_engine.validate_actions(
                    actions
                )

                governance_engine.update_reputation(
                    actions,
                    compliant
                )

            else:

                compliant = 1

            constraint = 1 - compliant

            episode_violations += constraint

            governance_score = (
              governance_engine.governance_score()
              )
            # ====================================================
            # STEP ENVIRONMENT
            # ====================================================
            next_obs, rewards, terminations, truncations, infos = env.step(
              actions
            )

            reward_values = np.array(
              list(rewards.values()),
              dtype=np.float32
            )

            env_reward = np.mean(
              reward_values
           )

          # ====================================================
          # FAIRNESS
          # ====================================================

            fairness = compute_fairness(
              reward_values
            )

          # ====================================================
          # EXPLAINABILITY
          # ====================================================

            explainability = np.mean([

              -torch.exp(lp).item()
              * lp.item()

              for lp in log_probs

            ])

          # ====================================================
          # ACCOUNTABILITY
          # ====================================================

            accountability = float(
              compliant
            )

          # ====================================================
          # GOVERNANCE SCORE
          # ====================================================

            if USE_BLOCKCHAIN:

              governance_score = (
                  governance_engine.governance_score()
              )

            else:

              governance_score = 0.0

          # ====================================================
          # REWARD AUGMENTATION
          # ====================================================
            if USE_GOVERNANCE:

              augmented_reward = (

                  env_reward

                  + ALPHA * fairness

                  + BETA * explainability

                  + GAMMA_ACC * accountability

                  + DELTA * governance_score

                  - 5 * LAMBDA * constraint

              )

            else:

              augmented_reward = env_reward
              # ====================================================
              # TRAINING
              # ====================================================

              # ====================================================
              # TRAINING
              # ====================================================

            if USE_GNN:

                values = value_net(
                    interaction_embedding,
                    governance_embedding
                ).mean()

            else:

                values = value_net(
                    embeddings
                ).mean()

            reward_tensor = torch.tensor(
                augmented_reward,
                dtype=torch.float32
            )

            advantage = (
                reward_tensor
                - values.detach()
            )

            policy_loss = (
                -torch.stack(log_probs).mean()
                * advantage
            )

            value_loss = F.mse_loss(
                values,
                reward_tensor
            )

            total_loss = (
                policy_loss
                + 0.5 * value_loss
            )

            policy_optimizer.zero_grad()

            value_optimizer.zero_grad()

            if USE_GNN:

                interaction_optimizer.zero_grad()

                governance_optimizer.zero_grad()

                fusion_optimizer.zero_grad()

            total_loss.backward()

            policy_optimizer.step()

            value_optimizer.step()

            if USE_GNN:

                interaction_optimizer.step()

                governance_optimizer.step()

                fusion_optimizer.step()

            # ====================================================
            # UPDATE METRICS
            # ====================================================
            episode_reward += augmented_reward
            episode_fairness += fairness
            step_count += 1
            observations = next_obs

            # ====================================================
            # TERMINATION CHECK
            # ====================================================
            done = (

              len(env.agents) == 0

              or

              all(terminations.values())

              or

              all(truncations.values())

          )
            if done:

              break

      # ========================================================
      # STORE RESULTS
      # ========================================================

        reward_history.append(
          episode_reward
        )
        fairness_history.append(

            episode_fairness
            / max(step_count, 1)

          )

        violation_history.append(

          episode_violations
          / max(step_count, 1)

        )

    # ========================================================
    # LOGGING
    # ========================================================
        if episode % 10 == 0 and len(reward_history) > 0:

            print(
                f"{experiment_name} | Episode {episode}"
            )

            print(
                f"Reward: {reward_history[-1]:.3f}"
            )

            print(
                f"Fairness: {fairness_history[-1]:.3f}"
            )

            print(
                f"Violations: {violation_history[-1]:.3f}"
            )

            print("-" * 40)
    # ========================================================
    # SAVE RESULTS
    # ========================================================

    np.save(

        f"{env_name}_{experiment_name}_reward.npy",

        reward_history

    )

    np.save(

        f"{env_name}_{experiment_name}_fairness.npy",

        fairness_history

    )

    np.save(

        f"{env_name}_{experiment_name}_violations.npy",

        violation_history

    )

    # ========================================================
    # SAVE CSV
    # ========================================================

    pd.DataFrame({

        "Reward": reward_history,

        "Fairness": fairness_history,

        "Violations": violation_history

    }).to_csv(

        f"{env_name}_{experiment_name}_results.csv",

        index=False

    )

    # ========================================================
    # FINAL METRICS
    # ========================================================

    final_reward = np.mean(
        reward_history[-10:]
    )

    final_fairness = np.mean(
        fairness_history[-10:]
    )

    final_violations = np.mean(
        violation_history[-10:]
    )

    compliance = (
        1 - final_violations
    ) * 100

    return {

        "Environment": env_name,

        "Method": experiment_name,

        "Reward": final_reward,

        "Fairness": final_fairness,

        "Violations": final_violations,

        "Compliance": compliance

    }
    print(
    f"{experiment_name} "
    f"episodes collected = "
    f"{len(reward_history)}"
    )

# ============================================================
# EXPERIMENT CONFIGURATIONS
# ============================================================

EXPERIMENTS = [

    {

        "name": "MAPPO",

        "USE_GNN": False,

        "USE_BLOCKCHAIN": False,

        "USE_GOVERNANCE": False

    },

    {

        "name": "GNN-MARL",

        "USE_GNN": True,

        "USE_BLOCKCHAIN": False,

        "USE_GOVERNANCE": False

    },

    {

        "name": "ConstrainedRL",

        "USE_GNN": False,

        "USE_BLOCKCHAIN": True,

        "USE_GOVERNANCE": True

    },

    {

        "name": "Proposed",

        "USE_GNN": True,

        "USE_BLOCKCHAIN": True,

        "USE_GOVERNANCE": True

    }

]

# ============================================================
# RUN ALL EXPERIMENTS
# ============================================================

all_results = []

for env_name, env in ENVIRONMENTS.items():

    for exp in EXPERIMENTS:

        result = run_experiment(

            env_name=env_name,

            env=env,

            experiment_name=exp["name"],

            USE_GNN=exp["USE_GNN"],

            USE_BLOCKCHAIN=exp["USE_BLOCKCHAIN"],

            USE_GOVERNANCE=exp["USE_GOVERNANCE"]

        )

        all_results.append(result)
# ============================================================
# ABLATION STUDY CONFIGURATIONS
# ============================================================

ABLATIONS = [

    {
        "name": "Full-GGRL",
        "USE_INTERACTION": True,
        "USE_GOVERNANCE_GNN": True,
        "USE_BLOCKCHAIN": True,
        "USE_FUSION": True
    },

    {
        "name": "No-GovernanceGraph",
        "USE_INTERACTION": True,
        "USE_GOVERNANCE_GNN": False,
        "USE_BLOCKCHAIN": False,
        "USE_FUSION": False
    },

    {
        "name": "No-Blockchain",
        "USE_INTERACTION": True,
        "USE_GOVERNANCE_GNN": True,
        "USE_BLOCKCHAIN": False,
        "USE_FUSION": True
    },

    {
        "name": "No-Fusion",
        "USE_INTERACTION": True,
        "USE_GOVERNANCE_GNN": True,
        "USE_BLOCKCHAIN": True,
        "USE_FUSION": False
    }

]
# ============================================================
# CREATE FINAL RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.round(3)

print("\n================================================")

print("FINAL MULTI-ENVIRONMENT RESULTS")

print("================================================\n")

print(results_df)

# ============================================================
# ABLATION STUDY
# ============================================================

ablation_results = []

for config in ABLATIONS:

    result = run_experiment(

        env_name="Spread",

        env=simple_spread_v3.parallel_env(
            N=NUM_AGENTS,
            local_ratio=0.5,
            max_cycles=MAX_CYCLES,
            continuous_actions=False
        ),

        experiment_name=config["name"],

        USE_GNN=True,

        USE_BLOCKCHAIN=config["USE_BLOCKCHAIN"],

        USE_GOVERNANCE=True,

        USE_GOVERNANCE_GNN=config["USE_GOVERNANCE_GNN"],

        USE_FUSION=config["USE_FUSION"]

    )

    ablation_results.append(result)

ablation_df = pd.DataFrame(
    ablation_results
)

print("\nABLATION RESULTS")
print(ablation_df)

plt.figure(figsize=(8,5))

plt.bar(
    ablation_df["Method"],
    ablation_df["Reward"]
)

plt.ylabel("Average Reward")

plt.title(
    "Ablation Study of GGRL Components"
)

plt.tight_layout()

plt.savefig(
    "ablation_reward.png",
    dpi=300
)

plt.show()

# ============================================================
# SAVE FINAL RESULTS
# ============================================================

results_df.to_csv(

    "multi_environment_results.csv",

    index=False

)

print(
    "\nSaved multi_environment_results.csv"
)

# ============================================================
# BAR GRAPH
# ============================================================

pivot_df = results_df.pivot(

    index="Method",

    columns="Environment",

    values="Compliance"

)

pivot_df.plot(

    kind='bar',

    figsize=(10,6)

)

plt.ylabel("Compliance Score")

plt.title(

    "Governance Compliance Across Multiple Environments"

)

plt.grid(True)

plt.tight_layout()

plt.savefig(

    "multi_environment_comparison.png",

    dpi=300

)

plt.show()

# ============================================================
# LATEX TABLE
# ============================================================

latex_table = results_df.to_latex(

    index=False,

    float_format="%.3f"

)

with open(

    "results_table.tex",

    "w"

) as f:

    f.write(latex_table)

print(
    "\nSaved results_table.tex"
)

# ============================================================
# DOWNLOAD FILES
# ============================================================

from google.colab import files

files.download(
    "multi_environment_results.csv"
)

files.download(
    "multi_environment_comparison.png"
)

files.download(
    "results_table.tex"
)
