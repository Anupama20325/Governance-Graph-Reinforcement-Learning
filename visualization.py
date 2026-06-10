
# ============================================================
# CONVERGENCE CURVE
# ============================================================

import numpy as np
import matplotlib.pyplot as plt

plt.figure(figsize=(10,6))

methods = [
    "MAPPO",
    "GNN-MARL",
    "ConstrainedRL",
    "Proposed"
]

env_name = "Spread"

for method in methods:

    rewards = np.load(
        f"{env_name}_{method}_reward.npy"
    )

    window = 10

    smooth_rewards = np.convolve(
        rewards,
        np.ones(window)/window,
        mode='valid'
    )

    plt.plot(
        smooth_rewards,
        label=method,
        linewidth=4
    )

plt.xlabel("Episode")
plt.ylabel("Average Reward")

plt.title(
    "Training Convergence in Spread Environment"
)

plt.legend()

plt.grid(
    True,
    linestyle='--',
    alpha=0.5
)

plt.tight_layout()

plt.savefig(
    "convergence_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# HYPERPARAMETER SENSITIVITY DATA
# ============================================================

heatmap_data = pd.DataFrame({

    "Compliance":[
        95.50,
        96.00,
        97.75,
        96.00,
        95.75
    ]

},

index=[
    "λ = 0.1",
    "λ = 0.3",
    "λ = 0.5",
    "λ = 0.7",
    "λ = 1.0"
])
# ============================================================
# NORMALIZATION
# ============================================================

normalized_data = (
    heatmap_data
    - heatmap_data.min()
) / (
    heatmap_data.max()
    - heatmap_data.min()
)

# ============================================================
# HEATMAP
# ============================================================

plt.figure(figsize=(8,5))

sns.heatmap(

    normalized_data,

    annot=heatmap_data.round(3),

    fmt="",

    cmap="viridis",

    linewidths=0.5,

    cbar_kws={
        "label":"Normalized Performance"
    }

)

plt.title(
    "Hyperparameter Sensitivity Analysis of Fairness Weight (α)"
)

plt.ylabel("Fairness Weight (α)")
plt.xlabel("Evaluation Metrics")

plt.tight_layout()

plt.savefig(
    "alpha_sensitivity_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
