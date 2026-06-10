
# ============================================================
# ALPHA SENSITIVITY ANALYSIS
# ============================================================

ALPHA_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

alpha_results = []
for alpha in ALPHA_VALUES:

    print("\n================================")
    print(f"Running ALPHA = {alpha}")
    print("================================")

    # Temporarily change ALPHA
    ALPHA = alpha

    result = run_experiment(

        env_name="Spread",

        env=simple_spread_v3.parallel_env(
            N=NUM_AGENTS,
            local_ratio=0.5,
            max_cycles=MAX_CYCLES,
            continuous_actions=False
        ),

        experiment_name=f"Alpha_{alpha}",

        USE_GNN=True,

        USE_BLOCKCHAIN=True,

        USE_GOVERNANCE=True,

        USE_GOVERNANCE_GNN=True,

        USE_FUSION=True

    )

    result["Alpha"] = alpha

    alpha_results.append(result)

alpha_df = pd.DataFrame(alpha_results)

print(alpha_df)

plt.figure(figsize=(6,4))

plt.plot(
    alpha_df["Alpha"],
    alpha_df["Reward"],
    marker='o'
)

plt.xlabel("Fairness Weight (α)")
plt.ylabel("Reward")
plt.title("Reward Sensitivity to α")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "reward_vs_alpha.png",
    dpi=300
)

plt.show()


plt.figure(figsize=(6,4))

plt.plot(
    alpha_df["Alpha"],
    alpha_df["Fairness"],
    marker='o'
)

plt.xlabel("Fairness Weight (α)")
plt.ylabel("Fairness")
plt.title("Fairness Sensitivity to α")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "fairness_vs_alpha.png",
    dpi=300
)

plt.show()


LAMBDA_VALUES = [0.1, 0.3, 0.5, 0.7, 1.0]

lambda_results = []
for lam in LAMBDA_VALUES:

    LAMBDA = lam

    result = run_experiment(
        env_name="Spread",
        env=simple_spread_v3.parallel_env(
            N=NUM_AGENTS,
            local_ratio=0.5,
            max_cycles=MAX_CYCLES,
            continuous_actions=False
        ),
        experiment_name=f"Lambda_{lam}",
        USE_GNN=True,
        USE_BLOCKCHAIN=True,
        USE_GOVERNANCE=True,
        USE_GOVERNANCE_GNN=True,
        USE_FUSION=True
    )

    result["Lambda"] = lam

    lambda_results.append(result)

lambda_df = pd.DataFrame(lambda_results)

plt.figure(figsize=(6,4))

plt.plot(
    lambda_df["Lambda"],
    lambda_df["Compliance"],
    marker='o'
)

plt.xlabel("Violation Penalty (λ)")
plt.ylabel("Compliance (%)")
plt.title("Compliance Sensitivity to λ")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "compliance_vs_lambda.png",
    dpi=300
)

plt.show()
