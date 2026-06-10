# ============================================================
# 5-SEED EVALUATION
# ============================================================

seed_results = []

for seed in SEEDS:

    print("\n================================")
    print(f"Running Seed {seed}")
    print("================================")

    set_seed(seed)

    result = run_experiment(

        env_name="Spread",

        env=simple_spread_v3.parallel_env(
            N=NUM_AGENTS,
            local_ratio=0.5,
            max_cycles=MAX_CYCLES,
            continuous_actions=False
        ),

        experiment_name=f"Proposed_Seed_{seed}",

        USE_GNN=True,

        USE_BLOCKCHAIN=True,

        USE_GOVERNANCE=True,

        USE_GOVERNANCE_GNN=True,

        USE_FUSION=True

    )

    result["Seed"] = seed

    seed_results.append(result)

seed_df = pd.DataFrame(seed_results)

print("\n================================================")
print("5-SEED RESULTS")
print("================================================")
print(seed_df)


# ============================================================
# STATISTICAL ANALYSIS
# ============================================================

reward_mean = seed_df["Reward"].mean()
reward_std = seed_df["Reward"].std()

fairness_mean = seed_df["Fairness"].mean()
fairness_std = seed_df["Fairness"].std()

compliance_mean = seed_df["Compliance"].mean()
compliance_std = seed_df["Compliance"].std()

print("\n================================================")
print("MEAN ± STD")
print("================================================")

print(
    f"Reward: {reward_mean:.3f} ± {reward_std:.3f}"
)

print(
    f"Fairness: {fairness_mean:.3f} ± {fairness_std:.3f}"
)

print(
    f"Compliance: {compliance_mean:.3f} ± {compliance_std:.3f}"
)
seed_df.to_csv(
    "five_seed_results.csv",
    index=False
)

print("Saved five_seed_results.csv")

