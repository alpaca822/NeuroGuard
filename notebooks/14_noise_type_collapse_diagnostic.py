
"""
NEUROGUARD
Phase 4.7.6: Cross-Condition Prediction Collapse Diagnostic

Compares:
- Broadband noise
- 7-30 Hz band-limited noise

Investigates:
1. Predicted class distribution
2. Prediction consistency across seeds
3. Prediction distributions by held-out run
4. Agreement between noise conditions
"""

from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. LOAD RESULTS
# --------------------------------------------------

PATH = Path(
    "results/phase4_7_5_bandlimited_noise_trials.csv"
)

df = pd.read_csv(PATH)

noisy = df[
    df["seed"] >= 0
].copy()

print("\n========== DATA VALIDATION ==========")

print("Noisy evaluations:", len(noisy))

print("Noise types:", noisy["noise_type"].unique())

print("Independent seeds:", noisy["seed"].nunique())

print("=====================================")


# --------------------------------------------------
# 2. PREDICTED CLASS DISTRIBUTION
# --------------------------------------------------

print("\n========== CLASS DISTRIBUTION ==========")

for noise_type in sorted(noisy["noise_type"].unique()):

    for level in sorted(noisy["noise_std_uv"].unique()):

        subset = noisy[
            (noisy["noise_type"] == noise_type)
            & (noisy["noise_std_uv"] == level)
        ]

        counts = (
            subset["noisy_prediction"]
            .value_counts()
            .reindex([1, 2], fill_value=0)
        )

        print(
            f"\n{noise_type} | {level} µV"
        )

        print("Left predictions:", counts[1])

        print("Right predictions:", counts[2])

        print(
            "Left prediction fraction:",
            round(counts[1] / len(subset), 4)
        )


# --------------------------------------------------
# 3. PREDICTION CONSISTENCY ACROSS SEEDS
# --------------------------------------------------

print("\n========== SEED CONSISTENCY ==========")

for noise_type in sorted(noisy["noise_type"].unique()):

    for level in sorted(noisy["noise_std_uv"].unique()):

        subset = noisy[
            (noisy["noise_type"] == noise_type)
            & (noisy["noise_std_uv"] == level)
        ]

        prediction_matrix = subset.pivot(
            index="trial_index",
            columns="seed",
            values="noisy_prediction"
        )

        unique_predictions = (
            prediction_matrix.nunique(axis=1)
        )

        print(
            f"\n{noise_type} | {level} µV"
        )

        print(
            "Trials with identical predictions:",
            int((unique_predictions == 1).sum()),
            "/",
            len(unique_predictions)
        )

        print(
            "Average unique predictions per trial:",
            round(unique_predictions.mean(), 3)
        )


# --------------------------------------------------
# 4. PREDICTIONS BY HELD-OUT RUN
# --------------------------------------------------

print("\n========== RUN-LEVEL DISTRIBUTION ==========")

for noise_type in sorted(noisy["noise_type"].unique()):

    for level in sorted(noisy["noise_std_uv"].unique()):

        print(
            f"\n{noise_type} | {level} µV"
        )

        subset = noisy[
            (noisy["noise_type"] == noise_type)
            & (noisy["noise_std_uv"] == level)
        ]

        for run in sorted(subset["run"].unique()):

            run_data = subset[
                subset["run"] == run
            ]

            counts = (
                run_data["noisy_prediction"]
                .value_counts()
                .reindex([1, 2], fill_value=0)
            )

            print(
                f"Run {run}:",
                {
                    "left": int(counts[1]),
                    "right": int(counts[2])
                }
            )


# --------------------------------------------------
# 5. DIRECT BROADBAND VS BAND-LIMITED AGREEMENT
# --------------------------------------------------

print("\n========== CROSS-CONDITION AGREEMENT ==========")

broadband = noisy[
    noisy["noise_type"] == "broadband"
][[
    "seed",
    "noise_std_uv",
    "trial_index",
    "noisy_prediction"
]]

bandlimited = noisy[
    noisy["noise_type"] == "band_limited"
][[
    "seed",
    "noise_std_uv",
    "trial_index",
    "noisy_prediction"
]]

comparison = broadband.merge(
    bandlimited,
    on=[
        "seed",
        "noise_std_uv",
        "trial_index"
    ],
    suffixes=("_broadband", "_bandlimited"),
    validate="one_to_one"
)

comparison["predictions_agree"] = (
    comparison["noisy_prediction_broadband"]
    ==
    comparison["noisy_prediction_bandlimited"]
)

for level in sorted(comparison["noise_std_uv"].unique()):

    subset = comparison[
        comparison["noise_std_uv"] == level
    ]

    agreement = subset["predictions_agree"].mean()

    print(
        f"{level} µV prediction agreement:",
        round(agreement, 4)
    )


# --------------------------------------------------
# 6. FINAL CHECK
# --------------------------------------------------

print("\n========== FINAL VALIDATION ==========")

expected = (
    2
    * 20
    * 4
    * 45
)

print("Expected noisy evaluations:", expected)

print("Actual noisy evaluations:", len(noisy))

assert len(noisy) == expected

assert len(comparison) == expected // 2

print("\nAll validation checks passed.")

print("\nNEUROGUARD STAGE 4.7.6 COMPLETE!")
