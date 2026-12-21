
"""
NEUROGUARD
Phase 4.7.4: Noise-Induced Prediction Collapse Diagnostic

Investigates:
1. Whether the decoder predicts only one class.
2. Whether predictions are identical across random seeds.
3. Whether LDA probabilities are saturating.
4. Whether prediction collapse occurs across all held-out runs.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. LOAD REPEATED-SEED RESULTS
# --------------------------------------------------

RESULTS_PATH = Path(
    "results/phase4_7_3_repeated_noise_trials.csv"
)

df = pd.read_csv(RESULTS_PATH)

noisy = df[df["seed"] >= 0].copy()

print("\n========== DATA VALIDATION ==========")

print("Noisy evaluations:", len(noisy))

print("Independent seeds:", noisy["seed"].nunique())

print("Noise levels:", sorted(noisy["noise_std_uv"].unique()))

print("=====================================")


# --------------------------------------------------
# 2. CHECK PREDICTED CLASS DISTRIBUTION
# --------------------------------------------------

print("\n========== PREDICTED CLASS DISTRIBUTION ==========")

for level in sorted(noisy["noise_std_uv"].unique()):

    subset = noisy[
        noisy["noise_std_uv"] == level
    ]

    print(f"\nNoise level: {level} µV")

    print(
        subset["noisy_prediction"]
        .value_counts()
        .sort_index()
    )

    print(
        "Predicted class proportions:"
    )

    print(
        subset["noisy_prediction"]
        .value_counts(normalize=True)
        .sort_index()
    )


# --------------------------------------------------
# 3. CHECK WHETHER PREDICTIONS CHANGE ACROSS SEEDS
# --------------------------------------------------

print("\n========== PREDICTION CONSISTENCY ==========")

for level in sorted(noisy["noise_std_uv"].unique()):

    subset = noisy[
        noisy["noise_std_uv"] == level
    ]

    prediction_matrix = subset.pivot(
        index="trial_index",
        columns="seed",
        values="noisy_prediction"
    )

    unique_predictions = (
        prediction_matrix.nunique(axis=1)
    )

    print(f"\nNoise level: {level} µV")

    print(
        "Trials with identical predictions "
        "across all seeds:",
        int((unique_predictions == 1).sum()),
        "/",
        len(unique_predictions)
    )

    print(
        "Mean number of unique predictions per trial:",
        round(unique_predictions.mean(), 3)
    )


# --------------------------------------------------
# 4. CHECK CLASS COLLAPSE BY HELD-OUT RUN
# --------------------------------------------------

print("\n========== PREDICTIONS BY RUN ==========")

for level in sorted(noisy["noise_std_uv"].unique()):

    print(f"\nNoise level: {level} µV")

    for run in sorted(noisy["run"].unique()):

        subset = noisy[
            (noisy["noise_std_uv"] == level)
            & (noisy["run"] == run)
        ]

        counts = (
            subset["noisy_prediction"]
            .value_counts()
            .sort_index()
        )

        print(
            f"Run {run}:",
            counts.to_dict()
        )


# --------------------------------------------------
# 5. INVESTIGATE CONFIDENCE SATURATION
# --------------------------------------------------

print("\n========== CONFIDENCE DISTRIBUTION ==========")

for level in sorted(noisy["noise_std_uv"].unique()):

    subset = noisy[
        noisy["noise_std_uv"] == level
    ]

    confidence = subset["confidence"]

    print(f"\nNoise level: {level} µV")

    print(
        "Confidence percentiles:"
    )

    print(
        np.percentile(
            confidence,
            [0, 5, 25, 50, 75, 95, 100]
        )
    )

    print(
        "Trials with confidence > 0.999:",
        int((confidence > 0.999).sum()),
        "/",
        len(confidence)
    )


# --------------------------------------------------
# 6. COMPARE CORRECT AND INCORRECT CONFIDENCE
# --------------------------------------------------

print("\n========== CONFIDENCE BY CORRECTNESS ==========")

for level in sorted(noisy["noise_std_uv"].unique()):

    subset = noisy[
        noisy["noise_std_uv"] == level
    ]

    print(f"\nNoise level: {level} µV")

    print(
        subset.groupby("correct")["confidence"]
        .agg(["count", "mean", "std", "min", "max"])
    )


# --------------------------------------------------
# 7. FINAL DIAGNOSTIC
# --------------------------------------------------

print("\n========== DIAGNOSTIC COMPLETE ==========")

print(
    "Review class distributions, prediction consistency, "
    "and confidence saturation above."
)

print("\nNeuroGuard Stage 4.7.4 complete!")
