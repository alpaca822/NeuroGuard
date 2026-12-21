
"""
NEUROGUARD
Phase 4.8.4: Prediction-Collapse Monitoring

Purpose:
Identify batches in which an EEG decoder becomes
overconfident while disproportionately predicting
one class.

Uses existing repeated-noise experiment results.

The collapse warning uses:
1. Dominant predicted-class proportion
2. Mean prediction confidence

True labels are used only for post-hoc evaluation.

This is an experimental batch-level warning,
not a clinically validated safety mechanism.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import balanced_accuracy_score


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

INPUT_PATH = Path(
    "results/phase4_7_3_repeated_noise_trials.csv"
)

RESULTS_DIR = Path("results")
FIGURE_DIR = Path("figures")

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Initial engineering heuristics.
# These are exploratory thresholds, not clinical limits.

DOMINANT_CLASS_THRESHOLD = 0.90
HIGH_CONFIDENCE_THRESHOLD = 0.95

# Used only to evaluate whether a batch
# experienced substantial decoding degradation.

DEGRADED_BALANCED_ACCURACY = 0.55


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading repeated-noise experiment results...")

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "seed",
    "noise_std_uv",
    "trial_index",
    "run",
    "true_label",
    "clean_prediction",
    "noisy_prediction",
    "correct",
    "prediction_changed",
    "confidence"
]

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

if df[required_columns].isna().any().any():
    raise ValueError(
        "Missing values detected in required columns."
    )

print("\n========== DATA INFORMATION ==========")

print("Total observations:", len(df))

print(
    "Noise levels:",
    sorted(df["noise_std_uv"].unique())
)

print(
    "Independent noise seeds:",
    df.loc[
        df["noise_std_uv"] > 0,
        "seed"
    ].nunique()
)

print("======================================")


# --------------------------------------------------
# 3. VALIDATE EXPERIMENT STRUCTURE
# --------------------------------------------------

print("\nValidating experiment structure...")

if df.duplicated(
    subset=[
        "noise_std_uv",
        "seed",
        "trial_index"
    ]
).any():

    raise ValueError(
        "Duplicate trial observations detected."
    )

if not df["noisy_prediction"].isin([1, 2]).all():

    raise ValueError(
        "Unexpected predicted class detected."
    )

if not df["true_label"].isin([1, 2]).all():

    raise ValueError(
        "Unexpected true class detected."
    )

if not df["confidence"].between(0, 1).all():

    raise ValueError(
        "Confidence values outside expected range."
    )


# --------------------------------------------------
# 4. CALCULATE BATCH-LEVEL METRICS
# --------------------------------------------------

print("\nCalculating batch-level reliability metrics...")

batch_records = []

group_columns = [
    "noise_std_uv",
    "seed"
]

for (noise_level, seed), group in df.groupby(
    group_columns,
    sort=True
):

    y_true = group[
        "true_label"
    ].astype(int)

    y_pred = group[
        "noisy_prediction"
    ].astype(int)

    confidence = group[
        "confidence"
    ].astype(float)

    correct = group[
        "correct"
    ].astype(int)

    # ----------------------------------------------
    # PREDICTION DISTRIBUTION
    # ----------------------------------------------

    class_counts = y_pred.value_counts()

    dominant_class = int(
        class_counts.idxmax()
    )

    dominant_fraction = float(
        class_counts.max() / len(group)
    )

    class1_fraction = float(
        (y_pred == 1).mean()
    )

    class2_fraction = float(
        (y_pred == 2).mean()
    )

    # ----------------------------------------------
    # CONFIDENCE METRICS
    # ----------------------------------------------

    mean_confidence = float(
        confidence.mean()
    )

    median_confidence = float(
        confidence.median()
    )

    high_confidence_fraction = float(
        (confidence >= 0.99).mean()
    )

    # ----------------------------------------------
    # HIGH-CONFIDENCE ERRORS
    # ----------------------------------------------

    high_confidence_wrong = (
        (confidence >= 0.99)
        & (correct == 0)
    )

    high_confidence_wrong_count = int(
        high_confidence_wrong.sum()
    )

    high_confidence_wrong_fraction = float(
        high_confidence_wrong.mean()
    )

    # ----------------------------------------------
    # PREDICTION STABILITY
    # ----------------------------------------------

    prediction_flip_rate = float(
        group["prediction_changed"].mean()
    )

    # ----------------------------------------------
    # POST-HOC PERFORMANCE
    # ----------------------------------------------

    accuracy = float(
        correct.mean()
    )

    balanced_accuracy = float(
        balanced_accuracy_score(
            y_true,
            y_pred
        )
    )

    # ----------------------------------------------
    # COLLAPSE WARNING
    # ----------------------------------------------

    # This warning does not use true labels.
    #
    # It identifies a batch where:
    # - One predicted class dominates at least 90%
    # - Mean confidence is at least 95%

    collapse_flag = (
        dominant_fraction >= DOMINANT_CLASS_THRESHOLD
        and
        mean_confidence >= HIGH_CONFIDENCE_THRESHOLD
    )

    # This label is only for evaluating the warning.
    # It is NOT an input to the warning itself.

    degraded_batch = (
        balanced_accuracy
        <= DEGRADED_BALANCED_ACCURACY
    )

    batch_records.append({

        "noise_std_uv": int(noise_level),

        "seed": int(seed),

        "n_trials": len(group),

        "dominant_class": dominant_class,

        "dominant_class_fraction": dominant_fraction,

        "class1_fraction": class1_fraction,

        "class2_fraction": class2_fraction,

        "mean_confidence": mean_confidence,

        "median_confidence": median_confidence,

        "high_confidence_fraction": high_confidence_fraction,

        "high_confidence_wrong_count": (
            high_confidence_wrong_count
        ),

        "high_confidence_wrong_fraction": (
            high_confidence_wrong_fraction
        ),

        "prediction_flip_rate": prediction_flip_rate,

        "accuracy": accuracy,

        "balanced_accuracy": balanced_accuracy,

        "collapse_flag": int(collapse_flag),

        "degraded_batch": int(degraded_batch)

    })


batch_df = pd.DataFrame(
    batch_records
)

print(
    "Total batches evaluated:",
    len(batch_df)
)


# --------------------------------------------------
# 5. SUMMARIZE RESULTS BY NOISE LEVEL
# --------------------------------------------------

print("\nSummarizing prediction-collapse results...")

summary_records = []

for noise_level, group in batch_df.groupby(
    "noise_std_uv",
    sort=True
):

    degraded = group[
        group["degraded_batch"] == 1
    ]

    non_degraded = group[
        group["degraded_batch"] == 0
    ]

    collapse_detection_rate = (
        float(degraded["collapse_flag"].mean())
        if len(degraded) > 0
        else np.nan
    )

    false_alarm_rate = (
        float(non_degraded["collapse_flag"].mean())
        if len(non_degraded) > 0
        else np.nan
    )

    summary_records.append({

        "noise_std_uv": int(noise_level),

        "batches": len(group),

        "mean_accuracy": group["accuracy"].mean(),

        "mean_balanced_accuracy": (
            group["balanced_accuracy"].mean()
        ),

        "mean_dominant_class_fraction": (
            group["dominant_class_fraction"].mean()
        ),

        "mean_confidence": (
            group["mean_confidence"].mean()
        ),

        "mean_high_confidence_wrong_fraction": (
            group["high_confidence_wrong_fraction"].mean()
        ),

        "mean_prediction_flip_rate": (
            group["prediction_flip_rate"].mean()
        ),

        "collapse_flag_rate": (
            group["collapse_flag"].mean()
        ),

        "degraded_batches": len(degraded),

        "collapse_detection_rate": (
            collapse_detection_rate
        ),

        "false_alarm_rate": false_alarm_rate

    })


summary_df = pd.DataFrame(
    summary_records
)


# --------------------------------------------------
# 6. DISPLAY CLEAN BASELINE
# --------------------------------------------------

print("\n========== CLEAN BASELINE ==========")

clean_baseline = batch_df[
    batch_df["noise_std_uv"] == 0
]

if len(clean_baseline) != 1:

    raise ValueError(
        "Expected exactly one clean baseline batch."
    )

print(
    clean_baseline.to_string(index=False)
)


# --------------------------------------------------
# 7. DISPLAY BATCH RESULTS
# --------------------------------------------------

print(
    "\n========== INDIVIDUAL BATCH RESULTS =========="
)

print(
    batch_df.to_string(index=False)
)


# --------------------------------------------------
# 8. DISPLAY NOISE SUMMARY
# --------------------------------------------------

print(
    "\n========== COLLAPSE MONITOR SUMMARY =========="
)

print(
    summary_df.to_string(index=False)
)

print(
    "\n=============================================="
)


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

batch_path = (
    RESULTS_DIR
    / "phase4_8_4_prediction_collapse_batches.csv"
)

summary_path = (
    RESULTS_DIR
    / "phase4_8_4_prediction_collapse_summary.csv"
)

batch_df.to_csv(
    batch_path,
    index=False
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\nSaved batch results:", batch_path)

print("\nSaved summary:", summary_path)


# --------------------------------------------------
# 10. VISUALIZE RESULTS
# --------------------------------------------------

print("\nGenerating collapse-monitor visualization...")

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)

# ----------------------------------------------
# Collapse warning rate
# ----------------------------------------------

axes[0].plot(
    summary_df["noise_std_uv"],
    summary_df["collapse_flag_rate"],
    marker="o",
    label="Collapse warning rate"
)

axes[0].set_title(
    "Prediction-Collapse Warning Rate"
)

axes[0].set_xlabel(
    "Added noise standard deviation (µV)"
)

axes[0].set_ylabel(
    "Fraction of batches flagged"
)

axes[0].set_ylim(0, 1)

axes[0].grid(alpha=0.3)

axes[0].legend()


# ----------------------------------------------
# Confidence and dominant class
# ----------------------------------------------

axes[1].plot(
    summary_df["noise_std_uv"],
    summary_df["mean_confidence"],
    marker="o",
    label="Mean confidence"
)

axes[1].plot(
    summary_df["noise_std_uv"],
    summary_df["mean_dominant_class_fraction"],
    marker="s",
    label="Dominant class fraction"
)

axes[1].axhline(
    HIGH_CONFIDENCE_THRESHOLD,
    linestyle="--",
    label="Confidence warning threshold"
)

axes[1].axhline(
    DOMINANT_CLASS_THRESHOLD,
    linestyle=":",
    label="Class dominance threshold"
)

axes[1].set_title(
    "Confidence and Prediction Concentration"
)

axes[1].set_xlabel(
    "Added noise standard deviation (µV)"
)

axes[1].set_ylabel(
    "Fraction / confidence"
)

axes[1].set_ylim(0, 1.05)

axes[1].grid(alpha=0.3)

axes[1].legend()


plt.suptitle(
    "NeuroGuard: Prediction-Collapse Monitoring"
)

plt.tight_layout()

figure_path = (
    FIGURE_DIR
    / "phase4_8_4_prediction_collapse.png"
)

plt.savefig(
    figure_path,
    dpi=150
)

plt.show()

print("\nSaved visualization:", figure_path)


# --------------------------------------------------
# 11. FINAL VALIDATION
# --------------------------------------------------

print("\n========== FINAL VALIDATION ==========")

expected_batches = df.groupby(
    group_columns
).ngroups

actual_batches = len(batch_df)

print("Expected batches:", expected_batches)

print("Actual batches:", actual_batches)

print(
    "Clean baseline batches:",
    len(clean_baseline)
)

print(
    "Noisy batches:",
    len(batch_df) - len(clean_baseline)
)

assert actual_batches == expected_batches

assert (batch_df["n_trials"] == 45).all()

assert batch_df["collapse_flag"].isin([0, 1]).all()

assert batch_df["degraded_batch"].isin([0, 1]).all()

assert summary_df[
    "collapse_flag_rate"
].between(0, 1).all()

assert summary_df[
    "mean_confidence"
].between(0, 1).all()

print("\nAll validation checks passed.")

print(
    "\nNEUROGUARD STAGE 4.8.4 COMPLETE!"
)
