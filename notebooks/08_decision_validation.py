
"""
NEUROGUARD
Stage 4.6: Decision Engine Validation

Experiments:
1. Confidence threshold sensitivity
2. Safety mechanism ablation
3. Three-state ACCEPT / REVIEW / ABSTAIN evaluation

Uses existing out-of-fold evaluation results.
Threshold comparisons are exploratory, not independent validation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

RESULTS_DIR = Path("results")
FIGURE_DIR = Path("figures")

RESULTS_DIR.mkdir(exist_ok=True)
FIGURE_DIR.mkdir(exist_ok=True)

CURRENT_THRESHOLD = 0.70

CONFIDENCE_THRESHOLDS = [
    round(x, 2) for x in np.arange(0.50, 0.951, 0.05)
]

EXPECTED_TRIALS = 45


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading NeuroGuard evaluation datasets...")

confidence = pd.read_csv(
    RESULTS_DIR / "phase4_oof_confidence.csv"
)

quality = pd.read_csv(
    RESULTS_DIR / "phase4_signal_quality.csv"
)

anomaly = pd.read_csv(
    RESULTS_DIR / "phase4_oof_anomaly.csv"
)

temporal = pd.read_csv(
    RESULTS_DIR / "phase4_temporal_trial_results.csv"
)


# --------------------------------------------------
# 3. CHECK DATA INTEGRITY
# --------------------------------------------------

datasets = {
    "confidence": confidence,
    "quality": quality,
    "anomaly": anomaly,
    "temporal": temporal
}

for name, df in datasets.items():

    if df["trial_index"].duplicated().any():
        raise ValueError(
            f"Duplicate trial indices in {name}."
        )

    print(f"{name}: {len(df)} unique trials")


# Convert boolean columns safely.
def parse_boolean(series, column_name):

    if pd.api.types.is_bool_dtype(series):
        return series

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False
    }

    result = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(mapping)
    )

    if result.isna().any():
        raise ValueError(
            f"Invalid boolean values in {column_name}."
        )

    return result


quality["finite_values"] = parse_boolean(
    quality["finite_values"],
    "finite_values"
)


# --------------------------------------------------
# 4. MERGE ALL EVALUATION DATA
# --------------------------------------------------

print("\nMerging evaluation datasets...")

merged = confidence[
    [
        "trial_index",
        "run",
        "true_label",
        "predicted_label",
        "confidence",
        "correct"
    ]
].merge(
    quality[
        [
            "trial_index",
            "run",
            "true_label",
            "finite_values",
            "flat_channel_count",
            "quality_status"
        ]
    ],
    on="trial_index",
    suffixes=("_decoder", "_quality"),
    validate="one_to_one"
)

merged = merged.merge(
    anomaly[
        [
            "trial_index",
            "run",
            "anomaly_flag"
        ]
    ],
    on="trial_index",
    validate="one_to_one"
)

merged = merged.merge(
    temporal[
        [
            "trial_index",
            "run",
            "true_label",
            "majority_prediction",
            "consistency_score",
            "temporally_stable"
        ]
    ],
    on="trial_index",
    suffixes=("", "_temporal"),
    validate="one_to_one"
)


if len(merged) != EXPECTED_TRIALS:
    raise ValueError(
        f"Expected {EXPECTED_TRIALS} trials, "
        f"found {len(merged)}."
    )


# Verify that the different datasets refer to
# the same recording run and true class.

assert (
    merged["run_decoder"] == merged["run_quality"]
).all()

assert (
    merged["run_decoder"] == merged["run"]
).all()

assert (
    merged["run_decoder"] == merged["run_temporal"]
).all()

assert (
    merged["true_label_decoder"]
    == merged["true_label_quality"]
).all()

assert (
    merged["true_label_decoder"]
    == merged["true_label"]
).all()


merged["true_label"] = merged["true_label_decoder"]

merged["correct"] = merged["correct"].astype(int)

print("Merged successfully:", len(merged), "trials")


# --------------------------------------------------
# 5. RECONSTRUCT SAFETY CONDITIONS
# --------------------------------------------------

merged["confidence_pass"] = (
    merged["confidence"] >= CURRENT_THRESHOLD
)

merged["quality_pass"] = (
    merged["finite_values"]
    &
    (merged["flat_channel_count"] == 0)
    &
    (
        merged["quality_status"]
        == "PASS_INITIAL_CHECKS"
    )
)

merged["temporal_pass"] = (
    (merged["temporally_stable"] == 1)
    &
    (
        merged["majority_prediction"]
        == merged["predicted_label"]
    )
)

merged["anomaly_flag"] = (
    merged["anomaly_flag"].astype(int)
)

merged["anomaly_review"] = (
    merged["anomaly_flag"] == 1
)

correct = merged["correct"].to_numpy() == 1

total = len(merged)

baseline_accuracy = correct.mean()


# --------------------------------------------------
# 6. METRIC CALCULATION FUNCTION
# --------------------------------------------------

def evaluate_policy(name, accept_mask, review_mask=None):

    accept_mask = np.asarray(
        accept_mask, dtype=bool
    )

    if review_mask is None:
        review_mask = np.zeros(total, dtype=bool)

    else:
        review_mask = np.asarray(
            review_mask, dtype=bool
        )

    if np.any(accept_mask & review_mask):
        raise ValueError(
            "A trial cannot be ACCEPT and REVIEW simultaneously."
        )

    abstain_mask = ~(accept_mask | review_mask)

    accepted_count = int(accept_mask.sum())
    review_count = int(review_mask.sum())
    abstained_count = int(abstain_mask.sum())

    correct_accepted = int(
        correct[accept_mask].sum()
    )

    incorrect_accepted = (
        accepted_count - correct_accepted
    )

    selective_accuracy = (
        correct_accepted / accepted_count
        if accepted_count > 0
        else np.nan
    )

    return {

        "policy": name,

        "accepted": accepted_count,

        "review": review_count,

        "abstained": abstained_count,

        "coverage": accepted_count / total,

        "review_rate": review_count / total,

        "abstention_rate": abstained_count / total,

        "selective_accuracy": selective_accuracy,

        "incorrect_accepted": incorrect_accepted,

        "incorrect_accepted_rate": (
            incorrect_accepted / accepted_count
            if accepted_count > 0
            else np.nan
        ),

        "correct_abstained": int(
            correct[abstain_mask].sum()
        ),

        "baseline_accuracy": baseline_accuracy

    }


# --------------------------------------------------
# 7. EXPERIMENT A:
# CONFIDENCE THRESHOLD SENSITIVITY
# --------------------------------------------------

print("\n====================================")
print("EXPERIMENT A: CONFIDENCE THRESHOLDS")
print("====================================")

threshold_results = []

for threshold in CONFIDENCE_THRESHOLDS:

    confidence_pass = (
        merged["confidence"] >= threshold
    )

    # Keep the quality and temporal requirements
    # fixed while varying the confidence threshold.

    accept = (
        confidence_pass
        &
        merged["quality_pass"]
        &
        merged["temporal_pass"]
    )

    metrics = evaluate_policy(
        f"Threshold {threshold:.2f}",
        accept
    )

    metrics["threshold"] = threshold

    threshold_results.append(metrics)

    print(
        f"Threshold: {threshold:.2f} | "
        f"Coverage: {metrics['coverage']:.3f} | "
        f"Selective accuracy: "
        f"{metrics['selective_accuracy']:.3f}"
        if np.isfinite(metrics["selective_accuracy"])
        else f"Threshold: {threshold:.2f} | "
             f"Coverage: {metrics['coverage']:.3f} | "
             "Selective accuracy: N/A"
    )


threshold_df = pd.DataFrame(threshold_results)

threshold_df.to_csv(
    RESULTS_DIR / "phase4_threshold_sensitivity.csv",
    index=False
)


# --------------------------------------------------
# 8. EXPERIMENT B:
# SAFETY MECHANISM ABLATION
# --------------------------------------------------

print("\n====================================")
print("EXPERIMENT B: SAFETY ABLATION")
print("====================================")

confidence_pass = merged["confidence_pass"].to_numpy()

quality_pass = merged["quality_pass"].to_numpy()

temporal_pass = merged["temporal_pass"].to_numpy()

anomaly_flag = merged["anomaly_review"].to_numpy()


# Current three mandatory safety conditions.
current_policy = (
    confidence_pass
    &
    quality_pass
    &
    temporal_pass
)


policies = [

    (
        "Baseline: no filtering",
        np.ones(total, dtype=bool),
        None
    ),

    (
        "Quality only",
        quality_pass,
        None
    ),

    (
        "Confidence only",
        confidence_pass,
        None
    ),

    (
        "Temporal only",
        temporal_pass,
        None
    ),

    (
        "Confidence + temporal",
        confidence_pass & temporal_pass,
        None
    ),

    (
        "All three mandatory checks",
        current_policy,
        None
    ),

    # Three-state system:
    # Anomaly-flagged otherwise-acceptable trials
    # are sent for REVIEW.

    (
        "Three-state: anomaly REVIEW",
        current_policy & ~anomaly_flag,
        current_policy & anomaly_flag
    ),

    # Additional sensitivity experiment:
    # Treat anomaly flags as outright rejection.
    # This is NOT the current NeuroGuard policy.

    (
        "Sensitivity: anomaly blocks",
        current_policy & ~anomaly_flag,
        None
    )

]


ablation_results = []

for name, accept, review in policies:

    metrics = evaluate_policy(
        name,
        accept,
        review
    )

    ablation_results.append(metrics)

    print("\n", name)

    print("Accepted:", metrics["accepted"])
    print("Review:", metrics["review"])
    print("Abstained:", metrics["abstained"])

    print(
        "Coverage:",
        round(metrics["coverage"], 3)
    )

    print(
        "Selective accuracy:",
        round(metrics["selective_accuracy"], 3)
        if np.isfinite(metrics["selective_accuracy"])
        else "N/A"
    )


ablation_df = pd.DataFrame(ablation_results)

ablation_df.to_csv(
    RESULTS_DIR / "phase4_ablation_results.csv",
    index=False
)


# --------------------------------------------------
# 9. EXPERIMENT C:
# THREE-STATE DECISION ANALYSIS
# --------------------------------------------------

print("\n====================================")
print("EXPERIMENT C: THREE-STATE DECISIONS")
print("====================================")

three_state = np.full(
    total,
    "ABSTAIN",
    dtype=object
)

three_state[
    current_policy & ~anomaly_flag
] = "ACCEPT"

three_state[
    current_policy & anomaly_flag
] = "REVIEW"

merged["three_state_decision"] = three_state

print(
    pd.Series(three_state)
    .value_counts()
    .reindex(
        ["ACCEPT", "REVIEW", "ABSTAIN"],
        fill_value=0
    )
)

merged.to_csv(
    RESULTS_DIR / "phase4_validation_trial_data.csv",
    index=False
)


# --------------------------------------------------
# 10. VISUALIZATION A:
# THRESHOLD SENSITIVITY
# --------------------------------------------------

print("\nGenerating threshold visualizations...")

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5)
)

# Coverage versus selective accuracy.

valid = threshold_df[
    threshold_df["selective_accuracy"].notna()
]

axes[0].plot(
    valid["coverage"],
    valid["selective_accuracy"],
    marker="o"
)

for _, row in valid.iterrows():

    axes[0].annotate(
        f'{row["threshold"]:.2f}',
        (
            row["coverage"],
            row["selective_accuracy"]
        ),
        xytext=(5, 5),
        textcoords="offset points"
    )

axes[0].set_title(
    "Coverage vs. Selective Accuracy"
)

axes[0].set_xlabel("Coverage")

axes[0].set_ylabel("Selective accuracy")

axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1)

axes[0].grid(alpha=0.3)


# Threshold versus performance.

axes[1].plot(
    threshold_df["threshold"],
    threshold_df["coverage"],
    marker="o",
    label="Coverage"
)

axes[1].plot(
    threshold_df["threshold"],
    threshold_df["selective_accuracy"],
    marker="s",
    label="Selective accuracy"
)

axes[1].set_title(
    "Effect of Confidence Threshold"
)

axes[1].set_xlabel("Confidence threshold")

axes[1].set_ylabel("Metric value")

axes[1].set_ylim(0, 1)

axes[1].legend()

axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "phase4_threshold_sensitivity.png",
    dpi=150
)

plt.show()


# --------------------------------------------------
# 11. VISUALIZATION B:
# POLICY ABLATION
# --------------------------------------------------

print("\nGenerating ablation visualization...")

fig, axes = plt.subplots(
    1, 2, figsize=(15, 7)
)

labels = ablation_df["policy"]

positions = np.arange(len(labels))

axes[0].barh(
    positions,
    ablation_df["coverage"]
)

axes[0].set_yticks(positions)
axes[0].set_yticklabels(labels)

axes[0].set_xlim(0, 1)

axes[0].set_xlabel("Coverage")

axes[0].set_title(
    "Coverage by Safety Policy"
)

axes[0].grid(
    axis="x",
    alpha=0.3
)


axes[1].barh(
    positions,
    ablation_df["selective_accuracy"]
)

axes[1].set_yticks(positions)
axes[1].set_yticklabels(labels)

axes[1].set_xlim(0, 1)

axes[1].set_xlabel("Selective accuracy")

axes[1].set_title(
    "Accepted Prediction Accuracy by Policy"
)

axes[1].grid(
    axis="x",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "phase4_ablation_results.png",
    dpi=150
)

plt.show()


# --------------------------------------------------
# 12. FINAL REPORT
# --------------------------------------------------

print("\n==========================================")
print("NEUROGUARD STAGE 4.6 COMPLETE")
print("==========================================")

print(
    "\nBaseline accuracy:",
    round(baseline_accuracy, 3)
)

print("\nThreshold sensitivity results:")

print(
    threshold_df[
        [
            "threshold",
            "coverage",
            "selective_accuracy",
            "incorrect_accepted"
        ]
    ].to_string(index=False)
)

print("\nSafety mechanism comparison:")

print(
    ablation_df[
        [
            "policy",
            "accepted",
            "review",
            "abstained",
            "coverage",
            "selective_accuracy"
        ]
    ].to_string(index=False)
)

print("\nSaved files:")

print(
    "- results/phase4_threshold_sensitivity.csv"
)

print(
    "- results/phase4_ablation_results.csv"
)

print(
    "- results/phase4_validation_trial_data.csv"
)

print(
    "- figures/phase4_threshold_sensitivity.png"
)

print(
    "- figures/phase4_ablation_results.png"
)

print("\nNeuroGuard Stage 4.6 completed!")
