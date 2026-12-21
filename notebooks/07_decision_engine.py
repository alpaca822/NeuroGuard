
"""
NEUROGUARD
Phase 4.5: ACCEPT / ABSTAIN Decision Engine

Integrates:
1. Out-of-fold decoder confidence
2. Signal-quality assessment
3. Isolation Forest anomaly detection
4. Temporal consistency

Evaluation:
- Coverage
- Selective accuracy
- Incorrect accepted predictions
- Correct predictions unnecessarily rejected
- Comparison with baseline decoder

All datasets are joined by trial_index.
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

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Initial exploratory engineering threshold.
# This is NOT a clinically validated threshold.
CONFIDENCE_THRESHOLD = 0.70


# --------------------------------------------------
# 2. LOAD FOUR SAFETY-ASSESSMENT DATASETS
# --------------------------------------------------

print("\nLoading NeuroGuard assessment results...")

confidence_df = pd.read_csv(
    RESULTS_DIR / "phase4_oof_confidence.csv"
)

quality_df = pd.read_csv(
    RESULTS_DIR / "phase4_signal_quality.csv"
)

anomaly_df = pd.read_csv(
    RESULTS_DIR / "phase4_oof_anomaly.csv"
)

temporal_df = pd.read_csv(
    RESULTS_DIR / "phase4_temporal_trial_results.csv"
)


# --------------------------------------------------
# 3. SELECT AND RENAME COLUMNS
# --------------------------------------------------

confidence_df = confidence_df[
    [
        "trial_index",
        "run",
        "true_label",
        "predicted_label",
        "confidence",
        "correct"
    ]
].rename(columns={
    "run": "confidence_run",
    "true_label": "confidence_true_label"
})


quality_df = quality_df[
    [
        "trial_index",
        "run",
        "finite_values",
        "flat_channel_count",
        "quality_status"
    ]
].rename(columns={
    "run": "quality_run"
})


anomaly_df = anomaly_df[
    [
        "trial_index",
        "run",
        "anomaly_score",
        "anomaly_flag"
    ]
].rename(columns={
    "run": "anomaly_run"
})


temporal_df = temporal_df[
    [
        "trial_index",
        "run",
        "true_label",
        "majority_prediction",
        "consistency_score",
        "temporally_stable"
    ]
].rename(columns={
    "run": "temporal_run",
    "true_label": "temporal_true_label"
})


# --------------------------------------------------
# 4. CHECK FOR DUPLICATE TRIALS
# --------------------------------------------------

datasets = {
    "confidence": confidence_df,
    "quality": quality_df,
    "anomaly": anomaly_df,
    "temporal": temporal_df
}

for name, df in datasets.items():

    if df["trial_index"].duplicated().any():

        raise ValueError(
            f"Duplicate trial indices in {name} dataset."
        )

    print(
        f"{name}: {len(df)} unique trials"
    )


# --------------------------------------------------
# 5. MERGE ALL FOUR DATASETS
# --------------------------------------------------

print("\nCombining safety assessments...")

merged = confidence_df.merge(
    quality_df,
    on="trial_index",
    how="inner",
    validate="one_to_one"
)

merged = merged.merge(
    anomaly_df,
    on="trial_index",
    how="inner",
    validate="one_to_one"
)

merged = merged.merge(
    temporal_df,
    on="trial_index",
    how="inner",
    validate="one_to_one"
)


if len(merged) != 45:

    raise ValueError(
        f"Expected 45 trials, found {len(merged)}."
    )


# Verify recording run and true labels agree.
assert (
    merged["confidence_run"] == merged["quality_run"]
).all()

assert (
    merged["confidence_run"] == merged["anomaly_run"]
).all()

assert (
    merged["confidence_run"] == merged["temporal_run"]
).all()

assert (
    merged["confidence_true_label"]
    == merged["temporal_true_label"]
).all()


merged["true_label"] = merged[
    "confidence_true_label"
]


# Independently verify decoder correctness.
actual_correctness = (
    merged["predicted_label"] == merged["true_label"]
).astype(int)

if not np.array_equal(
    actual_correctness.to_numpy(),
    merged["correct"].astype(int).to_numpy()
):

    raise ValueError(
        "Decoder correctness labels do not match predictions."
    )


print("Successfully merged all four datasets.")
print("Unique evaluated trials:", len(merged))


# --------------------------------------------------
# 6. EVALUATE EACH SAFETY MECHANISM
# --------------------------------------------------

print("\nEvaluating safety conditions...")

# A. Confidence check
merged["confidence_pass"] = (
    merged["confidence"] >= CONFIDENCE_THRESHOLD
)

# B. Signal-quality check
merged["quality_pass"] = (
    merged["finite_values"].astype(bool)
    &
    (merged["flat_channel_count"] == 0)
    &
    (
        merged["quality_status"]
        == "PASS_INITIAL_CHECKS"
    )
)

# C. Temporal consistency check
merged["temporal_pass"] = (
    (merged["temporally_stable"] == 1)
    &
    (
        merged["majority_prediction"]
        == merged["predicted_label"]
    )
)

# D. Anomaly flag is an independent review indicator.
# It does not automatically reject a prediction.
merged["anomaly_review"] = (
    merged["anomaly_flag"] == 1
)


# --------------------------------------------------
# 7. GENERATE ACCEPT / ABSTAIN DECISIONS
# --------------------------------------------------

merged["decision"] = np.where(

    merged["confidence_pass"]
    &
    merged["quality_pass"]
    &
    merged["temporal_pass"],

    "ACCEPT",

    "ABSTAIN"

)


# Record why each trial received its decision.
def explain_decision(row):

    reasons = []

    if not row["confidence_pass"]:
        reasons.append("LOW_CONFIDENCE")

    if not row["quality_pass"]:
        reasons.append("SIGNAL_QUALITY_FAILURE")

    if not row["temporal_pass"]:

        if row["temporally_stable"] != 1:
            reasons.append("TEMPORALLY_UNSTABLE")

        elif (
            row["majority_prediction"]
            != row["predicted_label"]
        ):
            reasons.append("DECODER_DISAGREEMENT")

    if row["anomaly_review"]:
        reasons.append("ANOMALY_REVIEW")

    if not reasons:
        reasons.append("ALL_CONFIGURED_CHECKS_PASSED")

    return ";".join(reasons)


merged["decision_reason"] = merged.apply(
    explain_decision,
    axis=1
)


# --------------------------------------------------
# 8. CALCULATE PERFORMANCE METRICS
# --------------------------------------------------

accepted = merged[
    merged["decision"] == "ACCEPT"
]

abstained = merged[
    merged["decision"] == "ABSTAIN"
]

total_trials = len(merged)

accepted_count = len(accepted)

abstained_count = len(abstained)

correct_accepted = int(
    accepted["correct"].sum()
)

incorrect_accepted = int(
    (accepted["correct"] == 0).sum()
)

correct_abstained = int(
    abstained["correct"].sum()
)

incorrect_abstained = int(
    (abstained["correct"] == 0).sum()
)


baseline_accuracy = merged["correct"].mean()

coverage = accepted_count / total_trials

selective_accuracy = (
    correct_accepted / accepted_count
    if accepted_count > 0
    else np.nan
)

accepted_error_rate = (
    incorrect_accepted / accepted_count
    if accepted_count > 0
    else np.nan
)

incorrect_accepted_overall = (
    incorrect_accepted / total_trials
)

false_abstention_rate = (
    correct_abstained / total_trials
)


# --------------------------------------------------
# 9. PRINT FINAL REPORT
# --------------------------------------------------

print("\n==========================================")
print("NEUROGUARD DECISION ENGINE REPORT")
print("==========================================")

print("\nTOTAL TRIALS:", total_trials)

print("\nBASELINE DECODER")

print(
    "Baseline accuracy:",
    f"{baseline_accuracy:.3f}"
)

print("\nDECISION DISTRIBUTION")

print("Accepted:", accepted_count)
print("Abstained:", abstained_count)

print(
    "Coverage:",
    f"{coverage:.3f}"
)

print("\nACCEPTED PREDICTIONS")

print("Correct accepted:", correct_accepted)
print("Incorrect accepted:", incorrect_accepted)

print(
    "Selective accuracy:",
    f"{selective_accuracy:.3f}"
    if np.isfinite(selective_accuracy)
    else "N/A"
)

print(
    "Incorrect prediction rate among accepted:",
    f"{accepted_error_rate:.3f}"
    if np.isfinite(accepted_error_rate)
    else "N/A"
)

print("\nABSTAINED PREDICTIONS")

print("Correct predictions abstained:", correct_abstained)
print("Incorrect predictions abstained:", incorrect_abstained)

print(
    "Correct predictions abstained / all trials:",
    f"{false_abstention_rate:.3f}"
)

print(
    "Incorrect accepted predictions / all trials:",
    f"{incorrect_accepted_overall:.3f}"
)

print("\nANOMALY REVIEW")

print(
    "Accepted trials flagged for review:",
    int(accepted["anomaly_review"].sum())
)

print(
    "Abstained trials flagged for review:",
    int(abstained["anomaly_review"].sum())
)

print("\n==========================================")


# --------------------------------------------------
# 10. SAVE TRIAL-LEVEL DECISIONS
# --------------------------------------------------

output_columns = [

    "trial_index",
    "confidence_run",
    "true_label",
    "predicted_label",
    "confidence",

    "confidence_pass",
    "quality_pass",
    "anomaly_review",

    "majority_prediction",
    "consistency_score",
    "temporal_pass",

    "correct",
    "decision",
    "decision_reason"

]

decision_df = merged[output_columns].copy()

decision_path = (
    RESULTS_DIR / "phase4_decision_engine.csv"
)

decision_df.to_csv(
    decision_path,
    index=False
)

print("\nSaved trial-level decisions:", decision_path)


# --------------------------------------------------
# 11. SAVE SUMMARY METRICS
# --------------------------------------------------

summary = pd.DataFrame([{

    "total_trials": total_trials,

    "accepted": accepted_count,

    "abstained": abstained_count,

    "baseline_accuracy": baseline_accuracy,

    "coverage": coverage,

    "selective_accuracy": selective_accuracy,

    "incorrect_accepted": incorrect_accepted,

    "incorrect_accepted_rate": accepted_error_rate,

    "correct_abstained": correct_abstained,

    "anomaly_flags": int(
        merged["anomaly_review"].sum()
    ),

    "confidence_threshold": CONFIDENCE_THRESHOLD

}])

summary_path = (
    RESULTS_DIR / "phase4_decision_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False
)

print("Saved summary:", summary_path)


# --------------------------------------------------
# 12. VISUALIZE DECISION OUTCOMES
# --------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5)
)

# Accuracy comparison
axes[0].bar(
    ["Baseline", "Accepted"],
    [
        baseline_accuracy,
        selective_accuracy
        if np.isfinite(selective_accuracy)
        else 0
    ]
)

axes[0].set_title(
    "Baseline vs. Accepted Prediction Accuracy"
)

axes[0].set_ylabel("Accuracy")

axes[0].set_ylim(0, 1)

axes[0].grid(
    axis="y",
    alpha=0.3
)


# Decision distribution
axes[1].bar(
    ["Accepted", "Abstained"],
    [accepted_count, abstained_count]
)

axes[1].set_title(
    "NeuroGuard Decision Distribution"
)

axes[1].set_ylabel("Number of trials")

axes[1].grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

figure_path = (
    FIGURE_DIR / "phase4_decision_engine.png"
)

plt.savefig(
    figure_path,
    dpi=150
)

plt.show()

print("\nSaved visualization:", figure_path)

print("\nNeuroGuard Stage 4.5 completed!")
