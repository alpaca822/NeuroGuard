
"""
NEUROGUARD
Phase 4.3: EEG Anomaly Detection

Algorithm: Isolation Forest

Features:
1. Maximum channel peak-to-peak amplitude
2. Mean channel RMS amplitude
3. Maximum absolute amplitude

Evaluation:
Leave-One-Run-Out Cross-Validation

Important:
The anomaly detector is fitted only on training runs.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import LeaveOneGroupOut


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

QUALITY_PATH = Path(
    "results/phase4_signal_quality.csv"
)

CONFIDENCE_PATH = Path(
    "results/phase4_oof_confidence.csv"
)

RESULTS_DIR = Path("results")
FIGURE_DIR = Path("figures")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Exploratory assumption: approximately 10% of
# training observations may be statistical outliers.
CONTAMINATION = 0.10

RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD SIGNAL-QUALITY FEATURES
# --------------------------------------------------

print("\nLoading EEG signal-quality data...")

quality_df = pd.read_csv(QUALITY_PATH)

FEATURE_COLUMNS = [
    "max_peak_to_peak_uv",
    "mean_rms_uv",
    "max_absolute_amplitude_uv"
]

X = quality_df[FEATURE_COLUMNS].to_numpy(
    dtype=float
)

groups = quality_df["run"].to_numpy()

trial_indices = quality_df["trial_index"].to_numpy()

print("\nDataset information:")
print("Total trials:", len(X))
print("Features:", FEATURE_COLUMNS)
print("Recording runs:", np.unique(groups))


# --------------------------------------------------
# 3. CHECK INPUT FEATURES
# --------------------------------------------------

if not np.isfinite(X).all():
    raise ValueError(
        "Non-finite feature values detected. "
        "Inspect the signal-quality report first."
    )


# --------------------------------------------------
# 4. LEAVE-ONE-RUN-OUT ANOMALY DETECTION
# --------------------------------------------------

print("\nStarting anomaly detection...")

logo = LeaveOneGroupOut()

anomaly_records = []

for fold, (train_idx, test_idx) in enumerate(
    logo.split(X, groups=groups),
    start=1
):

    X_train = X[train_idx]
    X_test = X[test_idx]

    training_runs = np.unique(groups[train_idx])
    test_run = np.unique(groups[test_idx])

    print(f"\n========== FOLD {fold} ==========")

    print("Training runs:", training_runs)
    print("Testing run:", test_run)

    # Fit the anomaly detector on training runs only
    detector = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE
    )

    detector.fit(X_train)

    # Predict whether held-out observations look unusual
    predictions = detector.predict(X_test)

    # Lower decision scores indicate more unusual observations
    anomaly_scores = -detector.decision_function(X_test)

    flagged_count = np.sum(predictions == -1)

    print("Test trials:", len(test_idx))
    print("Flagged anomalies:", flagged_count)

    for local_i, global_i in enumerate(test_idx):

        anomaly_records.append({

            "trial_index": int(trial_indices[global_i]),

            "run": int(groups[global_i]),

            "fold": fold,

            "anomaly_score": float(
                anomaly_scores[local_i]
            ),

            "anomaly_flag": int(
                predictions[local_i] == -1
            )

        })


# --------------------------------------------------
# 5. SAVE OUT-OF-FOLD ANOMALY RESULTS
# --------------------------------------------------

anomaly_df = pd.DataFrame(anomaly_records)

anomaly_df = anomaly_df.sort_values(
    "trial_index"
)

assert len(anomaly_df) == len(quality_df), (
    "Each trial must receive exactly one "
    "out-of-fold anomaly assessment."
)

assert anomaly_df["trial_index"].nunique() == len(
    quality_df
), "Duplicate trial assessments detected."


output_path = (
    RESULTS_DIR / "phase4_oof_anomaly.csv"
)

anomaly_df.to_csv(
    output_path,
    index=False
)


# --------------------------------------------------
# 6. ANALYZE ANOMALY RESULTS
# --------------------------------------------------

print("\n========== ANOMALY REPORT ==========")

print("Total evaluated trials:", len(anomaly_df))

print(
    "Flagged trials:",
    anomaly_df["anomaly_flag"].sum()
)

print(
    "Anomaly rate:",
    round(
        anomaly_df["anomaly_flag"].mean() * 100,
        2
    ),
    "%"
)

print("\nAnomalies by recording run:")

print(
    anomaly_df.groupby("run")["anomaly_flag"].agg(
        ["sum", "count", "mean"]
    )
)

print("\nSaved anomaly results:", output_path)

print("====================================")


# --------------------------------------------------
# 7. COMPARE ANOMALIES WITH DECODER ERRORS
# --------------------------------------------------

print("\nComparing anomaly flags with decoder results...")

confidence_df = pd.read_csv(CONFIDENCE_PATH)

merged = confidence_df.merge(
    anomaly_df[
        ["trial_index", "anomaly_flag", "anomaly_score"]
    ],
    on="trial_index",
    how="inner",
    validate="one_to_one"
)

if len(merged) != len(quality_df):
    raise ValueError(
        "Mismatch between confidence and anomaly trial counts."
    )

print("\nAnomaly rate by decoder correctness:")

print(
    merged.groupby("correct")["anomaly_flag"].mean()
)

print("\nAverage anomaly score by decoder correctness:")

print(
    merged.groupby("correct")["anomaly_score"].mean()
)

comparison_path = (
    RESULTS_DIR / "phase4_anomaly_decoder_comparison.csv"
)

merged.to_csv(
    comparison_path,
    index=False
)

print("\nSaved comparison:", comparison_path)


# --------------------------------------------------
# 8. VISUALIZE ANOMALY FLAGS
# --------------------------------------------------

print("\nGenerating anomaly visualization...")

fig, ax = plt.subplots(figsize=(10, 6))

run_counts = (
    anomaly_df.groupby("run")["anomaly_flag"]
    .sum()
    .sort_index()
)

run_counts.plot(
    kind="bar",
    ax=ax
)

ax.set_title(
    "NeuroGuard: Anomalies Detected by Recording Run"
)

ax.set_xlabel("Recording run")
ax.set_ylabel("Number of flagged trials")

ax.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

figure_path = (
    FIGURE_DIR / "phase4_anomaly_detection.png"
)

plt.savefig(
    figure_path,
    dpi=150
)

plt.show()

print("\nSaved visualization:", figure_path)

print("\nNeuroGuard Stage 4.3 completed!")
