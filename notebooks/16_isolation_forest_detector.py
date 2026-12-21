
"""
NEUROGUARD
Phase 4.8.2: Multivariate Reliability Detection

Detector:
Isolation Forest

Training:
Clean training EEG only.

Evaluation:
- Clean held-out EEG
- 2 uV band-limited noise
- 5 uV band-limited noise

Threshold sensitivity:
5%, 10%, 15% contamination.

Important:
- No held-out data is used for model fitting.
- Scaling is fitted on training data only.
- ROC-AUC is calculated separately within each fold.
- Higher anomaly scores indicate more unusual observations.

This is an experimental distribution-shift detector.
It is not a clinically validated safety mechanism.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

INPUT_PATH = Path(
    "results/phase4_8_feature_dataset.csv"
)

RESULTS_DIR = Path("results")
FIGURE_DIR = Path("figures")

RESULTS_DIR.mkdir(
    exist_ok=True,
    parents=True
)

FIGURE_DIR.mkdir(
    exist_ok=True,
    parents=True
)

FEATURE_NAMES = [

    "mean_channel_rms_uv",

    "max_channel_rms_uv",

    "median_channel_ptp_uv",

    "max_channel_ptp_uv",

    "max_absolute_amplitude_uv",

    "mean_line_length_uv_s",

    "log_mu_bandpower_uv2",

    "log_beta_bandpower_uv2"

]

CONTAMINATION_LEVELS = [
    0.05,
    0.10,
    0.15
]

NOISE_LEVELS = [
    2,
    5
]

RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD FEATURE DATASET
# --------------------------------------------------

print("\nLoading EEG feature dataset...")

df = pd.read_csv(INPUT_PATH)

required_columns = (
    FEATURE_NAMES
    + [
        "fold",
        "split",
        "condition",
        "noise_std_uv",
        "seed",
        "trial_index",
        "run",
        "true_label"
    ]
)

missing = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing:

    raise ValueError(
        f"Missing required columns: {missing}"
    )

if df[FEATURE_NAMES].isna().any().any():

    raise ValueError(
        "Missing feature values detected."
    )

print("\n========== DATA INFORMATION ==========")

print("Total feature records:", len(df))

print(
    "Reference training records:",
    len(
        df[df["split"] == "reference_train"]
    )
)

print(
    "Clean held-out records:",
    len(
        df[df["condition"] == "clean_test"]
    )
)

print(
    "Noisy held-out records:",
    len(
        df[df["condition"] == "bandlimited_noise"]
    )
)

print("======================================")


# --------------------------------------------------
# 3. TRAIN AND EVALUATE DETECTORS
# --------------------------------------------------

all_predictions = []

folds = sorted(
    df["fold"].unique()
)

for contamination in CONTAMINATION_LEVELS:

    print("\n====================================")

    print(
        "CONTAMINATION:",
        f"{contamination:.0%}"
    )

    print("====================================")

    for fold in folds:

        print(f"\nProcessing fold {fold}...")

        # ------------------------------------------
        # CLEAN TRAINING DATA ONLY
        # ------------------------------------------

        train_df = df[
            (df["fold"] == fold)
            & (df["split"] == "reference_train")
        ].copy()

        test_df = df[
            (df["fold"] == fold)
            & (df["split"] == "heldout")
        ].copy()

        if len(train_df) == 0 or len(test_df) == 0:

            raise ValueError(
                f"Missing data in fold {fold}"
            )

        X_train = train_df[
            FEATURE_NAMES
        ].to_numpy()

        X_test = test_df[
            FEATURE_NAMES
        ].to_numpy()

        # ------------------------------------------
        # STANDARDIZE USING TRAINING DATA ONLY
        # ------------------------------------------

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(
            X_train
        )

        X_test_scaled = scaler.transform(
            X_test
        )

        # ------------------------------------------
        # FIT ISOLATION FOREST
        # ------------------------------------------

        detector = IsolationForest(

            n_estimators=300,

            contamination=contamination,

            max_samples="auto",

            random_state=RANDOM_STATE,

            n_jobs=-1

        )

        detector.fit(
            X_train_scaled
        )

        # ------------------------------------------
        # PREDICT HELD-OUT DATA
        # ------------------------------------------

        predictions = detector.predict(
            X_test_scaled
        )

        # -1 means anomaly.
        #  1 means normal.

        anomaly_flags = (
            predictions == -1
        ).astype(int)

        # ------------------------------------------
        # CALCULATE RAW ANOMALY SCORES
        # ------------------------------------------

        # score_samples returns lower values for
        # more unusual observations.
        #
        # Multiplying by -1 means higher values
        # represent more unusual observations.

        anomaly_scores = -detector.score_samples(
            X_test_scaled
        )

        # ------------------------------------------
        # SAVE INDIVIDUAL PREDICTIONS
        # ------------------------------------------

        for i in range(len(test_df)):

            row = test_df.iloc[i]

            all_predictions.append({

                "contamination": contamination,

                "fold": int(fold),

                "condition": row["condition"],

                "noise_std_uv": int(
                    row["noise_std_uv"]
                ),

                "seed": int(row["seed"]),

                "trial_index": int(
                    row["trial_index"]
                ),

                "run": int(row["run"]),

                "true_label": int(
                    row["true_label"]
                ),

                "anomaly_score": float(
                    anomaly_scores[i]
                ),

                "anomaly_flag": int(
                    anomaly_flags[i]
                )

            })

        print(
            "Training trials:",
            len(train_df)
        )

        print(
            "Held-out observations:",
            len(test_df)
        )

        print(
            "Anomalies flagged:",
            int(anomaly_flags.sum())
        )

        print("Fold completed.")


# --------------------------------------------------
# 4. COMBINE PREDICTIONS
# --------------------------------------------------

prediction_df = pd.DataFrame(
    all_predictions
)

print("\nAll detector evaluations completed.")

print(
    "Total detector evaluations:",
    len(prediction_df)
)


# --------------------------------------------------
# 5. VALIDATE PREDICTION DATA
# --------------------------------------------------

if prediction_df.duplicated(
    subset=[
        "contamination",
        "fold",
        "condition",
        "noise_std_uv",
        "seed",
        "trial_index"
    ]
).any():

    raise ValueError(
        "Duplicate detector predictions detected."
    )

if prediction_df["anomaly_flag"].isna().any():

    raise ValueError(
        "Missing anomaly predictions detected."
    )

if prediction_df["anomaly_score"].isna().any():

    raise ValueError(
        "Missing anomaly scores detected."
    )


# --------------------------------------------------
# 6. CALCULATE DETECTION METRICS
# --------------------------------------------------

print("\nCalculating detector performance...")

summary_records = []

for contamination in CONTAMINATION_LEVELS:

    contamination_df = prediction_df[
        prediction_df["contamination"]
        == contamination
    ]

    clean_df = contamination_df[
        contamination_df["condition"]
        == "clean_test"
    ]

    # ----------------------------------------------
    # CLEAN FALSE-POSITIVE RATE
    # ----------------------------------------------

    false_positive_rate = float(
        clean_df["anomaly_flag"].mean()
    )

    specificity = (
        1 - false_positive_rate
    )

    # ----------------------------------------------
    # EVALUATE EACH NOISE LEVEL
    # ----------------------------------------------

    for noise_level in NOISE_LEVELS:

        noisy_df = contamination_df[
            (
                contamination_df["condition"]
                == "bandlimited_noise"
            )
            &
            (
                contamination_df["noise_std_uv"]
                == noise_level
            )
        ]

        comparison = pd.concat(
            [
                clean_df,
                noisy_df
            ],
            ignore_index=True
        )

        # Ground-truth labels:
        # 0 = clean EEG
        # 1 = corrupted EEG

        y_true = (
            comparison["condition"]
            != "clean_test"
        ).astype(int).to_numpy()

        y_pred = (
            comparison["anomaly_flag"]
        ).to_numpy()

        # ------------------------------------------
        # CLASSIFICATION METRICS
        # ------------------------------------------

        detection_rate = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        precision = precision_score(
            y_true,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

        balanced_accuracy = balanced_accuracy_score(
            y_true,
            y_pred
        )

        # ------------------------------------------
        # FOLD-SPECIFIC ROC-AUC
        # ------------------------------------------

        fold_auc_values = []

        for fold_id in folds:

            fold_data = comparison[
                comparison["fold"] == fold_id
            ]

            fold_y = (
                fold_data["condition"]
                != "clean_test"
            ).astype(int).to_numpy()

            fold_scores = (
                fold_data["anomaly_score"]
                .to_numpy()
            )

            # Every fold must contain both
            # clean and corrupted observations.

            if len(np.unique(fold_y)) < 2:

                raise ValueError(
                    f"ROC-AUC requires both classes "
                    f"in fold {fold_id}."
                )

            fold_auc = roc_auc_score(
                fold_y,
                fold_scores
            )

            fold_auc_values.append(
                fold_auc
            )

        mean_auc = float(
            np.mean(fold_auc_values)
        )

        std_auc = float(
            np.std(
                fold_auc_values,
                ddof=1
            )
        )

        # ------------------------------------------
        # SAVE SUMMARY
        # ------------------------------------------

        summary_records.append({

            "contamination": contamination,

            "noise_std_uv": noise_level,

            "detection_rate": detection_rate,

            "false_positive_rate": false_positive_rate,

            "specificity": specificity,

            "precision": precision,

            "f1_score": f1,

            "balanced_accuracy": balanced_accuracy,

            "roc_auc": mean_auc,

            "roc_auc_std": std_auc,

            "fold_auc_values": str(
                [
                    round(value, 4)
                    for value in fold_auc_values
                ]
            ),

            "clean_trials": len(clean_df),

            "noisy_observations": len(noisy_df)

        })


summary_df = pd.DataFrame(
    summary_records
)


# --------------------------------------------------
# 7. PRINT RESULTS
# --------------------------------------------------

print(
    "\n========== ISOLATION FOREST RESULTS =========="
)

print(
    summary_df.to_string(index=False)
)

print(
    "\n=============================================="
)


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

prediction_path = (
    RESULTS_DIR
    / "phase4_8_isolation_forest_predictions.csv"
)

summary_path = (
    RESULTS_DIR
    / "phase4_8_isolation_forest_summary.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\nSaved predictions:", prediction_path)

print("\nSaved summary:", summary_path)


# --------------------------------------------------
# 9. VISUALIZE DETECTION PERFORMANCE
# --------------------------------------------------

print(
    "\nGenerating detector performance visualization..."
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

# ----------------------------------------------
# Detection rate
# ----------------------------------------------

for noise_level in NOISE_LEVELS:

    subset = summary_df[
        summary_df["noise_std_uv"]
        == noise_level
    ]

    axes[0].plot(

        subset["contamination"] * 100,

        subset["detection_rate"],

        marker="o",

        label=f"{noise_level} µV noise"

    )

axes[0].set_title(
    "Noise Detection Rate"
)

axes[0].set_xlabel(
    "Training contamination setting (%)"
)

axes[0].set_ylabel(
    "Detection rate"
)

axes[0].set_ylim(0, 1)

axes[0].legend()

axes[0].grid(
    alpha=0.3
)


# ----------------------------------------------
# False-positive rate
# ----------------------------------------------

false_positive_data = (
    summary_df[
        summary_df["noise_std_uv"]
        == NOISE_LEVELS[0]
    ]
)

axes[1].plot(

    false_positive_data["contamination"] * 100,

    false_positive_data["false_positive_rate"],

    marker="o",

    label="Clean EEG false-positive rate"

)

axes[1].set_title(
    "False-Positive Rate on Clean EEG"
)

axes[1].set_xlabel(
    "Training contamination setting (%)"
)

axes[1].set_ylabel(
    "False-positive rate"
)

axes[1].set_ylim(0, 1)

axes[1].legend()

axes[1].grid(
    alpha=0.3
)


plt.suptitle(
    "NeuroGuard: Isolation Forest Reliability Detection"
)

plt.tight_layout()

figure_path = (
    FIGURE_DIR
    / "phase4_8_isolation_forest_performance.png"
)

plt.savefig(
    figure_path,
    dpi=150
)

plt.show()

print(
    "\nSaved visualization:",
    figure_path
)


# --------------------------------------------------
# 10. FINAL VALIDATION CHECKS
# --------------------------------------------------

print("\n========== VALIDATION CHECKS ==========")

expected_rows = (
    len(CONTAMINATION_LEVELS)
    * len(
        df[df["split"] == "heldout"]
    )
)

actual_rows = len(prediction_df)

print(
    "Expected detector evaluations:",
    expected_rows
)

print(
    "Actual detector evaluations:",
    actual_rows
)

assert actual_rows == expected_rows

assert prediction_df[
    "anomaly_flag"
].isin([0, 1]).all()

assert prediction_df[
    "anomaly_score"
].notna().all()

assert len(summary_df) == (
    len(CONTAMINATION_LEVELS)
    * len(NOISE_LEVELS)
)

assert summary_df[
    "roc_auc"
].between(0, 1).all()

assert summary_df[
    "false_positive_rate"
].between(0, 1).all()

assert summary_df[
    "detection_rate"
].between(0, 1).all()

print("\nAll validation checks passed.")

print(
    "\nNEUROGUARD STAGE 4.8.2 COMPLETE!"
)
