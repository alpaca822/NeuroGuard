
"""
NEUROGUARD
Phase 4.8.3: Mahalanobis and PCA Reliability Detection

Methods:
1. Mahalanobis Distance with Ledoit-Wolf covariance regularization
2. PCA Reconstruction Error

Training:
Clean reference EEG only.

Calibration:
Separate clean subset of training EEG only.

Evaluation:
- Clean held-out EEG
- 2 uV band-limited noise
- 5 uV band-limited noise

Evaluation:
Leave-One-Run-Out folds.

Important:
This is an experimental distribution-shift detector.
It is not a clinically validated safety mechanism.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA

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
    parents=True,
    exist_ok=True
)

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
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

NOISE_LEVELS = [2, 5]

CALIBRATION_PERCENTILE = 95

PCA_VARIANCE = 0.90

RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\nLoading EEG feature dataset...")

df = pd.read_csv(INPUT_PATH)

required_columns = FEATURE_NAMES + [
    "fold",
    "split",
    "condition",
    "noise_std_uv",
    "seed",
    "trial_index",
    "run",
    "true_label"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[FEATURE_NAMES].isna().any().any():
    raise ValueError(
        "Missing feature values detected."
    )

folds = sorted(df["fold"].unique())

print("\n========== DATA INFORMATION ==========")

print("Total records:", len(df))
print("Folds:", folds)

print(
    "Reference training records:",
    len(df[df["split"] == "reference_train"])
)

print(
    "Held-out records:",
    len(df[df["split"] == "heldout"])
)

print(
    "Noise conditions:",
    sorted(df["noise_std_uv"].unique())
)

print("======================================")


# --------------------------------------------------
# 3. HELPER FUNCTIONS
# --------------------------------------------------

def mahalanobis_scores(
    X,
    center,
    precision
):
    """
    Calculate squared Mahalanobis distance.

    Larger values indicate more unusual
    multivariate observations.
    """

    difference = X - center

    distances = np.einsum(
        "ij,jk,ik->i",
        difference,
        precision,
        difference
    )

    return np.maximum(distances, 0)


def pca_reconstruction_errors(
    model,
    X
):
    """
    Calculate mean squared reconstruction error
    in standardized feature space.
    """

    transformed = model.transform(X)

    reconstructed = model.inverse_transform(
        transformed
    )

    errors = np.mean(
        (X - reconstructed) ** 2,
        axis=1
    )

    return errors


def calculate_threshold(calibration_scores):
    """
    Set an anomaly threshold using clean
    calibration observations only.
    """

    return float(
        np.percentile(
            calibration_scores,
            CALIBRATION_PERCENTILE
        )
    )


# --------------------------------------------------
# 4. TRAIN AND EVALUATE EACH FOLD
# --------------------------------------------------

prediction_records = []
threshold_records = []

for fold in folds:

    print("\n====================================")
    print(f"PROCESSING FOLD {fold}")
    print("====================================")

    # ----------------------------------------------
    # 4A. SELECT CLEAN TRAINING DATA
    # ----------------------------------------------

    train_df = df[
        (df["fold"] == fold)
        & (df["split"] == "reference_train")
    ].copy()

    heldout_df = df[
        (df["fold"] == fold)
        & (df["split"] == "heldout")
    ].copy().reset_index(drop=True)

    if len(train_df) == 0 or len(heldout_df) == 0:
        raise ValueError(
            f"Missing data in fold {fold}"
        )

    if train_df["trial_index"].nunique() != len(train_df):
        raise ValueError(
            f"Duplicate reference training trials in fold {fold}"
        )

    # ----------------------------------------------
    # 4B. SPLIT TRAINING INTO FIT AND CALIBRATION
    # ----------------------------------------------

    # Calibration observations are kept separate
    # from model fitting.

    rng = np.random.default_rng(
        RANDOM_STATE + int(fold)
    )

    indices = rng.permutation(
        len(train_df)
    )

    fit_count = int(
        np.floor(0.70 * len(train_df))
    )

    fit_indices = indices[:fit_count]
    calibration_indices = indices[fit_count:]

    fit_df = train_df.iloc[
        fit_indices
    ]

    calibration_df = train_df.iloc[
        calibration_indices
    ]

    if len(fit_df) < 10 or len(calibration_df) < 5:
        raise ValueError(
            "Not enough training/calibration observations."
        )

    print("Training observations:", len(fit_df))
    print("Calibration observations:", len(calibration_df))
    print("Held-out observations:", len(heldout_df))

    # ----------------------------------------------
    # 4C. PREPARE FEATURES
    # ----------------------------------------------

    X_fit = fit_df[
        FEATURE_NAMES
    ].to_numpy()

    X_calibration = calibration_df[
        FEATURE_NAMES
    ].to_numpy()

    X_heldout = heldout_df[
        FEATURE_NAMES
    ].to_numpy()

    # ----------------------------------------------
    # 4D. STANDARDIZE FEATURES
    # ----------------------------------------------

    # The scaler is fitted only on the model-fitting
    # subset, never on calibration or test data.

    scaler = StandardScaler()

    X_fit_scaled = scaler.fit_transform(
        X_fit
    )

    X_calibration_scaled = scaler.transform(
        X_calibration
    )

    X_heldout_scaled = scaler.transform(
        X_heldout
    )

    # ----------------------------------------------
    # 4E. MAHALANOBIS DISTANCE
    # ----------------------------------------------

    print("\nTraining Mahalanobis detector...")

    covariance_model = LedoitWolf()

    covariance_model.fit(
        X_fit_scaled
    )

    mahal_calibration_scores = mahalanobis_scores(
        X_calibration_scaled,
        covariance_model.location_,
        covariance_model.precision_
    )

    mahal_heldout_scores = mahalanobis_scores(
        X_heldout_scaled,
        covariance_model.location_,
        covariance_model.precision_
    )

    mahal_threshold = calculate_threshold(
        mahal_calibration_scores
    )

    mahal_flags = (
        mahal_heldout_scores > mahal_threshold
    ).astype(int)

    print(
        "Mahalanobis threshold:",
        round(mahal_threshold, 5)
    )

    print(
        "Mahalanobis anomalies:",
        int(mahal_flags.sum())
    )

    threshold_records.append({

        "fold": int(fold),

        "method": "mahalanobis",

        "threshold": mahal_threshold,

        "calibration_observations": len(
            calibration_df
        ),

        "fit_observations": len(fit_df),

        "pca_components": np.nan

    })

    # ----------------------------------------------
    # 4F. PCA RECONSTRUCTION ERROR
    # ----------------------------------------------

    print("\nTraining PCA detector...")

    pca_model = PCA(
        n_components=PCA_VARIANCE,
        svd_solver="full"
    )

    pca_model.fit(
        X_fit_scaled
    )

    pca_calibration_scores = pca_reconstruction_errors(
        pca_model,
        X_calibration_scaled
    )

    pca_heldout_scores = pca_reconstruction_errors(
        pca_model,
        X_heldout_scaled
    )

    pca_threshold = calculate_threshold(
        pca_calibration_scores
    )

    pca_flags = (
        pca_heldout_scores > pca_threshold
    ).astype(int)

    print(
        "PCA components:",
        pca_model.n_components_
    )

    print(
        "Explained variance:",
        round(
            pca_model.explained_variance_ratio_.sum(),
            4
        )
    )

    print(
        "PCA reconstruction threshold:",
        round(pca_threshold, 7)
    )

    print(
        "PCA anomalies:",
        int(pca_flags.sum())
    )

    threshold_records.append({

        "fold": int(fold),

        "method": "pca",

        "threshold": pca_threshold,

        "calibration_observations": len(
            calibration_df
        ),

        "fit_observations": len(fit_df),

        "pca_components": int(
            pca_model.n_components_
        )

    })

    # ----------------------------------------------
    # 4G. SAVE HELD-OUT PREDICTIONS
    # ----------------------------------------------

    methods = {

        "mahalanobis": (
            mahal_heldout_scores,
            mahal_flags
        ),

        "pca": (
            pca_heldout_scores,
            pca_flags
        )

    }

    for method_name, (
        scores,
        flags
    ) in methods.items():

        for i in range(len(heldout_df)):

            row = heldout_df.iloc[i]

            prediction_records.append({

                "method": method_name,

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
                    scores[i]
                ),

                "anomaly_flag": int(
                    flags[i]
                )

            })

    print("\nFold completed:", fold)


# --------------------------------------------------
# 5. COMBINE RESULTS
# --------------------------------------------------

prediction_df = pd.DataFrame(
    prediction_records
)

threshold_df = pd.DataFrame(
    threshold_records
)

print("\nAll detector evaluations completed.")

print(
    "Total held-out predictions:",
    len(prediction_df)
)


# --------------------------------------------------
# 6. VALIDATE PREDICTIONS
# --------------------------------------------------

if prediction_df.duplicated(
    subset=[
        "method",
        "fold",
        "condition",
        "noise_std_uv",
        "seed",
        "trial_index"
    ]
).any():

    raise ValueError(
        "Duplicate predictions detected."
    )

if prediction_df[
    "anomaly_score"
].isna().any():

    raise ValueError(
        "Missing anomaly scores detected."
    )

if not prediction_df[
    "anomaly_flag"
].isin([0, 1]).all():

    raise ValueError(
        "Invalid anomaly flags detected."
    )


# --------------------------------------------------
# 7. CALCULATE PERFORMANCE METRICS
# --------------------------------------------------

print("\nCalculating detector performance...")

summary_records = []

METHODS = [
    "mahalanobis",
    "pca"
]

for method in METHODS:

    method_df = prediction_df[
        prediction_df["method"] == method
    ]

    for noise_level in NOISE_LEVELS:

        clean_df = method_df[
            method_df["condition"] == "clean_test"
        ]

        noisy_df = method_df[
            (
                method_df["condition"]
                == "bandlimited_noise"
            )
            &
            (
                method_df["noise_std_uv"]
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

        # Ground truth:
        # 0 = clean
        # 1 = noisy

        y_true = (
            comparison["condition"]
            != "clean_test"
        ).astype(int).to_numpy()

        y_pred = comparison[
            "anomaly_flag"
        ].to_numpy()

        anomaly_scores = comparison[
            "anomaly_score"
        ].to_numpy()

        detection_rate = recall_score(
            y_true,
            y_pred,
            zero_division=0
        )

        false_positive_rate = float(
            clean_df["anomaly_flag"].mean()
        )

        specificity = (
            1 - false_positive_rate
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

        overall_auc = roc_auc_score(
            y_true,
            anomaly_scores
        )

        # ------------------------------------------
        # FOLD-SPECIFIC ROC-AUC
        # ------------------------------------------

        fold_auc_values = []

        for fold in folds:

            fold_data = comparison[
                comparison["fold"] == fold
            ]

            fold_y = (
                fold_data["condition"]
                != "clean_test"
            ).astype(int).to_numpy()

            fold_scores = fold_data[
                "anomaly_score"
            ].to_numpy()

            fold_auc_values.append(
                roc_auc_score(
                    fold_y,
                    fold_scores
                )
            )

        summary_records.append({

            "method": method,

            "noise_std_uv": noise_level,

            "detection_rate": detection_rate,

            "false_positive_rate": false_positive_rate,

            "specificity": specificity,

            "precision": precision,

            "f1_score": f1,

            "balanced_accuracy": balanced_accuracy,

            "roc_auc": overall_auc,

            "mean_fold_roc_auc": np.mean(
                fold_auc_values
            ),

            "std_fold_roc_auc": np.std(
                fold_auc_values,
                ddof=1
            ),

            "fold_auc_values": str(
                [
                    round(value, 4)
                    for value in fold_auc_values
                ]
            ),

            "clean_observations": len(clean_df),

            "noisy_observations": len(noisy_df)

        })


summary_df = pd.DataFrame(
    summary_records
)


# --------------------------------------------------
# 8. PRINT RESULTS
# --------------------------------------------------

print(
    "\n========== DETECTOR COMPARISON =========="
)

print(
    summary_df.to_string(index=False)
)

print(
    "\n========================================="
)


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

prediction_path = (
    RESULTS_DIR
    / "phase4_8_3_anomaly_comparison_predictions.csv"
)

summary_path = (
    RESULTS_DIR
    / "phase4_8_3_anomaly_comparison_summary.csv"
)

threshold_path = (
    RESULTS_DIR
    / "phase4_8_3_calibration_thresholds.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

summary_df.to_csv(
    summary_path,
    index=False
)

threshold_df.to_csv(
    threshold_path,
    index=False
)

print("\nSaved predictions:", prediction_path)

print("\nSaved summary:", summary_path)

print("\nSaved thresholds:", threshold_path)


# --------------------------------------------------
# 10. VISUALIZE RESULTS
# --------------------------------------------------

print("\nGenerating detector comparison visualization...")

fig, axes = plt.subplots(
    1,
    3,
    figsize=(16, 5)
)

metrics = [
    ("detection_rate", "Noise Detection Rate"),
    ("false_positive_rate", "Clean EEG False-Positive Rate"),
    ("roc_auc", "ROC-AUC")
]

for ax, (metric, title) in zip(
    axes,
    metrics
):

    for method in METHODS:

        subset = summary_df[
            summary_df["method"] == method
        ].sort_values("noise_std_uv")

        ax.plot(
            subset["noise_std_uv"],
            subset[metric],
            marker="o",
            label=method.capitalize()
        )

    ax.set_title(title)

    ax.set_xlabel(
        "Added noise standard deviation (µV)"
    )

    ax.set_ylabel(metric.replace("_", " ").title())

    ax.set_ylim(0, 1)

    ax.set_xticks(NOISE_LEVELS)

    ax.grid(alpha=0.3)

    ax.legend()


fig.suptitle(
    "NeuroGuard: Mahalanobis vs. PCA Reliability Detection"
)

plt.tight_layout()

figure_path = (
    FIGURE_DIR
    / "phase4_8_3_anomaly_comparison.png"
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

print("\n========== VALIDATION CHECKS ==========")

expected_rows = (
    len(
        df[df["split"] == "heldout"]
    )
    * len(METHODS)
)

actual_rows = len(prediction_df)

print(
    "Expected held-out predictions:",
    expected_rows
)

print(
    "Actual held-out predictions:",
    actual_rows
)

assert actual_rows == expected_rows

assert len(summary_df) == (
    len(METHODS) * len(NOISE_LEVELS)
)

assert len(threshold_df) == (
    len(METHODS) * len(folds)
)

assert summary_df[
    "roc_auc"
].between(0, 1).all()

assert summary_df[
    "detection_rate"
].between(0, 1).all()

assert summary_df[
    "false_positive_rate"
].between(0, 1).all()

print("\nAll validation checks passed.")

print(
    "\nNEUROGUARD STAGE 4.8.3 COMPLETE!"
)
