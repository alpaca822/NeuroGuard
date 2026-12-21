
"""
NEUROGUARD
Phase 4.7.2: EEG Decoder Noise Robustness

Purpose:
Evaluate how Gaussian noise affects EEG motor-imagery
classification performance.

Method:
- Leave-One-Run-Out cross-validation
- CSP + LDA decoder
- Train exclusively on clean EEG
- Add Gaussian noise to held-out test recordings
- Compare predictions across noise conditions

This is an exploratory software experiment.
It does not establish clinical BCI safety.
"""

from pathlib import Path

import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mne.decoding import CSP

from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import LeaveOneGroupOut

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

EPOCHS_PATH = Path(
    "data/processed/sub-01_motor-imagery-epo.fif"
)

RESULTS_DIR = Path("results")
FIGURE_DIR = Path("figures")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

NOISE_LEVELS_UV = [0, 2, 5, 10, 20]

RANDOM_SEED = 42


# --------------------------------------------------
# 2. LOAD PREPROCESSED EEG
# --------------------------------------------------

print("\nLoading preprocessed EEG...")

epochs = mne.read_epochs(
    EPOCHS_PATH,
    preload=True
)

if epochs.metadata is None or "run" not in epochs.metadata.columns:
    raise ValueError(
        "Run metadata missing. Rerun Phase 2 first."
    )

X = epochs.get_data()

y = epochs.events[:, -1]

groups = epochs.metadata["run"].to_numpy()

n_trials, n_channels, n_samples = X.shape

print("\n========== DATA INFORMATION ==========")

print("Trials:", n_trials)
print("Channels:", n_channels)
print("Samples per trial:", n_samples)
print("Sampling frequency:", epochs.info["sfreq"])
print("Runs:", np.unique(groups))

print("======================================")


# --------------------------------------------------
# 3. BUILD THE CSP + LDA DECODER
# --------------------------------------------------

def create_decoder():

    return Pipeline([
        (
            "csp",
            CSP(
                n_components=4,
                reg=None,
                log=True,
                norm_trace=False
            )
        ),
        (
            "lda",
            LinearDiscriminantAnalysis(
                solver="lsqr",
                shrinkage="auto"
            )
        )
    ])


# --------------------------------------------------
# 4. GENERATE REPRODUCIBLE GAUSSIAN NOISE
# --------------------------------------------------

print("\nPreparing Gaussian noise...")

# Match the random seed, array shape, and generation
# method used in Stage 4.7.1.

rng = np.random.default_rng(RANDOM_SEED)

standard_noise = rng.normal(
    loc=0.0,
    scale=1.0,
    size=X.shape
)

# X is stored in volts.
# Noise levels are specified in microvolts.
# Conversion: 1 µV = 1e-6 volts.


# --------------------------------------------------
# 5. LEAVE-ONE-RUN-OUT CROSS-VALIDATION
# --------------------------------------------------

print("\nStarting decoder robustness experiment...")

logo = LeaveOneGroupOut()

trial_records = []
fold_records = []

for fold, (train_idx, test_idx) in enumerate(
    logo.split(X, y, groups),
    start=1
):

    print(f"\n========== FOLD {fold} ==========")

    train_runs = np.unique(groups[train_idx])
    test_run = np.unique(groups[test_idx])

    print("Training runs:", train_runs)
    print("Testing run:", test_run)

    # ----------------------------------------------
    # Train exclusively on clean EEG
    # ----------------------------------------------

    X_train = X[train_idx]
    y_train = y[train_idx]

    X_test_clean = X[test_idx]
    y_test = y[test_idx]

    model = create_decoder()

    model.fit(
        X_train,
        y_train
    )

    # ----------------------------------------------
    # Establish clean test predictions
    # ----------------------------------------------

    clean_predictions = model.predict(
        X_test_clean
    )

    clean_probabilities = model.predict_proba(
        X_test_clean
    )

    class_order = model.named_steps["lda"].classes_

    left_col = np.where(class_order == 1)[0][0]
    right_col = np.where(class_order == 2)[0][0]

    print("Clean test trials:", len(test_idx))

    # ----------------------------------------------
    # Evaluate every noise condition
    # ----------------------------------------------

    for noise_std_uv in NOISE_LEVELS_UV:

        print(
            f"\nTesting noise level: {noise_std_uv} µV"
        )

        # Add noise only to the held-out test trials.
        # Training data remains completely unchanged.

        noise = (
            noise_std_uv
            * 1e-6
            * standard_noise[test_idx]
        )

        X_test_noisy = (
            X_test_clean + noise
        )

        # Predict using the model trained on clean EEG.

        predictions = model.predict(
            X_test_noisy
        )

        probabilities = model.predict_proba(
            X_test_noisy
        )

        # ------------------------------------------
        # Calculate fold-level metrics
        # ------------------------------------------

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_test,
            predictions
        )

        prediction_changes = (
            predictions != clean_predictions
        )

        flip_count = int(
            np.sum(prediction_changes)
        )

        flip_rate = float(
            np.mean(prediction_changes)
        )

        print(f"Accuracy: {accuracy:.3f}")

        print(
            f"Balanced accuracy: "
            f"{balanced_accuracy:.3f}"
        )

        print(
            f"Changed predictions: "
            f"{flip_count}/{len(test_idx)}"
        )

        # ------------------------------------------
        # Save fold results
        # ------------------------------------------

        fold_records.append({

            "fold": fold,

            "held_out_run": int(test_run[0]),

            "noise_std_uv": noise_std_uv,

            "test_trials": len(test_idx),

            "accuracy": accuracy,

            "balanced_accuracy": balanced_accuracy,

            "prediction_flips": flip_count,

            "prediction_flip_rate": flip_rate

        })

        # ------------------------------------------
        # Save individual trial results
        # ------------------------------------------

        for local_i, global_i in enumerate(test_idx):

            p_left = float(
                probabilities[local_i, left_col]
            )

            p_right = float(
                probabilities[local_i, right_col]
            )

            confidence = max(
                p_left,
                p_right
            )

            trial_records.append({

                "trial_index": int(global_i),

                "run": int(groups[global_i]),

                "fold": fold,

                "noise_std_uv": noise_std_uv,

                "true_label": int(y[global_i]),

                "clean_prediction": int(
                    clean_predictions[local_i]
                ),

                "noisy_prediction": int(
                    predictions[local_i]
                ),

                "correct": int(
                    predictions[local_i] == y[global_i]
                ),

                "prediction_changed": int(
                    predictions[local_i]
                    != clean_predictions[local_i]
                ),

                "p_left": p_left,

                "p_right": p_right,

                "confidence": confidence

            })


# --------------------------------------------------
# 6. CREATE RESULTS DATAFRAMES
# --------------------------------------------------

trial_df = pd.DataFrame(trial_records)

fold_df = pd.DataFrame(fold_records)

# Every trial must have one held-out prediction
# for every noise condition.

expected_rows = n_trials * len(NOISE_LEVELS_UV)

assert len(trial_df) == expected_rows, (
    "Unexpected number of trial predictions."
)

assert not trial_df.duplicated(
    ["trial_index", "noise_std_uv"]
).any(), (
    "Duplicate trial-condition predictions detected."
)


# --------------------------------------------------
# 7. AGGREGATE OVERALL RESULTS
# --------------------------------------------------

print("\n========== OVERALL ROBUSTNESS RESULTS ==========")

summary_records = []

for noise_std_uv in NOISE_LEVELS_UV:

    subset = trial_df[
        trial_df["noise_std_uv"] == noise_std_uv
    ]

    accuracy = accuracy_score(
        subset["true_label"],
        subset["noisy_prediction"]
    )

    balanced_accuracy = balanced_accuracy_score(
        subset["true_label"],
        subset["noisy_prediction"]
    )

    flip_rate = subset[
        "prediction_changed"
    ].mean()

    mean_confidence = subset[
        "confidence"
    ].mean()

    incorrect_predictions = int(
        (subset["correct"] == 0).sum()
    )

    changed_predictions = int(
        subset["prediction_changed"].sum()
    )

    summary_records.append({

        "noise_std_uv": noise_std_uv,

        "total_trials": len(subset),

        "accuracy": accuracy,

        "balanced_accuracy": balanced_accuracy,

        "incorrect_predictions": incorrect_predictions,

        "prediction_flips": changed_predictions,

        "prediction_flip_rate": flip_rate,

        "mean_confidence": mean_confidence

    })


summary_df = pd.DataFrame(summary_records)

print(
    summary_df.to_string(index=False)
)

print("================================================")


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

trial_path = (
    RESULTS_DIR
    / "phase4_7_decoder_noise_trials.csv"
)

fold_path = (
    RESULTS_DIR
    / "phase4_7_decoder_noise_folds.csv"
)

summary_path = (
    RESULTS_DIR
    / "phase4_7_decoder_noise_summary.csv"
)

trial_df.to_csv(
    trial_path,
    index=False
)

fold_df.to_csv(
    fold_path,
    index=False
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\nSaved trial results:", trial_path)
print("Saved fold results:", fold_path)
print("Saved summary results:", summary_path)


# --------------------------------------------------
# 9. VISUALIZE DECODER ROBUSTNESS
# --------------------------------------------------

print("\nGenerating decoder robustness visualization...")

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)

# Accuracy vs noise

axes[0].plot(
    summary_df["noise_std_uv"],
    summary_df["accuracy"],
    marker="o",
    label="Accuracy"
)

axes[0].plot(
    summary_df["noise_std_uv"],
    summary_df["balanced_accuracy"],
    marker="s",
    label="Balanced accuracy"
)

axes[0].set_title(
    "EEG Decoder Accuracy Under Gaussian Noise"
)

axes[0].set_xlabel(
    "Added noise standard deviation (µV)"
)

axes[0].set_ylabel(
    "Accuracy"
)

axes[0].set_ylim(0, 1)

axes[0].legend()

axes[0].grid(alpha=0.3)


# Prediction changes vs noise

axes[1].plot(
    summary_df["noise_std_uv"],
    summary_df["prediction_flip_rate"],
    marker="o"
)

axes[1].set_title(
    "Prediction Changes Under Gaussian Noise"
)

axes[1].set_xlabel(
    "Added noise standard deviation (µV)"
)

axes[1].set_ylabel(
    "Prediction flip rate"
)

axes[1].set_ylim(0, 1)

axes[1].grid(alpha=0.3)


plt.tight_layout()

figure_path = (
    FIGURE_DIR
    / "phase4_7_decoder_noise_robustness.png"
)

plt.savefig(
    figure_path,
    dpi=150
)

plt.show()

print("\nSaved visualization:", figure_path)

print("\nNEUROGUARD STAGE 4.7.2 COMPLETE!")
