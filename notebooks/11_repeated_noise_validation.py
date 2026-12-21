
"""
NEUROGUARD
Phase 4.7.3: Repeated-Seed Noise Robustness Validation

Purpose:
Determine whether Gaussian noise robustness findings
are reproducible across independent noise realizations.

Method:
- Leave-One-Run-Out cross-validation
- CSP + LDA
- Clean training data only
- 20 independent noise seeds
- Four nonzero Gaussian noise levels

Measurements:
- Accuracy
- Balanced accuracy
- Prediction flip rate
- Mean confidence
- Confidence on correct/incorrect predictions
- Brier score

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
    balanced_accuracy_score,
    brier_score_loss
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

# Nonzero Gaussian noise levels in microvolts.
NOISE_LEVELS_UV = [2, 5, 10, 20]

# Twenty independent noise realizations.
RANDOM_SEEDS = list(range(20))


# --------------------------------------------------
# 2. LOAD EEG DATA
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
print("Samples:", n_samples)
print("Runs:", np.unique(groups))
print("Noise seeds:", len(RANDOM_SEEDS))
print("Noise levels:", NOISE_LEVELS_UV)

print("======================================")


# --------------------------------------------------
# 3. CREATE CSP + LDA DECODER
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
# 4. PREPARE EVALUATION STORAGE
# --------------------------------------------------

print("\nPreparing repeated-seed experiments...")

logo = LeaveOneGroupOut()

# Each seed/noise combination stores predictions
# from all three held-out recording runs.

seed_data = {}

for seed in RANDOM_SEEDS:

    for noise_level in NOISE_LEVELS_UV:

        seed_data[(seed, noise_level)] = {
            "true": [],
            "predictions": [],
            "clean_predictions": [],
            "p_right": [],
            "confidence": []
        }


clean_true = []
clean_predictions_all = []
clean_p_right = []
clean_confidence = []

trial_records = []


# --------------------------------------------------
# 5. LEAVE-ONE-RUN-OUT EVALUATION
# --------------------------------------------------

print("\nStarting repeated-seed validation...")

for fold, (train_idx, test_idx) in enumerate(
    logo.split(X, y, groups),
    start=1
):

    print(f"\n========== FOLD {fold} ==========")

    train_runs = np.unique(groups[train_idx])
    test_run = np.unique(groups[test_idx])

    print("Training runs:", train_runs)
    print("Held-out run:", test_run)

    X_train = X[train_idx]
    y_train = y[train_idx]

    X_test_clean = X[test_idx]
    y_test = y[test_idx]

    # ----------------------------------------------
    # Train once on clean training EEG
    # ----------------------------------------------

    model = create_decoder()

    model.fit(
        X_train,
        y_train
    )

    # ----------------------------------------------
    # Clean baseline predictions
    # ----------------------------------------------

    clean_pred = model.predict(
        X_test_clean
    )

    clean_prob = model.predict_proba(
        X_test_clean
    )

    class_order = model.named_steps["lda"].classes_

    left_col = np.where(class_order == 1)[0][0]
    right_col = np.where(class_order == 2)[0][0]

    clean_left = clean_prob[:, left_col]
    clean_right = clean_prob[:, right_col]

    clean_conf = np.maximum(
        clean_left,
        clean_right
    )

    clean_true.extend(y_test)
    clean_predictions_all.extend(clean_pred)
    clean_p_right.extend(clean_right)
    clean_confidence.extend(clean_conf)

    print("Clean test trials:", len(test_idx))

    # Save clean trial predictions once.

    for local_i, global_i in enumerate(test_idx):

        trial_records.append({

            "seed": -1,

            "noise_std_uv": 0,

            "trial_index": int(global_i),

            "run": int(groups[global_i]),

            "true_label": int(y[global_i]),

            "clean_prediction": int(clean_pred[local_i]),

            "noisy_prediction": int(clean_pred[local_i]),

            "correct": int(
                clean_pred[local_i] == y[global_i]
            ),

            "prediction_changed": 0,

            "p_left": float(clean_left[local_i]),

            "p_right": float(clean_right[local_i]),

            "confidence": float(clean_conf[local_i])

        })

    # ----------------------------------------------
    # Repeat across independent noise seeds
    # ----------------------------------------------

    for seed in RANDOM_SEEDS:

        # A different noise pattern for each seed
        # and held-out fold.

        rng = np.random.default_rng(
            seed + fold * 10000
        )

        standard_noise = rng.normal(
            loc=0.0,
            scale=1.0,
            size=X_test_clean.shape
        )

        # Reuse the same standardized noise pattern
        # across noise levels within this seed.
        # Only its amplitude changes.

        for noise_level in NOISE_LEVELS_UV:

            print(
                f"Fold {fold} | Seed {seed:02d} | "
                f"Noise {noise_level} µV"
            )

            # Convert microvolts to volts.

            noise = (
                standard_noise
                * noise_level
                * 1e-6
            )

            X_test_noisy = (
                X_test_clean + noise
            )

            predictions = model.predict(
                X_test_noisy
            )

            probabilities = model.predict_proba(
                X_test_noisy
            )

            p_left = probabilities[:, left_col]
            p_right = probabilities[:, right_col]

            confidence = np.maximum(
                p_left,
                p_right
            )

            # --------------------------------------
            # Store predictions for seed aggregation
            # --------------------------------------

            key = (seed, noise_level)

            seed_data[key]["true"].extend(y_test)

            seed_data[key]["predictions"].extend(
                predictions
            )

            seed_data[key]["clean_predictions"].extend(
                clean_pred
            )

            seed_data[key]["p_right"].extend(
                p_right
            )

            seed_data[key]["confidence"].extend(
                confidence
            )

            # --------------------------------------
            # Save individual trial results
            # --------------------------------------

            for local_i, global_i in enumerate(test_idx):

                trial_records.append({

                    "seed": seed,

                    "noise_std_uv": noise_level,

                    "trial_index": int(global_i),

                    "run": int(groups[global_i]),

                    "true_label": int(y[global_i]),

                    "clean_prediction": int(
                        clean_pred[local_i]
                    ),

                    "noisy_prediction": int(
                        predictions[local_i]
                    ),

                    "correct": int(
                        predictions[local_i] == y[global_i]
                    ),

                    "prediction_changed": int(
                        predictions[local_i]
                        != clean_pred[local_i]
                    ),

                    "p_left": float(p_left[local_i]),

                    "p_right": float(p_right[local_i]),

                    "confidence": float(confidence[local_i])

                })


# --------------------------------------------------
# 6. CALCULATE CLEAN BASELINE
# --------------------------------------------------

print("\nCalculating clean baseline...")

clean_true = np.asarray(clean_true)

clean_predictions_all = np.asarray(
    clean_predictions_all
)

clean_p_right = np.asarray(clean_p_right)

clean_confidence = np.asarray(clean_confidence)

clean_accuracy = accuracy_score(
    clean_true,
    clean_predictions_all
)

clean_balanced_accuracy = balanced_accuracy_score(
    clean_true,
    clean_predictions_all
)

clean_brier = brier_score_loss(
    (clean_true == 2).astype(int),
    clean_p_right
)

clean_correct = (
    clean_true == clean_predictions_all
)

clean_mean_conf_correct = (
    float(clean_confidence[clean_correct].mean())
    if np.any(clean_correct)
    else np.nan
)

clean_mean_conf_incorrect = (
    float(clean_confidence[~clean_correct].mean())
    if np.any(~clean_correct)
    else np.nan
)

print("\nClean accuracy:", round(clean_accuracy, 4))

print(
    "Clean balanced accuracy:",
    round(clean_balanced_accuracy, 4)
)

print("Clean Brier score:", round(clean_brier, 4))


# --------------------------------------------------
# 7. CALCULATE METRICS FOR EACH SEED
# --------------------------------------------------

print("\nCalculating seed-level metrics...")

seed_records = []

for seed in RANDOM_SEEDS:

    for noise_level in NOISE_LEVELS_UV:

        key = (seed, noise_level)

        y_true = np.asarray(
            seed_data[key]["true"]
        )

        predictions = np.asarray(
            seed_data[key]["predictions"]
        )

        original_predictions = np.asarray(
            seed_data[key]["clean_predictions"]
        )

        p_right = np.asarray(
            seed_data[key]["p_right"]
        )

        confidence = np.asarray(
            seed_data[key]["confidence"]
        )

        correct = (
            y_true == predictions
        )

        prediction_changes = (
            predictions != original_predictions
        )

        accuracy = accuracy_score(
            y_true,
            predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_true,
            predictions
        )

        flip_rate = np.mean(
            prediction_changes
        )

        brier = brier_score_loss(
            (y_true == 2).astype(int),
            p_right
        )

        mean_conf_correct = (
            float(confidence[correct].mean())
            if np.any(correct)
            else np.nan
        )

        mean_conf_incorrect = (
            float(confidence[~correct].mean())
            if np.any(~correct)
            else np.nan
        )

        seed_records.append({

            "seed": seed,

            "noise_std_uv": noise_level,

            "total_trials": len(y_true),

            "accuracy": accuracy,

            "balanced_accuracy": balanced_accuracy,

            "incorrect_predictions": int(
                np.sum(~correct)
            ),

            "prediction_flips": int(
                np.sum(prediction_changes)
            ),

            "prediction_flip_rate": flip_rate,

            "mean_confidence": float(
                confidence.mean()
            ),

            "mean_confidence_correct": mean_conf_correct,

            "mean_confidence_incorrect": mean_conf_incorrect,

            "brier_score": brier

        })


seed_df = pd.DataFrame(seed_records)


# --------------------------------------------------
# 8. AGGREGATE RESULTS ACROSS SEEDS
# --------------------------------------------------

print("\n========== REPEATED-SEED SUMMARY ==========")

summary_records = []

# Clean baseline is evaluated once, not repeated.

summary_records.append({

    "noise_std_uv": 0,

    "noise_seeds": 0,

    "mean_accuracy": clean_accuracy,

    "std_accuracy": np.nan,

    "mean_balanced_accuracy": clean_balanced_accuracy,

    "std_balanced_accuracy": np.nan,

    "mean_prediction_flip_rate": 0.0,

    "std_prediction_flip_rate": np.nan,

    "mean_confidence": float(
        clean_confidence.mean()
    ),

    "std_confidence": np.nan,

    "mean_confidence_correct": clean_mean_conf_correct,

    "mean_confidence_incorrect": clean_mean_conf_incorrect,

    "mean_brier_score": clean_brier

})


for noise_level in NOISE_LEVELS_UV:

    subset = seed_df[
        seed_df["noise_std_uv"] == noise_level
    ]

    summary_records.append({

        "noise_std_uv": noise_level,

        "noise_seeds": len(subset),

        "mean_accuracy": subset["accuracy"].mean(),

        "std_accuracy": subset["accuracy"].std(),

        "mean_balanced_accuracy": (
            subset["balanced_accuracy"].mean()
        ),

        "std_balanced_accuracy": (
            subset["balanced_accuracy"].std()
        ),

        "mean_prediction_flip_rate": (
            subset["prediction_flip_rate"].mean()
        ),

        "std_prediction_flip_rate": (
            subset["prediction_flip_rate"].std()
        ),

        "mean_confidence": (
            subset["mean_confidence"].mean()
        ),

        "std_confidence": (
            subset["mean_confidence"].std()
        ),

        "mean_confidence_correct": (
            subset["mean_confidence_correct"].mean()
        ),

        "mean_confidence_incorrect": (
            subset["mean_confidence_incorrect"].mean()
        ),

        "mean_brier_score": (
            subset["brier_score"].mean()
        )

    })


summary_df = pd.DataFrame(summary_records)

print(
    summary_df.to_string(index=False)
)

print("===========================================")


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

trial_df = pd.DataFrame(trial_records)

trial_path = (
    RESULTS_DIR
    / "phase4_7_3_repeated_noise_trials.csv"
)

seed_path = (
    RESULTS_DIR
    / "phase4_7_3_repeated_noise_seeds.csv"
)

summary_path = (
    RESULTS_DIR
    / "phase4_7_3_repeated_noise_summary.csv"
)

trial_df.to_csv(
    trial_path,
    index=False
)

seed_df.to_csv(
    seed_path,
    index=False
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\nSaved individual trial results:", trial_path)

print("Saved seed-level results:", seed_path)

print("Saved aggregate summary:", summary_path)


# --------------------------------------------------
# 10. GENERATE ROBUSTNESS VISUALIZATIONS
# --------------------------------------------------

print("\nGenerating repeated-seed visualizations...")

fig, axes = plt.subplots(
    1,
    3,
    figsize=(17, 5)
)

noise_x = summary_df["noise_std_uv"]

# ----------------------------------------------
# Accuracy
# ----------------------------------------------

axes[0].errorbar(
    noise_x,
    summary_df["mean_accuracy"],
    yerr=summary_df["std_accuracy"].fillna(0),
    marker="o",
    capsize=4,
    label="Accuracy"
)

axes[0].errorbar(
    noise_x,
    summary_df["mean_balanced_accuracy"],
    yerr=summary_df["std_balanced_accuracy"].fillna(0),
    marker="s",
    capsize=4,
    label="Balanced accuracy"
)

axes[0].set_title(
    "Decoder Accuracy Across Noise Seeds"
)

axes[0].set_xlabel(
    "Added noise standard deviation (µV)"
)

axes[0].set_ylabel("Accuracy")

axes[0].set_ylim(0, 1)

axes[0].legend()

axes[0].grid(alpha=0.3)


# ----------------------------------------------
# Prediction flip rate
# ----------------------------------------------

axes[1].errorbar(
    noise_x,
    summary_df["mean_prediction_flip_rate"],
    yerr=summary_df[
        "std_prediction_flip_rate"
    ].fillna(0),
    marker="o",
    capsize=4
)

axes[1].set_title(
    "Prediction Flip Rate Across Noise Seeds"
)

axes[1].set_xlabel(
    "Added noise standard deviation (µV)"
)

axes[1].set_ylabel("Prediction flip rate")

axes[1].set_ylim(0, 1)

axes[1].grid(alpha=0.3)


# ----------------------------------------------
# Confidence
# ----------------------------------------------

axes[2].errorbar(
    noise_x,
    summary_df["mean_confidence"],
    yerr=summary_df["std_confidence"].fillna(0),
    marker="o",
    capsize=4
)

axes[2].set_title(
    "Classifier Confidence Across Noise Seeds"
)

axes[2].set_xlabel(
    "Added noise standard deviation (µV)"
)

axes[2].set_ylabel("Mean confidence")

axes[2].set_ylim(0, 1.05)

axes[2].grid(alpha=0.3)


plt.tight_layout()

figure_path = (
    FIGURE_DIR
    / "phase4_7_3_repeated_noise_validation.png"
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

print(
    "Expected noisy evaluations:",
    len(RANDOM_SEEDS)
    * len(NOISE_LEVELS_UV)
    * n_trials
)

print(
    "Actual noisy evaluations:",
    len(trial_df[trial_df["seed"] >= 0])
)

print(
    "Clean baseline evaluations:",
    len(trial_df[trial_df["seed"] == -1])
)

assert len(seed_df) == (
    len(RANDOM_SEEDS) * len(NOISE_LEVELS_UV)
)

assert len(trial_df[trial_df["seed"] == -1]) == n_trials

assert len(trial_df[trial_df["seed"] >= 0]) == (
    len(RANDOM_SEEDS)
    * len(NOISE_LEVELS_UV)
    * n_trials
)

print("\nAll validation checks passed.")

print("\nNEUROGUARD STAGE 4.7.3 COMPLETE!")
