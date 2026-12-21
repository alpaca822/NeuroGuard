
"""
NEUROGUARD
Phase 4.7.5: Band-Limited Noise Validation

Purpose:
Compare broadband and 7-30 Hz band-limited Gaussian
noise to determine whether decoder degradation persists
when synthetic noise occupies the EEG passband.

Method:
- Leave-One-Run-Out cross-validation
- CSP + LDA
- Train exclusively on clean EEG
- 20 independent random seeds
- Four noise levels
- Paired broadband and band-limited noise patterns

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

LOW_CUTOFF_HZ = 7.0
HIGH_CUTOFF_HZ = 30.0

NOISE_LEVELS_UV = [2, 5, 10, 20]

RANDOM_SEEDS = list(range(20))

RANDOM_SEED_OFFSET = 10000

# Padding reduces filter edge effects.
PADDING_SECONDS = 3.0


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

sfreq = float(epochs.info["sfreq"])

n_trials, n_channels, n_samples = X.shape

print("\n========== DATA INFORMATION ==========")

print("Trials:", n_trials)
print("Channels:", n_channels)
print("Samples:", n_samples)
print("Sampling frequency:", sfreq, "Hz")
print("Runs:", np.unique(groups))
print("Filter range:", LOW_CUTOFF_HZ, "-", HIGH_CUTOFF_HZ, "Hz")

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
# 4. PREPARE NOISE NORMALIZATION
# --------------------------------------------------

def normalize_noise(noise):

    noise_std = np.std(
        noise,
        axis=-1,
        keepdims=True
    )

    if np.any(noise_std < 1e-12):
        raise ValueError(
            "Noise normalization encountered a near-zero signal."
        )

    return noise / noise_std


# --------------------------------------------------
# 5. FILTER GAUSSIAN NOISE
# --------------------------------------------------

def create_bandlimited_noise(
    standard_noise,
    sampling_frequency
):

    """
    Apply the same 7-30 Hz FIR filtering configuration
    used in Phase 2.

    Noise is padded before filtering to reduce edge effects.
    The central original-length segment is then extracted.

    The result is normalized independently for each
    trial and channel.
    """

    padding_samples = int(
        round(PADDING_SECONDS * sampling_frequency)
    )

    # Add reflected padding around every trial/channel.
    padded_noise = np.pad(
        standard_noise,
        (
            (0, 0),
            (0, 0),
            (padding_samples, padding_samples)
        ),
        mode="reflect"
    )

    # Apply the same frequency boundaries and principal
    # FIR filter settings as the original preprocessing.
    filtered_noise = mne.filter.filter_data(
        padded_noise,
        sfreq=sampling_frequency,
        l_freq=LOW_CUTOFF_HZ,
        h_freq=HIGH_CUTOFF_HZ,
        method="fir",
        phase="zero",
        fir_window="hamming",
        fir_design="firwin",
        verbose="ERROR"
    )

    # Remove the reflected padding.
    filtered_noise = filtered_noise[
        ...,
        padding_samples:padding_samples + standard_noise.shape[-1]
    ]

    # Give each trial/channel the requested noise SD.
    return normalize_noise(filtered_noise)


# --------------------------------------------------
# 6. INITIALIZE EXPERIMENT STORAGE
# --------------------------------------------------

print("\nPreparing paired noise experiments...")

logo = LeaveOneGroupOut()

noise_types = [
    "broadband",
    "band_limited"
]

seed_data = {}

for noise_type in noise_types:

    for seed in RANDOM_SEEDS:

        for noise_level in NOISE_LEVELS_UV:

            seed_data[
                (noise_type, seed, noise_level)
            ] = {

                "true": [],
                "predictions": [],
                "clean_predictions": [],
                "p_right": [],
                "confidence": []

            }

trial_records = []

clean_true = []
clean_predictions_all = []
clean_p_right = []
clean_confidence = []


# --------------------------------------------------
# 7. LEAVE-ONE-RUN-OUT EVALUATION
# --------------------------------------------------

print("\nStarting band-limited noise validation...")

for fold, (train_idx, test_idx) in enumerate(
    logo.split(X, y, groups),
    start=1
):

    print(f"\n========== FOLD {fold} ==========")

    print("Training runs:", np.unique(groups[train_idx]))

    print("Held-out run:", np.unique(groups[test_idx]))

    X_train = X[train_idx]
    y_train = y[train_idx]

    X_test_clean = X[test_idx]
    y_test = y[test_idx]

    # ----------------------------------------------
    # Train exclusively on clean training EEG
    # ----------------------------------------------

    model = create_decoder()

    model.fit(
        X_train,
        y_train
    )

    # ----------------------------------------------
    # Clean baseline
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

    clean_p_left = clean_probabilities[:, left_col]
    clean_p_right_fold = clean_probabilities[:, right_col]

    clean_conf = np.maximum(
        clean_p_left,
        clean_p_right_fold
    )

    clean_true.extend(y_test)
    clean_predictions_all.extend(clean_predictions)
    clean_p_right.extend(clean_p_right_fold)
    clean_confidence.extend(clean_conf)

    print("Clean test trials:", len(test_idx))

    for local_i, global_i in enumerate(test_idx):

        trial_records.append({

            "noise_type": "clean_baseline",

            "seed": -1,

            "noise_std_uv": 0,

            "trial_index": int(global_i),

            "run": int(groups[global_i]),

            "true_label": int(y[global_i]),

            "clean_prediction": int(
                clean_predictions[local_i]
            ),

            "noisy_prediction": int(
                clean_predictions[local_i]
            ),

            "correct": int(
                clean_predictions[local_i] == y[global_i]
            ),

            "prediction_changed": 0,

            "p_left": float(clean_p_left[local_i]),

            "p_right": float(clean_p_right_fold[local_i]),

            "confidence": float(clean_conf[local_i])

        })

    # ----------------------------------------------
    # Repeated-seed experiments
    # ----------------------------------------------

    for seed in RANDOM_SEEDS:

        rng = np.random.default_rng(
            seed + fold * RANDOM_SEED_OFFSET
        )

        # Generate one Gaussian pattern per held-out fold/seed.
        standard_noise = rng.normal(
            loc=0.0,
            scale=1.0,
            size=X_test_clean.shape
        )

        # Normalize broadband noise.
        broadband_noise = normalize_noise(
            standard_noise
        )

        # Filter the SAME underlying Gaussian pattern.
        bandlimited_noise = create_bandlimited_noise(
            standard_noise,
            sfreq
        )

        noise_patterns = {

            "broadband": broadband_noise,

            "band_limited": bandlimited_noise

        }

        if seed % 5 == 0:
            print(f"\nProcessing seed {seed:02d}")

        for noise_type, noise_pattern in noise_patterns.items():

            for noise_level in NOISE_LEVELS_UV:

                # Convert microvolts to volts.
                noise = (
                    noise_pattern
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

                key = (
                    noise_type,
                    seed,
                    noise_level
                )

                # Store data for seed-level aggregation.
                seed_data[key]["true"].extend(y_test)

                seed_data[key]["predictions"].extend(
                    predictions
                )

                seed_data[key]["clean_predictions"].extend(
                    clean_predictions
                )

                seed_data[key]["p_right"].extend(
                    p_right
                )

                seed_data[key]["confidence"].extend(
                    confidence
                )

                # Save individual trial results.
                for local_i, global_i in enumerate(test_idx):

                    trial_records.append({

                        "noise_type": noise_type,

                        "seed": seed,

                        "noise_std_uv": noise_level,

                        "trial_index": int(global_i),

                        "run": int(groups[global_i]),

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

                        "p_left": float(p_left[local_i]),

                        "p_right": float(p_right[local_i]),

                        "confidence": float(confidence[local_i])

                    })


# --------------------------------------------------
# 8. CALCULATE CLEAN BASELINE METRICS
# --------------------------------------------------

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

print("\n========== CLEAN BASELINE ==========")

print("Accuracy:", round(clean_accuracy, 4))

print(
    "Balanced accuracy:",
    round(clean_balanced_accuracy, 4)
)

print("Brier score:", round(clean_brier, 4))


# --------------------------------------------------
# 9. CALCULATE SEED-LEVEL METRICS
# --------------------------------------------------

print("\nCalculating seed-level metrics...")

seed_records = []

for key, values in seed_data.items():

    noise_type, seed, noise_level = key

    y_true = np.asarray(values["true"])

    predictions = np.asarray(
        values["predictions"]
    )

    clean_pred = np.asarray(
        values["clean_predictions"]
    )

    p_right = np.asarray(values["p_right"])

    confidence = np.asarray(values["confidence"])

    correct = (
        predictions == y_true
    )

    prediction_changes = (
        predictions != clean_pred
    )

    seed_records.append({

        "noise_type": noise_type,

        "seed": seed,

        "noise_std_uv": noise_level,

        "accuracy": accuracy_score(
            y_true,
            predictions
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true,
            predictions
        ),

        "prediction_flip_rate": float(
            np.mean(prediction_changes)
        ),

        "mean_confidence": float(
            confidence.mean()
        ),

        "mean_confidence_correct": (
            float(confidence[correct].mean())
            if np.any(correct)
            else np.nan
        ),

        "mean_confidence_incorrect": (
            float(confidence[~correct].mean())
            if np.any(~correct)
            else np.nan
        ),

        "brier_score": brier_score_loss(
            (y_true == 2).astype(int),
            p_right
        ),

        "predicted_left_fraction": float(
            np.mean(predictions == 1)
        )

    })


seed_df = pd.DataFrame(seed_records)


# --------------------------------------------------
# 10. AGGREGATE ACROSS RANDOM SEEDS
# --------------------------------------------------

summary_records = []

# Clean baseline is calculated once.
summary_records.append({

    "noise_type": "clean_baseline",

    "noise_std_uv": 0,

    "noise_seeds": 0,

    "mean_accuracy": clean_accuracy,

    "std_accuracy": np.nan,

    "mean_balanced_accuracy": clean_balanced_accuracy,

    "mean_prediction_flip_rate": 0.0,

    "mean_confidence": float(clean_confidence.mean()),

    "mean_confidence_correct": float(
        clean_confidence[
            clean_predictions_all == clean_true
        ].mean()
    ),

    "mean_confidence_incorrect": float(
        clean_confidence[
            clean_predictions_all != clean_true
        ].mean()
    ),

    "mean_brier_score": clean_brier

})


for (noise_type, noise_level), subset in seed_df.groupby(
    ["noise_type", "noise_std_uv"]
):

    summary_records.append({

        "noise_type": noise_type,

        "noise_std_uv": noise_level,

        "noise_seeds": len(subset),

        "mean_accuracy": subset["accuracy"].mean(),

        "std_accuracy": subset["accuracy"].std(),

        "mean_balanced_accuracy": (
            subset["balanced_accuracy"].mean()
        ),

        "mean_prediction_flip_rate": (
            subset["prediction_flip_rate"].mean()
        ),

        "mean_confidence": (
            subset["mean_confidence"].mean()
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

print("\n========== NOISE TYPE COMPARISON ==========")

print(
    summary_df.to_string(index=False)
)

print("===========================================")


# --------------------------------------------------
# 11. SAVE RESULTS
# --------------------------------------------------

trial_df = pd.DataFrame(trial_records)

trial_path = (
    RESULTS_DIR
    / "phase4_7_5_bandlimited_noise_trials.csv"
)

seed_path = (
    RESULTS_DIR
    / "phase4_7_5_bandlimited_noise_seeds.csv"
)

summary_path = (
    RESULTS_DIR
    / "phase4_7_5_bandlimited_noise_summary.csv"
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

print("\nSaved trial results:", trial_path)

print("Saved seed-level results:", seed_path)

print("Saved summary:", summary_path)


# --------------------------------------------------
# 12. VISUALIZE COMPARISON
# --------------------------------------------------

print("\nGenerating noise comparison visualization...")

fig, axes = plt.subplots(
    1,
    3,
    figsize=(17, 5)
)

plot_data = summary_df[
    summary_df["noise_type"] != "clean_baseline"
]

for noise_type in noise_types:

    subset = plot_data[
        plot_data["noise_type"] == noise_type
    ].sort_values("noise_std_uv")

    label = (
        "Broadband noise"
        if noise_type == "broadband"
        else "7-30 Hz band-limited noise"
    )

    # Accuracy
    axes[0].errorbar(
        subset["noise_std_uv"],
        subset["mean_accuracy"],
        yerr=subset["std_accuracy"],
        marker="o",
        capsize=4,
        label=label
    )

    # Prediction flip rate
    axes[1].plot(
        subset["noise_std_uv"],
        subset["mean_prediction_flip_rate"],
        marker="o",
        label=label
    )

    # Confidence
    axes[2].plot(
        subset["noise_std_uv"],
        subset["mean_confidence"],
        marker="o",
        label=label
    )


axes[0].axhline(
    clean_accuracy,
    linestyle="--",
    label="Clean baseline"
)

axes[0].set_title(
    "Decoder Accuracy by Noise Type"
)

axes[0].set_xlabel("Noise standard deviation (µV)")
axes[0].set_ylabel("Accuracy")
axes[0].set_ylim(0, 1)
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)


axes[1].set_title(
    "Prediction Changes by Noise Type"
)

axes[1].set_xlabel("Noise standard deviation (µV)")
axes[1].set_ylabel("Prediction flip rate")
axes[1].set_ylim(0, 1)
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)


axes[2].set_title(
    "Confidence by Noise Type"
)

axes[2].set_xlabel("Noise standard deviation (µV)")
axes[2].set_ylabel("Mean confidence")
axes[2].set_ylim(0, 1.05)
axes[2].legend(fontsize=8)
axes[2].grid(alpha=0.3)


plt.tight_layout()

figure_path = (
    FIGURE_DIR
    / "phase4_7_5_noise_type_comparison.png"
)

plt.savefig(
    figure_path,
    dpi=150
)

plt.show()

print("\nSaved visualization:", figure_path)


# --------------------------------------------------
# 13. FINAL VALIDATION
# --------------------------------------------------

print("\n========== VALIDATION CHECKS ==========")

expected_noisy = (
    len(noise_types)
    * len(RANDOM_SEEDS)
    * len(NOISE_LEVELS_UV)
    * n_trials
)

actual_noisy = len(
    trial_df[trial_df["seed"] >= 0]
)

actual_clean = len(
    trial_df[trial_df["seed"] == -1]
)

print("Expected noisy evaluations:", expected_noisy)

print("Actual noisy evaluations:", actual_noisy)

print("Clean baseline evaluations:", actual_clean)

assert actual_noisy == expected_noisy

assert actual_clean == n_trials

assert len(seed_df) == (
    len(noise_types)
    * len(RANDOM_SEEDS)
    * len(NOISE_LEVELS_UV)
)

print("\nAll validation checks passed.")

print("\nNEUROGUARD STAGE 4.7.5 COMPLETE!")
