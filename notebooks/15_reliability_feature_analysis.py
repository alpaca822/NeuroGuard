
"""
NEUROGUARD
Phase 4.8.1: Reliability Feature Engineering

Purpose:
Identify EEG features that distinguish clean recordings
from synthetically perturbed recordings.

Features:
1. Mean channel RMS
2. Maximum channel RMS
3. Median channel peak-to-peak amplitude
4. Maximum channel peak-to-peak amplitude
5. Maximum absolute amplitude
6. Mean line length
7. Mu-band power (8-13 Hz)
8. Beta-band power (13-30 Hz)

Method:
- Leave-One-Run-Out evaluation
- 20 independent random seeds
- 2 and 5 microvolt band-limited Gaussian noise
- Training-only reference statistics

This is an exploratory software experiment.
It does not establish clinical EEG safety.
"""

from pathlib import Path

import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import welch
from scipy.integrate import trapezoid

from sklearn.model_selection import LeaveOneGroupOut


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

NOISE_LEVELS_UV = [2, 5]

RANDOM_SEEDS = list(range(20))

PADDING_SECONDS = 3.0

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

sfreq = float(epochs.info["sfreq"])

n_trials, n_channels, n_samples = X.shape

print("\n========== DATA INFORMATION ==========")

print("Trials:", n_trials)
print("Channels:", n_channels)
print("Samples:", n_samples)
print("Sampling frequency:", sfreq)
print("Runs:", np.unique(groups))

print("======================================")


# --------------------------------------------------
# 3. EXTRACT EEG FEATURES
# --------------------------------------------------

def extract_features(data):

    """
    Extract eight features from every EEG epoch.

    Input:
        data shape = trials x channels x samples
        Units = volts

    Output:
        Pandas DataFrame with one row per trial.
    """

    # Convert volts to microvolts.
    data_uv = data * 1e6

    # ----------------------------------------------
    # Time-domain features
    # ----------------------------------------------

    channel_rms = np.sqrt(
        np.mean(data_uv ** 2, axis=2)
    )

    channel_ptp = np.ptp(
        data_uv,
        axis=2
    )

    mean_channel_rms = np.mean(
        channel_rms,
        axis=1
    )

    max_channel_rms = np.max(
        channel_rms,
        axis=1
    )

    median_channel_ptp = np.median(
        channel_ptp,
        axis=1
    )

    max_channel_ptp = np.max(
        channel_ptp,
        axis=1
    )

    max_absolute_amplitude = np.max(
        np.abs(data_uv),
        axis=(1, 2)
    )

    # Mean absolute change in signal amplitude
    # per second, averaged across channels.

    mean_line_length = (
        np.mean(
            np.abs(np.diff(data_uv, axis=2)),
            axis=(1, 2)
        )
        * sfreq
    )

    # ----------------------------------------------
    # Frequency-domain features
    # ----------------------------------------------

    frequencies, psd = welch(
        data,
        fs=sfreq,
        nperseg=min(256, n_samples),
        axis=-1
    )

    # Mu / alpha frequency range.
    mu_mask = (
        (frequencies >= 8.0)
        & (frequencies < 13.0)
    )

    # Beta frequency range.
    beta_mask = (
        (frequencies >= 13.0)
        & (frequencies <= 30.0)
    )

    mu_power = trapezoid(
        psd[..., mu_mask],
        frequencies[mu_mask],
        axis=-1
    )

    beta_power = trapezoid(
        psd[..., beta_mask],
        frequencies[beta_mask],
        axis=-1
    )

    # Average power across channels.
    # Convert V^2 to microvolt^2.
    mean_mu_power = (
        np.mean(mu_power, axis=1) * 1e12
    )

    mean_beta_power = (
        np.mean(beta_power, axis=1) * 1e12
    )

    # Log transformation helps manage
    # the wide range of power values.
    log_mu_power = np.log10(
        np.maximum(mean_mu_power, 1e-12)
    )

    log_beta_power = np.log10(
        np.maximum(mean_beta_power, 1e-12)
    )

    return pd.DataFrame({

        "mean_channel_rms_uv": mean_channel_rms,

        "max_channel_rms_uv": max_channel_rms,

        "median_channel_ptp_uv": median_channel_ptp,

        "max_channel_ptp_uv": max_channel_ptp,

        "max_absolute_amplitude_uv": max_absolute_amplitude,

        "mean_line_length_uv_s": mean_line_length,

        "log_mu_bandpower_uv2": log_mu_power,

        "log_beta_bandpower_uv2": log_beta_power

    })


# --------------------------------------------------
# 4. CREATE BAND-LIMITED NOISE
# --------------------------------------------------

def create_bandlimited_noise(
    shape,
    rng
):

    """
    Generate Gaussian noise, apply the original
    7-30 Hz FIR filtering configuration, and normalize
    each trial/channel to unit standard deviation.
    """

    standard_noise = rng.normal(
        loc=0.0,
        scale=1.0,
        size=shape
    )

    padding_samples = int(
        round(PADDING_SECONDS * sfreq)
    )

    padded_noise = np.pad(
        standard_noise,
        (
            (0, 0),
            (0, 0),
            (padding_samples, padding_samples)
        ),
        mode="reflect"
    )

    filtered_noise = mne.filter.filter_data(
        padded_noise,
        sfreq=sfreq,
        l_freq=LOW_CUTOFF_HZ,
        h_freq=HIGH_CUTOFF_HZ,
        method="fir",
        phase="zero",
        fir_window="hamming",
        fir_design="firwin",
        verbose="ERROR"
    )

    filtered_noise = filtered_noise[
        ...,
        padding_samples:padding_samples + shape[-1]
    ]

    noise_std = np.std(
        filtered_noise,
        axis=-1,
        keepdims=True
    )

    if np.any(noise_std < 1e-12):
        raise ValueError(
            "Generated noise has near-zero standard deviation."
        )

    normalized_noise = (
        filtered_noise / noise_std
    )

    return normalized_noise


# --------------------------------------------------
# 5. PREPARE CROSS-VALIDATION
# --------------------------------------------------

print("\nPreparing feature extraction...")

logo = LeaveOneGroupOut()

feature_records = []

deviation_records = []


# --------------------------------------------------
# 6. PROCESS EACH HELD-OUT RUN
# --------------------------------------------------

for fold, (train_idx, test_idx) in enumerate(
    logo.split(X, y, groups),
    start=1
):

    print(f"\n========== FOLD {fold} ==========")

    print("Training runs:", np.unique(groups[train_idx]))

    print("Held-out run:", np.unique(groups[test_idx]))

    X_train = X[train_idx]

    X_test = X[test_idx]

    # ----------------------------------------------
    # Extract clean training reference features
    # ----------------------------------------------

    train_features = extract_features(X_train)

    train_features["fold"] = fold

    train_features["split"] = "reference_train"

    train_features["condition"] = "clean"

    train_features["noise_std_uv"] = 0

    train_features["seed"] = -1

    train_features["trial_index"] = train_idx

    train_features["run"] = groups[train_idx]

    train_features["true_label"] = y[train_idx]

    feature_records.append(train_features)

    # ----------------------------------------------
    # Establish training-only reference statistics
    # ----------------------------------------------

    reference = {}

    for feature in FEATURE_NAMES:

        values = train_features[feature].to_numpy()

        center = np.median(values)

        mad = np.median(
            np.abs(values - center)
        )

        scale = 1.4826 * mad

        # Fallback if a feature has almost no
        # variation in the training data.

        if scale < 1e-9:

            scale = np.std(values)

        if scale < 1e-9:

            scale = 1e-9

        reference[feature] = (
            center,
            scale
        )

    # ----------------------------------------------
    # Define a helper for held-out feature analysis
    # ----------------------------------------------

    def evaluate_condition(
        data,
        condition,
        noise_level,
        seed
    ):

        features = extract_features(data)

        features["fold"] = fold

        features["split"] = "heldout"

        features["condition"] = condition

        features["noise_std_uv"] = noise_level

        features["seed"] = seed

        features["trial_index"] = test_idx

        features["run"] = groups[test_idx]

        features["true_label"] = y[test_idx]

        feature_records.append(features)

        # Calculate robust deviations from
        # clean training reference distributions.

        for feature in FEATURE_NAMES:

            center, scale = reference[feature]

            values = features[feature].to_numpy()

            robust_z = np.abs(
                (values - center) / scale
            )

            for local_i, global_i in enumerate(test_idx):

                deviation_records.append({

                    "fold": fold,

                    "condition": condition,

                    "noise_std_uv": noise_level,

                    "seed": seed,

                    "trial_index": int(global_i),

                    "run": int(groups[global_i]),

                    "feature": feature,

                    "absolute_robust_z": float(
                        robust_z[local_i]
                    )

                })

    # ----------------------------------------------
    # Clean held-out EEG
    # ----------------------------------------------

    evaluate_condition(
        X_test,
        condition="clean_test",
        noise_level=0,
        seed=-1
    )

    # ----------------------------------------------
    # Repeated noise experiments
    # ----------------------------------------------

    for seed in RANDOM_SEEDS:

        rng = np.random.default_rng(
            seed + fold * 10000
        )

        noise_pattern = create_bandlimited_noise(
            X_test.shape,
            rng
        )

        for noise_level in NOISE_LEVELS_UV:

            noise = (
                noise_pattern
                * noise_level
                * 1e-6
            )

            X_noisy = X_test + noise

            evaluate_condition(
                X_noisy,
                condition="bandlimited_noise",
                noise_level=noise_level,
                seed=seed
            )

    print("Fold completed:", fold)


# --------------------------------------------------
# 7. COMBINE FEATURE DATASETS
# --------------------------------------------------

print("\nCombining feature datasets...")

feature_df = pd.concat(
    feature_records,
    ignore_index=True
)

deviation_df = pd.DataFrame(
    deviation_records
)

print("Total feature records:", len(feature_df))

print("Total deviation records:", len(deviation_df))


# --------------------------------------------------
# 8. SUMMARIZE FEATURE DISTRIBUTION SHIFTS
# --------------------------------------------------

print("\nCalculating feature distribution shifts...")

feature_summary = (
    deviation_df
    .groupby(
        ["condition", "noise_std_uv", "feature"]
    )
    .agg(

        mean_absolute_robust_z=(
            "absolute_robust_z",
            "mean"
        ),

        median_absolute_robust_z=(
            "absolute_robust_z",
            "median"
        ),

        percentage_above_3=(
            "absolute_robust_z",
            lambda values: (
                np.mean(values > 3) * 100
            )
        ),

        observations=(
            "absolute_robust_z",
            "count"
        )

    )
    .reset_index()
)


print("\n========== FEATURE SHIFT SUMMARY ==========")

print(
    feature_summary.to_string(index=False)
)

print("===========================================")


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

feature_path = (
    RESULTS_DIR
    / "phase4_8_feature_dataset.csv"
)

deviation_path = (
    RESULTS_DIR
    / "phase4_8_feature_deviations.csv"
)

summary_path = (
    RESULTS_DIR
    / "phase4_8_feature_shift_summary.csv"
)

feature_df.to_csv(
    feature_path,
    index=False
)

deviation_df.to_csv(
    deviation_path,
    index=False
)

feature_summary.to_csv(
    summary_path,
    index=False
)

print("\nSaved feature dataset:", feature_path)

print("Saved deviation dataset:", deviation_path)

print("Saved feature summary:", summary_path)


# --------------------------------------------------
# 10. VISUALIZE FEATURE DISTRIBUTION SHIFTS
# --------------------------------------------------

print("\nGenerating feature shift visualization...")

fig, axes = plt.subplots(
    2,
    4,
    figsize=(18, 9)
)

axes = axes.flatten()

condition_order = [
    ("clean_test", 0, "Clean"),
    ("bandlimited_noise", 2, "2 µV"),
    ("bandlimited_noise", 5, "5 µV")
]

for i, feature in enumerate(FEATURE_NAMES):

    ax = axes[i]

    values_to_plot = []

    labels = []

    for condition, noise_level, label in condition_order:

        subset = deviation_df[
            (deviation_df["condition"] == condition)
            & (deviation_df["noise_std_uv"] == noise_level)
            & (deviation_df["feature"] == feature)
        ]

        values_to_plot.append(
            subset["absolute_robust_z"].to_numpy()
        )

        labels.append(label)

    ax.boxplot(
        values_to_plot,
        tick_labels=labels,
        showfliers=False
    )

    ax.set_title(feature.replace("_", "\n"), fontsize=9)

    ax.set_ylabel("Absolute robust deviation")

    ax.grid(
        axis="y",
        alpha=0.3
    )


plt.suptitle(
    "NeuroGuard: EEG Feature Distribution Shifts",
    fontsize=15
)

plt.tight_layout()

figure_path = (
    FIGURE_DIR
    / "phase4_8_feature_distribution_shifts.png"
)

plt.savefig(
    figure_path,
    dpi=150
)

plt.show()

print("\nSaved visualization:", figure_path)


# --------------------------------------------------
# 11. VALIDATION CHECKS
# --------------------------------------------------

print("\n========== VALIDATION CHECKS ==========")

expected_train = (
    len(np.unique(groups))
    * (n_trials - n_trials // len(np.unique(groups)))
)

expected_clean_test = n_trials

expected_noisy = (
    len(RANDOM_SEEDS)
    * len(NOISE_LEVELS_UV)
    * n_trials
)

actual_train = len(
    feature_df[
        feature_df["split"] == "reference_train"
    ]
)

actual_clean_test = len(
    feature_df[
        feature_df["condition"] == "clean_test"
    ]
)

actual_noisy = len(
    feature_df[
        feature_df["condition"] == "bandlimited_noise"
    ]
)

print("Training reference records:", actual_train)

print("Clean held-out records:", actual_clean_test)

print("Noisy held-out records:", actual_noisy)

print("Expected noisy records:", expected_noisy)

assert actual_train == expected_train

assert actual_clean_test == expected_clean_test

assert actual_noisy == expected_noisy

assert len(feature_df) == (
    actual_train
    + actual_clean_test
    + actual_noisy
)

assert not feature_df[FEATURE_NAMES].isna().any().any()

print("\nAll validation checks passed.")

print("\nNEUROGUARD STAGE 4.8.1 COMPLETE!")
