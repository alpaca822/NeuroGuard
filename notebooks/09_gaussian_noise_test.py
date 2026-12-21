
"""
NEUROGUARD
Phase 4.7.1: Gaussian Noise Robustness Testing

Purpose:
Evaluate how controlled Gaussian noise changes EEG
signal-quality measurements.

The original EEG recordings are never modified.
Noise is added only to temporary copies.

This is an experimental robustness test,
not a clinical EEG safety assessment.
"""

from pathlib import Path

import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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

FLATLINE_THRESHOLD_UV = 0.1

# Standard deviation of added Gaussian noise, in microvolts.
NOISE_LEVELS_UV = [0, 2, 5, 10, 20]

RANDOM_SEED = 42


# --------------------------------------------------
# 2. LOAD ORIGINAL EEG
# --------------------------------------------------

print("\nLoading original EEG recordings...")

epochs = mne.read_epochs(
    EPOCHS_PATH,
    preload=True
)

# Convert from volts to microvolts.
clean_data_uv = epochs.get_data() * 1e6

n_epochs, n_channels, n_samples = clean_data_uv.shape

print("\n========== DATA INFORMATION ==========")

print("Number of trials:", n_epochs)
print("Number of channels:", n_channels)
print("Samples per trial:", n_samples)
print("Sampling frequency:", epochs.info["sfreq"], "Hz")

print("======================================")


# --------------------------------------------------
# 3. PREPARE REPRODUCIBLE NOISE
# --------------------------------------------------

print("\nPreparing Gaussian noise...")

rng = np.random.default_rng(RANDOM_SEED)

# Generate one standard-normal noise pattern.
# Each noise condition uses a scaled version of it.
standard_noise = rng.normal(
    loc=0.0,
    scale=1.0,
    size=clean_data_uv.shape
)

print("Noise generator initialized.")
print("Random seed:", RANDOM_SEED)


# --------------------------------------------------
# 4. RETRIEVE TRIAL INFORMATION
# --------------------------------------------------

run_ids = (
    epochs.metadata["run"].to_numpy()
    if epochs.metadata is not None
    and "run" in epochs.metadata.columns
    else np.full(n_epochs, -1)
)

labels = epochs.events[:, -1]


# --------------------------------------------------
# 5. TEST EACH NOISE CONDITION
# --------------------------------------------------

print("\nStarting Gaussian noise experiments...")

all_results = []

for noise_std_uv in NOISE_LEVELS_UV:

    print(
        f"\nTesting noise standard deviation: "
        f"{noise_std_uv} µV"
    )

    # Create a temporary noisy copy.
    noisy_data_uv = (
        clean_data_uv
        + noise_std_uv * standard_noise
    )

    # ----------------------------------------------
    # Check numerical validity
    # ----------------------------------------------

    finite_by_epoch = np.isfinite(
        noisy_data_uv
    ).all(axis=(1, 2))

    safe_data = np.nan_to_num(
        noisy_data_uv,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # ----------------------------------------------
    # Calculate amplitude metrics
    # ----------------------------------------------

    channel_ptp = np.ptp(
        safe_data,
        axis=2
    )

    channel_rms = np.sqrt(
        np.mean(safe_data ** 2, axis=2)
    )

    max_abs_amplitude = np.max(
        np.abs(safe_data),
        axis=(1, 2)
    )

    max_channel_ptp = np.max(
        channel_ptp,
        axis=1
    )

    mean_channel_rms = np.mean(
        channel_rms,
        axis=1
    )

    # ----------------------------------------------
    # Detect flat channels
    # ----------------------------------------------

    flat_channels = (
        channel_ptp < FLATLINE_THRESHOLD_UV
    )

    flat_channel_count = np.sum(
        flat_channels,
        axis=1
    )

    # ----------------------------------------------
    # Assign quality status
    # ----------------------------------------------

    for i in range(n_epochs):

        if not finite_by_epoch[i]:
            status = "REVIEW_NONFINITE"

        elif flat_channel_count[i] > 0:
            status = "REVIEW_FLAT_CHANNEL"

        else:
            status = "PASS_INITIAL_CHECKS"

        all_results.append({

            "noise_std_uv": noise_std_uv,

            "trial_index": i,

            "run": run_ids[i],

            "true_label": labels[i],

            "max_peak_to_peak_uv": max_channel_ptp[i],

            "mean_rms_uv": mean_channel_rms[i],

            "max_absolute_amplitude_uv": max_abs_amplitude[i],

            "flat_channel_count": flat_channel_count[i],

            "finite_values": finite_by_epoch[i],

            "quality_status": status

        })

    print(
        "Trials passing initial checks:",
        np.sum(
            finite_by_epoch
            & (flat_channel_count == 0)
        ),
        "/",
        n_epochs
    )


# --------------------------------------------------
# 6. CREATE RESULTS DATAFRAME
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

print("\n========== TRIAL RESULTS ==========")

print(
    results_df[
        [
            "noise_std_uv",
            "quality_status"
        ]
    ].groupby(
        ["noise_std_uv", "quality_status"]
    ).size()
)

print("===================================")


# --------------------------------------------------
# 7. SUMMARIZE EACH NOISE CONDITION
# --------------------------------------------------

summary_df = (
    results_df
    .groupby("noise_std_uv")
    .agg(

        total_trials=("trial_index", "count"),

        median_peak_to_peak_uv=(
            "max_peak_to_peak_uv",
            "median"
        ),

        median_mean_rms_uv=(
            "mean_rms_uv",
            "median"
        ),

        median_max_absolute_uv=(
            "max_absolute_amplitude_uv",
            "median"
        ),

        flatline_trials=(
            "flat_channel_count",
            lambda x: (x > 0).sum()
        ),

        invalid_trials=(
            "finite_values",
            lambda x: (~x).sum()
        ),

        passing_trials=(
            "quality_status",
            lambda x: (x == "PASS_INITIAL_CHECKS").sum()
        )

    )
    .reset_index()
)


print("\n========== NOISE EXPERIMENT SUMMARY ==========")

print(
    summary_df.to_string(index=False)
)

print("==============================================")


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

trial_output = (
    RESULTS_DIR / "phase4_7_gaussian_noise_trials.csv"
)

summary_output = (
    RESULTS_DIR / "phase4_7_gaussian_noise_summary.csv"
)

results_df.to_csv(
    trial_output,
    index=False
)

summary_df.to_csv(
    summary_output,
    index=False
)

print("\nSaved trial results:", trial_output)
print("Saved summary:", summary_output)


# --------------------------------------------------
# 9. VISUALIZE NOISE EFFECTS
# --------------------------------------------------

print("\nGenerating robustness visualization...")

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)

# Median RMS amplitude
axes[0].plot(
    summary_df["noise_std_uv"],
    summary_df["median_mean_rms_uv"],
    marker="o"
)

axes[0].set_title(
    "Effect of Gaussian Noise on EEG RMS"
)

axes[0].set_xlabel(
    "Added noise standard deviation (µV)"
)

axes[0].set_ylabel(
    "Median mean channel RMS (µV)"
)

axes[0].grid(alpha=0.3)


# Median peak-to-peak amplitude
axes[1].plot(
    summary_df["noise_std_uv"],
    summary_df["median_peak_to_peak_uv"],
    marker="o"
)

axes[1].set_title(
    "Effect of Gaussian Noise on Peak-to-Peak Amplitude"
)

axes[1].set_xlabel(
    "Added noise standard deviation (µV)"
)

axes[1].set_ylabel(
    "Median maximum channel peak-to-peak (µV)"
)

axes[1].grid(alpha=0.3)


plt.tight_layout()

figure_path = (
    FIGURE_DIR / "phase4_7_gaussian_noise.png"
)

plt.savefig(
    figure_path,
    dpi=150
)

plt.show()

print("\nSaved visualization:", figure_path)

print("\nNEUROGUARD STAGE 4.7.1 COMPLETE!")
