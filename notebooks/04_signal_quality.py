
"""
NEUROGUARD
Phase 4.2: EEG Signal Quality Monitoring

Measures:
1. Peak-to-peak amplitude
2. RMS amplitude
3. Flatline channels
4. Non-finite values

This is an initial quality-screening prototype.
It does not establish clinical EEG safety.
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

# Initial diagnostic threshold for nearly flat channels.
# This is an engineering heuristic, not a clinical limit.
FLATLINE_THRESHOLD_UV = 0.1


# --------------------------------------------------
# 2. LOAD PREPROCESSED EEG
# --------------------------------------------------

print("\nLoading preprocessed EEG...")

epochs = mne.read_epochs(
    EPOCHS_PATH,
    preload=True
)

data = epochs.get_data()

# MNE EEG amplitudes are stored in volts.
# Convert to microvolts for easier interpretation.
data_uv = data * 1e6

n_epochs, n_channels, n_samples = data_uv.shape

print("\n========== DATA INFORMATION ==========")

print("Number of epochs:", n_epochs)
print("Number of channels:", n_channels)
print("Samples per epoch:", n_samples)
print("Sampling frequency:", epochs.info["sfreq"], "Hz")

print("======================================")


# --------------------------------------------------
# 3. CHECK FOR NON-FINITE VALUES
# --------------------------------------------------

print("\nChecking for invalid numerical values...")

finite_by_epoch = np.isfinite(data_uv).all(
    axis=(1, 2)
)

# Replace invalid values only for safe metric calculation.
# Their original presence is still recorded in finite_by_epoch.
safe_data = np.nan_to_num(
    data_uv,
    nan=0.0,
    posinf=0.0,
    neginf=0.0
)

invalid_epochs = np.sum(~finite_by_epoch)

print("Epochs containing invalid values:", invalid_epochs)


# --------------------------------------------------
# 4. CALCULATE SIGNAL AMPLITUDE METRICS
# --------------------------------------------------

print("\nCalculating signal-quality metrics...")

# Peak-to-peak amplitude for every channel in every epoch
channel_ptp = np.ptp(
    safe_data,
    axis=2
)

# RMS amplitude for every channel in every epoch
channel_rms = np.sqrt(
    np.mean(safe_data ** 2, axis=2)
)

# Maximum absolute voltage within each epoch
max_abs_amplitude = np.max(
    np.abs(safe_data),
    axis=(1, 2)
)

# Maximum peak-to-peak amplitude across channels
max_channel_ptp = np.max(
    channel_ptp,
    axis=1
)

# Mean RMS amplitude across channels
mean_channel_rms = np.mean(
    channel_rms,
    axis=1
)


# --------------------------------------------------
# 5. FLATLINE DETECTION
# --------------------------------------------------

print("\nChecking for nearly flat channels...")

flat_channels = (
    channel_ptp < FLATLINE_THRESHOLD_UV
)

flat_channel_count = np.sum(
    flat_channels,
    axis=1
)

flatline_epochs = flat_channel_count > 0

print(
    "Epochs containing nearly flat channels:",
    np.sum(flatline_epochs)
)


# --------------------------------------------------
# 6. GENERATE QUALITY REPORT
# --------------------------------------------------

run_ids = (
    epochs.metadata["run"].to_numpy()
    if epochs.metadata is not None
    and "run" in epochs.metadata.columns
    else np.full(n_epochs, -1)
)

labels = epochs.events[:, -1]

quality_status = []

for i in range(n_epochs):

    if not finite_by_epoch[i]:
        status = "REVIEW_NONFINITE"

    elif flatline_epochs[i]:
        status = "REVIEW_FLAT_CHANNEL"

    else:
        status = "PASS_INITIAL_CHECKS"

    quality_status.append(status)


quality_df = pd.DataFrame({

    "trial_index": np.arange(n_epochs),

    "run": run_ids,

    "true_label": labels,

    "max_peak_to_peak_uv": max_channel_ptp,

    "mean_rms_uv": mean_channel_rms,

    "max_absolute_amplitude_uv": max_abs_amplitude,

    "flat_channel_count": flat_channel_count,

    "finite_values": finite_by_epoch,

    "quality_status": quality_status

})


# --------------------------------------------------
# 7. PRINT QUALITY SUMMARY
# --------------------------------------------------

print("\n========== SIGNAL QUALITY REPORT ==========")

print("\nQuality status distribution:")

print(
    quality_df["quality_status"].value_counts()
)

print("\nPeak-to-peak amplitude percentiles (µV):")

print(
    np.percentile(
        max_channel_ptp,
        [5, 25, 50, 75, 95]
    )
)

print("\nMean RMS amplitude percentiles (µV):")

print(
    np.percentile(
        mean_channel_rms,
        [5, 25, 50, 75, 95]
    )
)

print("\nMaximum absolute amplitude percentiles (µV):")

print(
    np.percentile(
        max_abs_amplitude,
        [5, 25, 50, 75, 95]
    )
)

print("\n===========================================")


# --------------------------------------------------
# 8. SAVE QUALITY RESULTS
# --------------------------------------------------

output_path = (
    RESULTS_DIR / "phase4_signal_quality.csv"
)

quality_df.to_csv(
    output_path,
    index=False
)

print("\nSaved quality report:", output_path)


# --------------------------------------------------
# 9. VISUALIZE AMPLITUDE DISTRIBUTION
# --------------------------------------------------

print("\nGenerating signal-quality visualization...")

fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(
    max_channel_ptp,
    bins=12,
    edgecolor="black"
)

ax.set_title(
    "NeuroGuard: EEG Peak-to-Peak Amplitude Distribution"
)

ax.set_xlabel("Maximum channel peak-to-peak amplitude (µV)")
ax.set_ylabel("Number of EEG trials")

ax.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

figure_path = (
    FIGURE_DIR / "phase4_signal_quality.png"
)

plt.savefig(
    figure_path,
    dpi=150
)

plt.show()

print("\nSaved visualization:", figure_path)

print("\nNeuroGuard Stage 4.2 completed!")
