
"""
NEUROGUARD
Phase 2: EEG Preprocessing

Dataset: PhysioNet EEG Motor Movement/Imagery
Subject: 1
Runs: 4, 8, 12
Classes: Left-hand vs Right-hand motor imagery
"""

from pathlib import Path

import mne
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from mne.datasets import eegbci
from mne.io import read_raw_edf, concatenate_raws
from mne.channels import make_standard_montage


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

SUBJECT = 1
RUNS = [4, 8, 12]

DATA_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
FIGURE_DIR = Path("figures")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Channels surrounding the sensorimotor cortex
MOTOR_CHANNELS = [
    "FC3", "FCz", "FC4",
    "C3", "C1", "Cz", "C2", "C4",
    "CP3", "CPz", "CP4"
]

# Event labels
EVENT_ID = {
    "left_hand_imagery": 1,
    "right_hand_imagery": 2
}


# --------------------------------------------------
# 2–6. LOAD, FILTER, AND EPOCH EACH RUN SEPARATELY
# --------------------------------------------------

print("\nLoading EEG recordings...")

eeg_files = eegbci.load_data(
    subjects=[SUBJECT],
    runs=RUNS,
    path=str(DATA_DIR),
    update_path=False
)

epochs_by_run = []

for run, file in zip(RUNS, eeg_files):

    print(f"\nProcessing run {run}...")

    # Load one recording
    raw = read_raw_edf(file, preload=True)

    eegbci.standardize(raw)

    montage = make_standard_montage("spherical_1005")
    raw.set_montage(montage, on_missing="ignore")

    raw.annotations.rename({
        "T1": "left_hand_imagery",
        "T2": "right_hand_imagery"
    })

    # Bandpass filtering
    raw.filter(
        l_freq=7.0,
        h_freq=30.0,
        picks="eeg"
    )

    # Select motor-related channels
    raw.pick(MOTOR_CHANNELS)

    # Identify events
    events, event_id = mne.events_from_annotations(
        raw,
        event_id=EVENT_ID
    )

    # Extract epochs
    run_epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=0.5,
        tmax=3.5,
        baseline=None,
        preload=True,
        reject_by_annotation=True
    )

    run_epochs.drop_bad()

    # Preserve the recording run for cross-validation
    run_epochs.metadata = pd.DataFrame({
        "run": [run] * len(run_epochs)
    })

    print(f"Run {run}: {len(run_epochs)} epochs")

    epochs_by_run.append(run_epochs)


# Combine runs while retaining run metadata
epochs = mne.concatenate_epochs(epochs_by_run)

print("\nAll runs successfully combined.")
print("Run metadata:")
print(epochs.metadata["run"].value_counts().sort_index())


# --------------------------------------------------
# 7. DATASET INFORMATION
# --------------------------------------------------

print("\n========== PREPROCESSED EEG ==========")

print("Subject:", SUBJECT)
print("Sampling frequency:", epochs.info["sfreq"], "Hz")
print("Selected channels:", len(epochs.ch_names))
print("Number of epochs:", len(epochs))
print("Epoch duration:", epochs.times[-1] - epochs.times[0], "seconds")

labels, counts = np.unique(
    epochs.events[:, -1],
    return_counts=True
)

print("\nClass distribution:")

for label, count in zip(labels, counts):
    class_name = {
        1: "Left-hand imagery",
        2: "Right-hand imagery"
    }[label]

    print(f"{class_name}: {count} epochs")

print("\n======================================")


# --------------------------------------------------
# 8. SAVE PREPROCESSED DATA
# --------------------------------------------------

output_file = OUTPUT_DIR / "sub-01_motor-imagery-epo.fif"

epochs.save(
    str(output_file),
    overwrite=True
)

print("\nSaved preprocessed EEG to:", output_file)


# --------------------------------------------------
# 9. VISUALIZE EPOCHED EEG
# --------------------------------------------------

print("\nVisualizing preprocessed EEG...")

data = epochs.get_data()

# Display the first epoch for three central channels
plot_channels = ["C3", "Cz", "C4"]

fig, ax = plt.subplots(figsize=(12, 6))

for channel in plot_channels:
    channel_index = epochs.ch_names.index(channel)

    # MNE stores EEG amplitudes in volts.
    # Multiply by 1,000,000 to convert to microvolts.
    signal = data[0, channel_index] * 1e6

    ax.plot(
        epochs.times,
        signal,
        label=channel
    )

ax.set_title("NeuroGuard: Preprocessed EEG Signal")
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude (µV)")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()

fig.savefig(
    FIGURE_DIR / "preprocessed_eeg_example.png",
    dpi=150
)

plt.show()

print("\nNeuroGuard Phase 2 completed!")
