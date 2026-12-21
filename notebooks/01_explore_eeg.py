
"""
NEUROGUARD
Phase 1: EEG Data Loading and Exploration

Dataset: PhysioNet EEG Motor Movement/Imagery
Subject: 1
Runs: 4, 8, 12
Task: Left vs. right hand motor imagery
"""

from pathlib import Path

import mne
from mne.datasets import eegbci
from mne.io import read_raw_edf, concatenate_raws
from mne.channels import make_standard_montage


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

SUBJECT = 1
RUNS = [4, 8, 12]

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. DOWNLOAD EEG RECORDINGS
# ==========================================

print("\nDownloading EEG recordings...")

eeg_files = eegbci.load_data(
    subjects=[SUBJECT],
    runs=RUNS,
    path=str(DATA_DIR),
    update_path=False,
    verbose=True
)

print(f"\nDownloaded {len(eeg_files)} recordings.")


# ==========================================
# 3. LOAD EDF FILES
# ==========================================

print("\nLoading EEG recordings...")

raw_recordings = [
    read_raw_edf(file, preload=True)
    for file in eeg_files
]

raw = concatenate_raws(raw_recordings)

# Standardize EEG channel names
eegbci.standardize(raw)


# ==========================================
# 4. ASSIGN ELECTRODE LOCATIONS
# ==========================================

montage = make_standard_montage("spherical_1005")

raw.set_montage(montage, on_missing="ignore")


# ==========================================
# 5. LABEL MOTOR IMAGERY EVENTS
# ==========================================

raw.annotations.rename({
    "T1": "left_hand_imagery",
    "T2": "right_hand_imagery"
})


# ==========================================
# 6. DISPLAY RECORDING INFORMATION
# ==========================================

print("\n========== EEG INFORMATION ==========")

print("Subject:", SUBJECT)
print("Runs:", RUNS)

print("Sampling frequency:",
      raw.info["sfreq"], "Hz")

print("Number of channels:",
      raw.info["nchan"])

print("Recording duration:",
      round(raw.times[-1], 2), "seconds")

print("\nEEG Channels:")
print(raw.ch_names)

print("\nAnnotation labels:")
print(sorted(set(raw.annotations.description)))

print("\n=====================================")


# ==========================================
# 7. VISUALIZE EEG
# ==========================================

print("\nOpening EEG visualization...")

raw.plot(
    n_channels=20,
    duration=10,
    scalings="auto"
)

print("\nNeuroGuard Phase 1 completed!")
