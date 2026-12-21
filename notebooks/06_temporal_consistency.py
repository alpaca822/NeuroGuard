
"""
NEUROGUARD
Phase 4.4: Temporal Consistency Monitoring

Approach:
1. Divide each EEG epoch into three 1-second windows.
2. Train CSP + LDA using training-run windows.
3. Predict windows from the held-out recording run.
4. Measure prediction agreement within each trial.

Evaluation:
Leave-One-Run-Out Cross-Validation.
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
    confusion_matrix,
    ConfusionMatrixDisplay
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

WINDOW_DURATION = 1.0

CLASS_NAMES = {
    1: "Left hand",
    2: "Right hand"
}


# --------------------------------------------------
# 2. LOAD EEG DATA
# --------------------------------------------------

print("\nLoading preprocessed EEG...")

epochs = mne.read_epochs(
    EPOCHS_PATH,
    preload=True
)

if epochs.metadata is None or "run" not in epochs.metadata.columns:
    raise ValueError("Recording run metadata is missing.")

X = epochs.get_data()

y = epochs.events[:, -1]

groups = epochs.metadata["run"].to_numpy()

n_trials, n_channels, n_samples = X.shape

sfreq = epochs.info["sfreq"]

print("\nDataset information:")
print("Trials:", n_trials)
print("Channels:", n_channels)
print("Sampling frequency:", sfreq, "Hz")


# --------------------------------------------------
# 3. DIVIDE EEG INTO ONE-SECOND WINDOWS
# --------------------------------------------------

print("\nCreating temporal windows...")

window_samples = int(WINDOW_DURATION * sfreq)

n_windows = n_samples // window_samples

if n_windows != 3:
    raise ValueError(
        f"Expected 3 windows, found {n_windows}."
    )

# Shape:
# trials x windows x channels x samples

X_windowed = np.stack(
    [
        X[
            :,
            :,
            i * window_samples:(i + 1) * window_samples
        ]
        for i in range(n_windows)
    ],
    axis=1
)

# Flatten trial/window dimensions for model training.
X_flat = X_windowed.reshape(
    n_trials * n_windows,
    n_channels,
    window_samples
)

# Each window inherits its original trial label and run.
y_windows = np.repeat(y, n_windows)

groups_windows = np.repeat(groups, n_windows)

trial_ids = np.repeat(
    np.arange(n_trials),
    n_windows
)

window_ids = np.tile(
    np.arange(n_windows),
    n_trials
)

print("Windows per trial:", n_windows)
print("Window duration:", WINDOW_DURATION, "seconds")
print("Total EEG windows:", len(X_flat))


# --------------------------------------------------
# 4. BUILD CSP + LDA MODEL
# --------------------------------------------------

def create_temporal_decoder():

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
# 5. LEAVE-ONE-RUN-OUT EVALUATION
# --------------------------------------------------

print("\nStarting temporal decoder evaluation...")

logo = LeaveOneGroupOut()

window_records = []
fold_results = []

for fold, (train_idx, test_idx) in enumerate(
    logo.split(
        X_flat,
        y_windows,
        groups_windows
    ),
    start=1
):

    X_train = X_flat[train_idx]
    X_test = X_flat[test_idx]

    y_train = y_windows[train_idx]
    y_test = y_windows[test_idx]

    train_runs = np.unique(groups_windows[train_idx])
    test_run = np.unique(groups_windows[test_idx])

    print(f"\n========== FOLD {fold} ==========")

    print("Training runs:", train_runs)
    print("Testing run:", test_run)

    # Train a fresh decoder for this fold.
    model = create_temporal_decoder()

    model.fit(X_train, y_train)

    # Predict all windows from the held-out run.
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("Test windows:", len(test_idx))
    print(f"Window accuracy: {accuracy:.3f}")

    fold_results.append({
        "fold": fold,
        "held_out_run": int(test_run[0]),
        "window_accuracy": accuracy
    })

    # Save each held-out window prediction.
    for local_i, global_i in enumerate(test_idx):

        window_records.append({

            "trial_index": int(trial_ids[global_i]),

            "run": int(groups_windows[global_i]),

            "window_index": int(window_ids[global_i]),

            "true_label": int(y_test[local_i]),

            "predicted_label": int(predictions[local_i])

        })


# --------------------------------------------------
# 6. SAVE WINDOW-LEVEL PREDICTIONS
# --------------------------------------------------

window_df = pd.DataFrame(window_records)

window_df = window_df.sort_values(
    ["trial_index", "window_index"]
)

assert len(window_df) == n_trials * n_windows

assert window_df["trial_index"].nunique() == n_trials

window_path = (
    RESULTS_DIR / "phase4_temporal_window_predictions.csv"
)

window_df.to_csv(
    window_path,
    index=False
)


# --------------------------------------------------
# 7. CALCULATE TRIAL-LEVEL CONSISTENCY
# --------------------------------------------------

print("\nCalculating temporal consistency...")

trial_records = []

for trial_id, trial_group in window_df.groupby("trial_index"):

    trial_group = trial_group.sort_values("window_index")

    predictions = trial_group["predicted_label"].to_numpy()

    true_label = int(
        trial_group["true_label"].iloc[0]
    )

    run = int(
        trial_group["run"].iloc[0]
    )

    values, counts = np.unique(
        predictions,
        return_counts=True
    )

    majority_label = int(values[np.argmax(counts)])

    agreement = float(
        counts.max() / len(predictions)
    )

    # All three windows must agree.
    stable = bool(agreement == 1.0)

    trial_records.append({

        "trial_index": int(trial_id),

        "run": run,

        "true_label": true_label,

        "window_1_prediction": int(predictions[0]),

        "window_2_prediction": int(predictions[1]),

        "window_3_prediction": int(predictions[2]),

        "majority_prediction": majority_label,

        "consistency_score": agreement,

        "temporally_stable": int(stable),

        "correct_majority_prediction": int(
            majority_label == true_label
        )

    })


trial_df = pd.DataFrame(trial_records)


# --------------------------------------------------
# 8. EVALUATE TEMPORAL CONSISTENCY
# --------------------------------------------------

print("\n========== TEMPORAL CONSISTENCY REPORT ==========")

print("Total trials:", len(trial_df))

print(
    "Window-level accuracy:",
    round(
        accuracy_score(
            window_df["true_label"],
            window_df["predicted_label"]
        ),
        3
    )
)

majority_accuracy = accuracy_score(
    trial_df["true_label"],
    trial_df["majority_prediction"]
)

balanced_accuracy = balanced_accuracy_score(
    trial_df["true_label"],
    trial_df["majority_prediction"]
)

stability_coverage = trial_df["temporally_stable"].mean()

stable_trials = trial_df[
    trial_df["temporally_stable"] == 1
]

if len(stable_trials) > 0:

    stable_accuracy = accuracy_score(
        stable_trials["true_label"],
        stable_trials["majority_prediction"]
    )

else:

    stable_accuracy = np.nan


print(
    "Majority-vote trial accuracy:",
    round(majority_accuracy, 3)
)

print(
    "Balanced trial accuracy:",
    round(balanced_accuracy, 3)
)

print(
    "Temporally stable trials:",
    len(stable_trials)
)

print(
    "Stability coverage:",
    round(stability_coverage, 3)
)

print(
    "Accuracy among stable trials:",
    round(stable_accuracy, 3)
    if np.isfinite(stable_accuracy)
    else "Not available"
)

print("\nStability by recording run:")

print(
    trial_df.groupby("run")["temporally_stable"].agg(
        ["sum", "count", "mean"]
    )
)

print("==================================================")


# --------------------------------------------------
# 9. SAVE TRIAL-LEVEL RESULTS
# --------------------------------------------------

trial_path = (
    RESULTS_DIR / "phase4_temporal_trial_results.csv"
)

trial_df.to_csv(
    trial_path,
    index=False
)

fold_path = (
    RESULTS_DIR / "phase4_temporal_fold_results.csv"
)

pd.DataFrame(fold_results).to_csv(
    fold_path,
    index=False
)

print("\nSaved trial-level results:", trial_path)
print("Saved window-level results:", window_path)
print("Saved fold results:", fold_path)


# --------------------------------------------------
# 10. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    trial_df["true_label"],
    trial_df["majority_prediction"],
    labels=[1, 2]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Left hand", "Right hand"]
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("NeuroGuard: Temporal Decoder Confusion Matrix")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "phase4_temporal_confusion_matrix.png",
    dpi=150
)

plt.show()


# --------------------------------------------------
# 11. VISUALIZE STABILITY BY RECORDING RUN
# --------------------------------------------------

stability_by_run = (
    trial_df.groupby("run")["temporally_stable"]
    .mean()
)

fig, ax = plt.subplots(figsize=(9, 5))

stability_by_run.plot(
    kind="bar",
    ax=ax
)

ax.set_title(
    "NeuroGuard: Temporal Stability by Recording Run"
)

ax.set_xlabel("Recording run")
ax.set_ylabel("Proportion of temporally stable trials")

ax.set_ylim(0, 1)

ax.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "phase4_temporal_stability.png",
    dpi=150
)

plt.show()

print("\nNeuroGuard Stage 4.4 completed!")
