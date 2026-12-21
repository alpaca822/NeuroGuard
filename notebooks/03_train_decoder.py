
"""
NEUROGUARD
Phase 3: EEG Motor Imagery Decoder

Algorithms:
1. Common Spatial Patterns (CSP)
2. Linear Discriminant Analysis (LDA)

Evaluation:
Leave-One-Run-Out Cross-Validation
"""

from pathlib import Path

import joblib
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
    ConfusionMatrixDisplay,
    classification_report
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

EPOCHS_PATH = Path(
    "data/processed/sub-01_motor-imagery-epo.fif"
)

MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")
FIGURE_DIR = Path("figures")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    1: "Left-hand imagery",
    2: "Right-hand imagery"
}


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

print("\nDataset information:")
print("EEG shape:", X.shape)
print("Number of trials:", len(y))
print("Channels:", len(epochs.ch_names))
print("Recording runs:", np.unique(groups))


# --------------------------------------------------
# 3. BUILD THE CSP + LDA MODEL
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
# 4. LEAVE-ONE-RUN-OUT CROSS-VALIDATION
# --------------------------------------------------

print("\nStarting decoder training...")

logo = LeaveOneGroupOut()

all_true = []
all_predictions = []
fold_results = []
oof_records = []

for fold, (train_idx, test_idx) in enumerate(
    logo.split(X, y, groups),
    start=1
):

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    train_runs = np.unique(groups[train_idx])
    test_run = np.unique(groups[test_idx])

    print(f"\n========== FOLD {fold} ==========")
    print("Training runs:", train_runs)
    print("Testing run:", test_run)

    # Train a fresh model for this fold
    model = create_decoder()
    model.fit(X_train, y_train)

    # Predict unseen trials
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    class_order = model.named_steps["lda"].classes_

    left_col = np.where(class_order == 1)[0][0]
    right_col = np.where(class_order == 2)[0][0]

    # Save confidence for each held-out trial
    for local_i, global_i in enumerate(test_idx):

        p_left = float(probabilities[local_i, left_col])
        p_right = float(probabilities[local_i, right_col])

        confidence = max(p_left, p_right)
        margin = abs(p_left - p_right)

        oof_records.append({
            "trial_index": int(global_i),
            "run": int(groups[global_i]),
            "fold": fold,
            "true_label": int(y[global_i]),
            "predicted_label": int(predictions[local_i]),
            "p_left": p_left,
            "p_right": p_right,
            "confidence": confidence,
            "probability_margin": margin,
            "correct": int(
                predictions[local_i] == y[global_i]
            )
        })

    # IMPORTANT:
    # The following calculations are OUTSIDE the inner
    # trial loop, but INSIDE the outer fold loop.

    accuracy = accuracy_score(y_test, predictions)

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )

    print("Test trials:", len(y_test))
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Balanced accuracy: {balanced_accuracy:.3f}")

    all_true.extend(y_test)
    all_predictions.extend(predictions)

    fold_results.append({
        "fold": fold,
        "held_out_run": int(test_run[0]),
        "training_trials": len(train_idx),
        "testing_trials": len(test_idx),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy
    })


# --------------------------------------------------
# 4B. SAVE OUT-OF-FOLD CONFIDENCE RESULTS
# --------------------------------------------------

oof_df = pd.DataFrame(oof_records)

oof_df = oof_df.sort_values("trial_index")

assert len(oof_df) == len(y), (
    "Error: Each EEG trial must have exactly one "
    "out-of-fold prediction."
)

assert oof_df["trial_index"].nunique() == len(y), (
    "Error: Duplicate trial predictions detected."
)

confidence_path = (
    RESULTS_DIR / "phase4_oof_confidence.csv"
)

oof_df.to_csv(confidence_path, index=False)

print("\n========== CONFIDENCE ANALYSIS ==========")

print("Unique evaluated trials:", len(oof_df))

print(
    "Average confidence:",
    round(oof_df["confidence"].mean(), 3)
)

print("\nMean confidence by prediction correctness:")

print(
    oof_df.groupby("correct")["confidence"].mean()
)

print("\nSaved confidence results to:", confidence_path)

print("=========================================")


# --------------------------------------------------
# 5. OVERALL MODEL EVALUATION
# --------------------------------------------------

all_true = np.array(all_true)
all_predictions = np.array(all_predictions)


# --------------------------------------------------
# SAVE OUT-OF-FOLD CONFIDENCE RESULTS
# --------------------------------------------------

oof_df = pd.DataFrame(oof_records)

oof_df = oof_df.sort_values(
    ["run", "trial_index"]
)

confidence_path = (
    RESULTS_DIR / "phase4_oof_confidence.csv"
)

oof_df.to_csv(
    confidence_path,
    index=False
)

print("\n========== CONFIDENCE ANALYSIS ==========")

print(
    "Average confidence:",
    round(oof_df["confidence"].mean(), 3)
)

print("\nMean confidence by prediction correctness:")

print(
    oof_df.groupby("correct")["confidence"].mean()
)

print("\nSaved confidence results to:", confidence_path)

print("=========================================")


overall_accuracy = accuracy_score(
    all_true,
    all_predictions
)

overall_balanced_accuracy = balanced_accuracy_score(
    all_true,
    all_predictions
)

print("\n========== OVERALL RESULTS ==========")

print(f"Accuracy: {overall_accuracy:.3f}")

print(
    f"Balanced accuracy: "
    f"{overall_balanced_accuracy:.3f}"
)

print("\nClassification report:")

print(
    classification_report(
        all_true,
        all_predictions,
        labels=[1, 2],
        target_names=[
            "Left-hand imagery",
            "Right-hand imagery"
        ],
        zero_division=0
    )
)

print("======================================")


# --------------------------------------------------
# 6. SAVE EVALUATION RESULTS
# --------------------------------------------------

results = pd.DataFrame(fold_results)

results.to_csv(
    RESULTS_DIR / "phase3_fold_results.csv",
    index=False
)

print("\nSaved fold results.")


# --------------------------------------------------
# 7. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    all_true,
    all_predictions,
    labels=[1, 2]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Left hand",
        "Right hand"
    ]
)

display.plot(cmap="Blues", values_format="d")

plt.title("NeuroGuard: EEG Decoder Confusion Matrix")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "phase3_confusion_matrix.png",
    dpi=150
)

plt.show()


# --------------------------------------------------
# 8. TRAIN FINAL DEMONSTRATION MODEL
# --------------------------------------------------

print("\nTraining final demonstration model...")

final_model = create_decoder()

final_model.fit(X, y)

model_path = MODEL_DIR / "neuroguard_csp_lda_subject01.joblib"

joblib.dump(final_model, model_path)

print("Saved model:", model_path)


print("\nNeuroGuard Phase 3 completed!")
