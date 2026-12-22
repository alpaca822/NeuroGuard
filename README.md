## Project Demo

Watch the two-minute demonstration of NeuroGuard V1.

[▶ Watch the NeuroGuard V1 Demo](https://drive.google.com/file/d/1aRftUbyRn0CbTJa5Vb5lbOnSoI9BODTo/view?usp=sharing)

# NeuroGuard

**An experimental reliability-monitoring framework for EEG-based motor-imagery classification.**

NeuroGuard explores how a brain–computer interface (BCI) decoder can monitor its own outputs and withhold a simulated command when the available evidence appears unreliable.

It combines an EEG motor-imagery classifier with trial-level checks for classifier confidence, signal quality, temporal consistency, anomaly indicators, and batch-level prediction collapse. The project is an **offline research prototype** built with public EEG data.

> **Research prototype only.** NeuroGuard is not clinically validated, is not a medical device, does not decode arbitrary thoughts, does not control real-world prosthetics or BCI hardware, and does not guarantee safe BCI operation.

---

## Research Question

**Can reliability-aware monitoring identify unreliable EEG decoding conditions and selectively withhold potentially erroneous BCI commands under signal degradation?**

The current version investigates this question using a small, single-participant motor-imagery dataset and controlled noise experiments. The results are exploratory and should be interpreted within the limitations below.

## What NeuroGuard Does

The V1 research pipeline includes:

1. Loading public EEG motor-imagery recordings.
2. Filtering and extracting motor-imagery epochs.
3. Training a Common Spatial Patterns (CSP) + Linear Discriminant Analysis (LDA) decoder.
4. Evaluating the decoder with Leave-One-Run-Out cross-validation.
5. Recording out-of-fold predictions and classifier scores.
6. Checking basic signal-quality characteristics.
7. Comparing predictions across three temporal windows.
8. Exploring anomaly scores as supplementary review indicators.
9. Applying an experimental **ACCEPT / ABSTAIN** decision policy.
10. Testing the decoder under simulated additive noise.
11. Monitoring batch-level prediction collapse: unusually concentrated predictions combined with unusually high classifier confidence.
12. Presenting the saved experiments in an interactive Streamlit dashboard.

### Dashboard Sections

- **Overview** — Headline decoder and decision-engine results.
- **Trial Explorer** — Inspect an individual trial and its monitoring outputs.
- **Noise Robustness** — Compare decoder performance across simulated noise levels.
- **Prediction Collapse** — Inspect batch-level collapse warnings.
- **Methodology** — Review the pipeline, decision rules, and research limitations.

## Dataset

NeuroGuard uses the public [EEG Motor Movement/Imagery Dataset (EEGMMIDB)](https://physionet.org/content/eegmmidb/1.0.0/) hosted by PhysioNet.

The current baseline experiment uses:

| Item | Configuration |
|---|---|
| Participant | Subject 1 |
| Recording runs | 4, 8, and 12 |
| Sampling frequency | 160 Hz |
| Original recording channels | 64 |
| Selected motor-region channels | 11 |
| Filter | 7–30 Hz bandpass |
| Epoch interval | 0.5–3.5 seconds |
| Total epochs | 45 |
| Class 1 | Left-hand motor imagery (23 trials) |
| Class 2 | Right-hand motor imagery (22 trials) |

The selected channels are `FC3`, `FCz`, `FC4`, `C3`, `C1`, `Cz`, `C2`, `C4`, `CP3`, `CPz`, and `CP4`.

The dashboard displays saved out-of-fold predictions. It does not run a live EEG acquisition or real-time BCI control loop.

## Methodology

### Preprocessing and Decoding

The recordings are filtered to 7–30 Hz and segmented into 3-second motor-imagery epochs. The baseline decoder uses CSP for spatial feature extraction and LDA for classification.

Performance is estimated using Leave-One-Run-Out cross-validation: each recording run is held out in turn while the other two runs are used for training. This tests generalization across runs from the same participant; it is **not cross-participant validation**.

### Trial-Level Reliability Checks

The current experimental decision engine considers:

- **Classifier score:** The largest LDA class score/probability output saved for the trial.
- **Signal quality:** Basic checks for finite values, flat channels, and signal amplitude characteristics.
- **Temporal consistency:** Agreement among predictions from three one-second windows.
- **Anomaly indicator:** A supplementary flag from an exploratory anomaly detector.

The configured decision policy requires the confidence threshold, initial signal-quality checks, and temporal-consistency checks to pass before returning `ACCEPT`. Otherwise, the simulated output is withheld as `ABSTAIN`. Anomaly flags are displayed as review information and are not treated as a validated safety barrier.

The classifier's `predict_proba` outputs are **not established to be calibrated probabilities that a prediction is correct**. The dashboard therefore labels them as classifier confidence/scores, not certainty.

### Batch-Level Prediction-Collapse Monitor

The experimental collapse monitor evaluates a batch of trials rather than deciding whether an individual trial is safe. It raises a warning when both conditions hold:

- The most frequently predicted class accounts for at least 90% of predictions in the batch.
- Mean classifier confidence is at least 95%.

These thresholds are exploratory heuristics. They have not been clinically or independently validated.

## Results

### Baseline Decoder

The baseline evaluation contains 45 out-of-fold trial predictions.

| Held-out run | Trials | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| Run 4 | 15 | 80.0% | 81.2% |
| Run 8 | 15 | 60.0% | 62.5% |
| Run 12 | 15 | 66.7% | 68.8% |
| **Overall** | **45** | **68.9%** | **69.1%** |

Balanced accuracy is the average recall across the two classes.

### Experimental ACCEPT / ABSTAIN Results

Under the current configured decision policy:

| Measure | Result |
|---|---:|
| Trials evaluated | 45 |
| Accepted trials | 19 |
| Accepted coverage | 42.2% |
| Accuracy among accepted trials | 84.2% |
| Abstained trials | 26 |

These figures describe this small offline experiment only. They do not establish that the policy improves safety in a deployed BCI.

### Simulated Noise Robustness

The repeated-noise experiment evaluated 20 seeds at each non-zero noise level, with 45 trials per batch. The clean baseline is one batch.

| Added noise | Mean accuracy | Mean balanced accuracy | Mean classifier confidence | Collapse warnings |
|---|---:|---:|---:|---:|
| 0 µV (one clean baseline batch) | 68.9% | 69.1% | 87.6% | 0/1 |
| 2 µV (20 batches) | 58.1% | 57.2% | 87.7% | 0/20 |
| 5 µV (20 batches) | 51.1% | 50.0% | 100.0% | 20/20 |
| 10 µV (20 batches) | 51.1% | 50.0% | 100.0% | 20/20 |
| 20 µV (20 batches) | 51.1% | 50.0% | 100.0% | 20/20 |

At 5 µV and above in this particular simulated experiment, predictions concentrated entirely on one class while mean classifier confidence saturated near 100%, even though balanced accuracy was at chance level. The batch-level collapse rule flagged all batches at those noise levels.

At 2 µV, the rule did not flag any batch, although some batches met the experiment's post-hoc degraded-performance criterion. This is an important limitation: the monitor detects a particular extreme pattern, not every form of model degradation.

The clean baseline contains only one batch, so its observed warning rate is not a meaningful estimate of a general false-alarm rate.

### Other Reliability Findings

- All 45 clean baseline trials passed the initial signal-quality checks. These checks therefore did not distinguish clean trials in this dataset.
- Temporal stability was observed in 19 of 45 trials. The accepted subset had 84.2% accuracy, but this is a small exploratory subset.
- The tested Isolation Forest, Mahalanobis-distance, and PCA-based anomaly approaches did not demonstrate reliable discrimination in the experiments. They should not be presented as effective error detectors.

## Repository Structure

The repository contains the dashboard, experiment scripts, trained model, figures, and precomputed results.

```text
NeuroGuard/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── figures/
├── models/
├── notebooks/
└── results/
```

**Note:** The `data/` directory is used locally for raw and processed EEG data. These files are excluded from Git through `.gitignore` and are not included in the public repository.

### Dashboard Result Files

The current dashboard expects these files in `results/`:

```text
phase4_oof_confidence.csv
phase4_decision_engine.csv
phase4_temporal_trial_results.csv
phase4_signal_quality.csv
phase4_oof_anomaly.csv
phase4_8_4_prediction_collapse_batches.csv
phase4_8_4_prediction_collapse_summary.csv
```

The noise-robustness dashboard view is summarized from the repeated-noise experiment results in the prediction-collapse summary.

Do not rename these files without updating the corresponding file references in `app.py`.

## Installation

### 1. Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd NeuroGuard
```

Replace `<YOUR_REPOSITORY_URL>` with the repository URL after publishing it.

### 2. Create and Activate a Virtual Environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the Dashboard

```bash
python -m streamlit run app.py
```

Using `python -m streamlit` runs Streamlit through the active Python environment and can help avoid a `streamlit: command not found` error.

The dashboard will open in a browser. It requires the expected result CSV files to be present in the `results/` directory.

## Reproducibility and Data Handling

- The EEG dataset is publicly available from PhysioNet; follow the dataset's terms and citation guidance.
- Raw EEG recordings and generated intermediate data may be excluded from version control by `.gitignore`.
- The dashboard depends on precomputed result CSVs. A copy of the code without those result files will not reproduce the displayed dashboard.
- Record the software environment and any changes to preprocessing, model settings, thresholds, or experiment seeds when reproducing or extending the work.
- Do not upload private or identifiable EEG recordings without appropriate permission and safeguards.

## Limitations and Responsible Use

This project has substantial limitations:

1. **Single participant:** The current baseline uses one participant and only three recording runs.
2. **Small sample:** The baseline contains 45 trials, which is insufficient for broad performance claims.
3. **No cross-subject validation:** Leave-One-Run-Out validation does not establish generalization to new people.
4. **Uncalibrated scores:** LDA classifier outputs are not necessarily calibrated probabilities of correctness.
5. **Simulated noise:** Additive noise experiments do not reproduce every real-world EEG artifact, electrode issue, movement, or recording failure.
6. **Incomplete degradation detection:** The collapse monitor targets one extreme batch-level pattern and missed some degraded batches at 2 µV.
7. **Exploratory anomaly methods:** The tested anomaly detectors did not show reliable discrimination in these experiments.
8. **Unvalidated decision policy:** ACCEPT / ABSTAIN is a research demonstration, not a certified or validated safety mechanism.
9. **Offline operation:** The current dashboard inspects saved results and does not operate a live BCI.

NeuroGuard must not be used to make clinical decisions, control assistive devices, or determine whether a real-world BCI command is safe.

## Future Work

Potential next steps include:

- Evaluate additional participants and recording sessions.
- Use participant-independent and external validation.
- Test realistic EEG artifacts and recording-quality failures.
- Investigate calibration and uncertainty estimation.
- Evaluate collapse-monitor thresholds on separate validation data.
- Improve signal-quality and temporal monitoring using independently evaluated criteria.
- Build a real-time pipeline only after appropriate validation and safeguards.

## Acknowledgments

This project uses the public EEG Motor Movement/Imagery Dataset provided through PhysioNet. Please cite the dataset's associated publication and follow the citation instructions on its PhysioNet page when using the data in research or presentations.

## Project Status

**NeuroGuard V1 — offline experimental research prototype.**

The current release demonstrates an EEG motor-imagery decoding pipeline, exploratory reliability checks, simulated ACCEPT / ABSTAIN decisions, noise robustness experiments, batch-level prediction-collapse monitoring, and an interactive results dashboard.# NeuroGuard
Safety-aware EEG decoding for reliable brain-computer interfaces
