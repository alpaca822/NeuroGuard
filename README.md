# NeuroGuard

**An experimental reliability-monitoring framework for EEG-based motor-imagery classification.**

NeuroGuard explores how a brain-computer interface (BCI) decoder can recognize potentially unreliable predictions and selectively withhold simulated commands.

## Live Dashboard

Explore the interactive NeuroGuard V1 application:

[Launch NeuroGuard Dashboard](https://neuroguard-5ztalknacqegyjhp7jwdwe.streamlit.app/)

## Project Demo

Watch the two-minute demonstration of NeuroGuard V1:

[Watch the NeuroGuard V1 Demo](https://drive.google.com/file/d/1aRftUbyRn0CbTJa5Vb5lbOnSoI9BODTo/view?usp=sharing)

## The Idea

A machine-learning model can become highly confident while producing unreliable predictions.

NeuroGuard investigates whether monitoring classifier confidence, signal quality, temporal consistency, and prediction patterns can help identify such conditions.

## Key Experimental Results

| Experiment | Result |
|---|---|
| Baseline EEG classification accuracy | 68.9% |
| Baseline balanced accuracy | 69.1% |
| Trials accepted by decision engine | 19 / 45 |
| Accuracy among accepted trials | 84.2% |
| At 5 µV simulated noise | 50.0% balanced accuracy |
| Prediction-collapse warnings at 5 µV | 20 / 20 batches |

An important finding: at 5 µV of simulated additive noise, classifier confidence reached 100% on average while balanced accuracy fell to chance level.

These are exploratory results from a small offline experiment, not evidence of real-world BCI safety.

## How It Works

NeuroGuard V1 combines:

- **EEG processing:** Filtering and motor-imagery epoch extraction.
- **Classification:** Common Spatial Patterns (CSP) and Linear Discriminant Analysis (LDA).
- **Reliability monitoring:** Confidence, basic signal-quality checks, temporal consistency, and exploratory anomaly indicators.
- **ACCEPT / ABSTAIN:** An experimental policy that can withhold simulated outputs.
- **Noise testing:** Evaluation under controlled additive noise.
- **Prediction-collapse monitoring:** Detection of unusually concentrated predictions combined with high classifier confidence.

## Interactive Dashboard

The Streamlit dashboard includes:

1. **Overview** — Baseline performance and decision results.
2. **Trial Explorer** — Inspect individual predictions and reliability checks.
3. **Noise Robustness** — Explore performance under simulated noise.
4. **Prediction Collapse** — Examine batch-level warning patterns.
5. **Methodology** — Review the experimental approach and limitations.

## Dataset & Method

- Dataset: [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/)
- Participant: Subject 1
- Recording runs: 4, 8, and 12
- Trials: 45 (23 left-hand, 22 right-hand imagery)
- Sampling frequency: 160 Hz
- Selected channels: 11 motor-region electrodes
- Filter: 7–30 Hz
- Classifier: CSP + LDA
- Evaluation: Leave-One-Run-Out cross-validation

This is within-participant, run-level evaluation—not cross-participant validation.

## Run Locally

Clone the repository:

```bash
git clone https://github.com/alpaca822/NeuroGuard.git
cd NeuroGuard
```

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Launch the dashboard:

```bash
python -m streamlit run app.py
```

The dashboard reads precomputed experimental results from the `results/` directory. It does not process live EEG or retrain the model.

## Repository Structure

```text
NeuroGuard/
├── app.py
├── README.md
├── requirements.txt
├── figures/
├── models/
├── notebooks/
└── results/
```

Raw and processed EEG data are excluded from the public repository.

## Limitations

NeuroGuard is an **offline experimental research prototype**, not a clinically validated system or medical device.

- Uses one participant and 45 baseline trials.
- Has not been validated across participants.
- Uses simulated noise rather than all real-world EEG artifacts.
- Classifier confidence scores are not calibrated probabilities of correctness.
- The prediction-collapse monitor detects a specific extreme pattern, not every form of degradation.
- The ACCEPT / ABSTAIN policy is experimental and is not a validated safety mechanism.
- Does not operate real-time BCI hardware or control prosthetics.

It must not be used for clinical decisions or real-world device control.

## Project Status

**NeuroGuard V1 — Experimental engineering prototype.**

Built to explore reliability, uncertainty, and responsible decision-making in brain-computer interfaces.