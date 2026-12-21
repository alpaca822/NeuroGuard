
from pathlib import Path
from html import escape
from textwrap import dedent

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="NeuroGuard | Research",
    page_icon=None,
    layout="wide",
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


# =========================================================
# 2. VISUAL DESIGN
# =========================================================

st.markdown("""
<style>

/* Overall page */

.stApp {
    background: #FFFFFF;
    color: #303A45;
}

.block-container {
    max-width: 1320px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
    padding-left: 4rem;
    padding-right: 4rem;
}

/* Typography */

html, body, [class*="css"] {
    font-family: "Avenir Next", "Helvetica Neue",
                 Helvetica, Arial, sans-serif;
    color: #303A45;
}

h1, h2, h3 {
    font-family: "Iowan Old Style", "Palatino Linotype",
                 "Book Antiqua", Georgia, serif !important;
    font-weight: 400 !important;
    color: #34465A !important;
    letter-spacing: -0.5px;
}

p, li, label {
    color: #56616D;
    line-height: 1.7;
}

/* Main heading */

.ng-brand {
    font-family: "Iowan Old Style", "Palatino Linotype",
                 Georgia, serif;
    font-size: 3rem;
    font-weight: 400;
    letter-spacing: -1.5px;
    color: #34465A;
    margin-bottom: 0.1rem;
}

.ng-subtitle {
    font-family: "Avenir Next", "Helvetica Neue",
                 Helvetica, sans-serif;
    font-size: 0.95rem;
    color: #687481;
    margin-top: 0.25rem;
    margin-bottom: 1.5rem;
}

.ng-eyebrow {
    font-size: 0.68rem;
    letter-spacing: 2px;
    color: #718092;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
}

/* Section headings */

.ng-section-title {
    font-family: "Iowan Old Style", "Palatino Linotype",
                 Georgia, serif;
    font-size: 1.85rem;
    font-weight: 400;
    color: #34465A;
    margin-top: 0.4rem;
    margin-bottom: 0.25rem;
}

.ng-section-description {
    font-size: 0.9rem;
    color: #737E89;
    margin-bottom: 1.5rem;
}

/* Dividers */

hr {
    border: none;
    border-top: 1px solid #E5E8EB;
    margin-top: 1.8rem;
    margin-bottom: 1.8rem;
}

/* Navigation tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 2rem;
    border-bottom: 1px solid #E5E8EB;
}

.stTabs [data-baseweb="tab"] {
    background: transparent;
    border: none;
    color: #687481;
    font-size: 0.88rem;
    font-weight: 400;
    padding: 0.8rem 0.1rem;
}

.stTabs [aria-selected="true"] {
    color: #34465A !important;
    border-bottom: 2px solid #526A83 !important;
    font-weight: 600 !important;
}

/* Metric cards */

.ng-metric {
    background: #FFFFFF;
    border: 1px solid #E5E8EB;
    border-radius: 5px;
    padding: 1.15rem 1.25rem;
    min-height: 112px;
}

.ng-metric-label {
    font-size: 0.7rem;
    letter-spacing: 1px;
    color: #7A8590;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}

.ng-metric-value {
    font-family: "Iowan Old Style", "Palatino Linotype",
                 Georgia, serif;
    font-size: 2rem;
    font-weight: 400;
    color: #34465A;
    line-height: 1.2;
}

.ng-metric-caption {
    font-size: 0.75rem;
    color: #87919B;
    margin-top: 0.35rem;
}

/* Quiet research notices */

.ng-notice {
    background: #F7F9FA;
    border: 1px solid #E5E8EB;
    border-radius: 4px;
    color: #56616D;
    padding: 0.85rem 1rem;
    font-size: 0.88rem;
    line-height: 1.6;
}

.ng-notice-warning {
    background: #FAF8F6;
    border-color: #E8E1DA;
    color: #66594E;
}

/* Decision label */

.ng-decision {
    display: inline-block;
    padding: 0.45rem 0.9rem;
    border: 1px solid #AAB8C5;
    border-radius: 3px;
    color: #34465A;
    background: #F8FAFB;
    font-size: 0.8rem;
    letter-spacing: 0.5px;
}

/* General Streamlit elements */

div[data-testid="stAlert"] {
    border-radius: 4px;
    border: 1px solid #E1E7ED;
    box-shadow: none;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E5E8EB;
    border-radius: 4px;
}

div[data-baseweb="select"] > div {
    border-color: #DCE1E6;
    border-radius: 4px;
}

.stButton button {
    background: #FFFFFF;
    color: #34465A;
    border: 1px solid #AAB8C5;
    border-radius: 3px;
}

/* Small-screen spacing */

@media (max-width: 900px) {
    .block-container {
        padding-left: 1.25rem;
        padding-right: 1.25rem;
    }

    .ng-brand {
        font-size: 2.5rem;
    }

    .ng-metric {
        padding: 0.9rem;
    }

    .ng-metric-value {
        font-size: 1.65rem;
    }
}

/* Footer */

.ng-footer {
    color: #89939D;
    font-size: 0.75rem;
    letter-spacing: 0.3px;
    text-align: center;
    padding-top: 1rem;
}

/* Remove excess decoration */

[data-testid="stDecoration"] {
    display: none;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. DATA LOADING
# =========================================================

@st.cache_data
def load_csv(filename):

    path = RESULTS / filename

    if not path.exists():
        return None

    return pd.read_csv(path)


confidence = load_csv("phase4_oof_confidence.csv")
decisions = load_csv("phase4_decision_engine.csv")
temporal = load_csv("phase4_temporal_trial_results.csv")
quality = load_csv("phase4_signal_quality.csv")
anomaly = load_csv("phase4_oof_anomaly.csv")

collapse_batches = load_csv(
    "phase4_8_4_prediction_collapse_batches.csv"
)

collapse_summary = load_csv(
    "phase4_8_4_prediction_collapse_summary.csv"
)


# =========================================================
# 4. VALIDATE DATA
# =========================================================

required_files = {
    "Out-of-fold predictions": confidence,
    "Decision engine": decisions,
    "Prediction-collapse batches": collapse_batches,
    "Prediction-collapse summary": collapse_summary,
}

missing_files = [
    name
    for name, dataframe in required_files.items()
    if dataframe is None
]

if missing_files:

    st.error(
        "Missing experiment files: "
        + ", ".join(missing_files)
    )

    st.stop()


required_columns = [
    "trial_index",
    "run",
    "true_label",
    "predicted_label",
    "p_left",
    "p_right",
    "confidence",
    "correct",
]

missing_columns = [
    col
    for col in required_columns
    if col not in confidence.columns
]

if missing_columns:

    st.error(
        f"Missing prediction columns: {missing_columns}"
    )

    st.stop()


# =========================================================
# 5. COMBINE TRIAL DATA
# =========================================================

trials = confidence.copy()

decision_columns = [
    "trial_index",
    "confidence_pass",
    "quality_pass",
    "anomaly_review",
    "majority_prediction",
    "consistency_score",
    "temporal_pass",
    "decision",
    "decision_reason",
]

trials = trials.merge(
    decisions[
        [c for c in decision_columns if c in decisions.columns]
    ],
    on="trial_index",
    how="left",
)

if temporal is not None:

    temporal_columns = [
        "trial_index",
        "window_1_prediction",
        "window_2_prediction",
        "window_3_prediction",
        "temporally_stable",
    ]

    trials = trials.merge(
        temporal[
            [c for c in temporal_columns if c in temporal.columns]
        ],
        on="trial_index",
        how="left",
    )

if quality is not None:

    quality_columns = [
        "trial_index",
        "max_peak_to_peak_uv",
        "mean_rms_uv",
        "max_absolute_amplitude_uv",
        "flat_channel_count",
        "quality_status",
    ]

    trials = trials.merge(
        quality[
            [c for c in quality_columns if c in quality.columns]
        ],
        on="trial_index",
        how="left",
    )

if anomaly is not None:

    anomaly_columns = [
        "trial_index",
        "anomaly_score",
        "anomaly_flag",
    ]

    trials = trials.merge(
        anomaly[
            [c for c in anomaly_columns if c in anomaly.columns]
        ],
        on="trial_index",
        how="left",
    )

trials = (
    trials
    .sort_values("trial_index")
    .reset_index(drop=True)
)


# =========================================================
# 6. HELPER FUNCTIONS
# =========================================================

def class_name(value):

    if pd.isna(value):
        return "Unavailable"

    value = int(value)

    if value == 1:
        return "Class 1 — Left"

    if value == 2:
        return "Class 2 — Right"

    return f"Class {value}"


def percentage(value):

    if pd.isna(value):
        return "N/A"

    return f"{value:.1%}"


def balanced_accuracy(data):

    recalls = []

    for label in sorted(data["true_label"].dropna().unique()):

        actual_class = data[
            data["true_label"] == label
        ]

        if len(actual_class) > 0:

            recall = (
                actual_class["predicted_label"] == label
            ).mean()

            recalls.append(recall)

    return (
        float(np.mean(recalls))
        if recalls
        else np.nan
    )


def metric_card(label, value, caption=""):
    # Remove leading indentation so Markdown treats this as HTML,
    # rather than an indented code block.
    card_html = dedent(
        f"""
        <div class="ng-metric">
            <div class="ng-metric-label">{escape(str(label))}</div>
            <div class="ng-metric-value">{escape(str(value))}</div>
            <div class="ng-metric-caption">{escape(str(caption))}</div>
        </div>
        """
    ).strip()

    st.markdown(card_html, unsafe_allow_html=True)


def section_heading(title, description=None):

    st.markdown(
        f'<div class="ng-section-title">{escape(title)}</div>',
        unsafe_allow_html=True,
    )

    if description:

        st.markdown(
            f'<div class="ng-section-description">'
            f'{escape(description)}</div>',
            unsafe_allow_html=True,
        )


def chart_style(ax):

    ax.set_facecolor("#FFFFFF")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("#DCE1E6")
    ax.spines["bottom"].set_color("#DCE1E6")

    ax.tick_params(
        colors="#687481",
        labelsize=9,
    )

    ax.xaxis.label.set_color("#56616D")
    ax.yaxis.label.set_color("#56616D")

    ax.title.set_color("#34465A")

    ax.grid(
        axis="y",
        color="#E9EDF0",
        linewidth=0.8,
    )

    ax.set_axisbelow(True)


def noise_labels(data):

    return [
        f"{value:g}"
        for value in data["noise_std_uv"]
    ]


# =========================================================
# 7. HEADER
# =========================================================

st.markdown(
    '<div class="ng-eyebrow">EEG RELIABILITY RESEARCH</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="ng-brand">NeuroGuard</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="ng-subtitle">'
    'An experimental framework for monitoring the reliability '
    'of EEG-based motor imagery classification.'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="ng-notice">'
    'Research prototype. NeuroGuard is not clinically validated '
    'and does not control real-world BCI hardware.'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# =========================================================
# 8. NAVIGATION
# =========================================================

overview_tab, trial_tab, noise_tab, collapse_tab, methods_tab = (
    st.tabs([
        "Overview",
        "Trial Explorer",
        "Noise Robustness",
        "Prediction Collapse",
        "Methodology",
    ])
)


# =========================================================
# 9. OVERVIEW
# =========================================================

with overview_tab:

    section_heading(
        "System overview",
        "A summary of the current EEG decoding and reliability experiments.",
    )

    total_trials = len(trials)

    overall_accuracy = trials["correct"].mean()

    overall_balanced_accuracy = balanced_accuracy(trials)

    accepted = trials[
        trials["decision"].astype(str).str.upper() == "ACCEPT"
    ]

    accepted_count = len(accepted)

    coverage = (
        accepted_count / total_trials
        if total_trials
        else np.nan
    )

    selective_accuracy = (
        accepted["correct"].mean()
        if accepted_count
        else np.nan
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Trials evaluated",
            total_trials,
            "Out-of-fold observations",
        )

    with col2:
        metric_card(
            "Out-of-fold accuracy",
            percentage(overall_accuracy),
            "Overall decoder performance",
        )

    with col3:
        metric_card(
            "Accepted coverage",
            percentage(coverage),
            "Trials accepted by the decision engine",
        )

    with col4:
        metric_card(
            "Accepted trial accuracy",
            percentage(selective_accuracy),
            "Accuracy among accepted trials",
        )

    st.divider()

    section_heading("Decoder performance")

    left, right = st.columns(2)

    with left:

        metric_card(
            "Balanced accuracy",
            percentage(overall_balanced_accuracy),
            "Average recall across both classes",
        )

    with right:

        metric_card(
            "Abstained trials",
            total_trials - accepted_count,
            "Simulated outputs withheld",
        )

    st.divider()

    section_heading(
        "Performance by recording run",
        "Out-of-fold performance across the three held-out recording runs.",
    )

    run_summary = (
        trials.groupby("run")
        .agg(
            trials=("trial_index", "count"),
            accuracy=("correct", "mean"),
            mean_confidence=("confidence", "mean"),
        )
        .reset_index()
    )

    st.dataframe(
        run_summary.style.format({
            "accuracy": "{:.1%}",
            "mean_confidence": "{:.1%}",
        }),
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Performance is calculated from saved out-of-fold predictions, "
        "not from evaluating the final model on its own training data."
    )


# =========================================================
# 10. TRIAL EXPLORER
# =========================================================

with trial_tab:

    section_heading(
        "Trial explorer",
        "Inspect individual EEG trials, their predictions, "
        "signal characteristics, and experimental decisions.",
    )

    trial_options = (
        trials["trial_index"]
        .astype(int)
        .tolist()
    )

    selected_trial = st.selectbox(
        "Choose a trial",
        trial_options,
        format_func=lambda x: f"Trial {x}",
    )

    row = trials[
        trials["trial_index"] == selected_trial
    ].iloc[0]

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Actual class",
            class_name(row["true_label"]),
        )

    with col2:
        metric_card(
            "Predicted class",
            class_name(row["predicted_label"]),
        )

    with col3:
        metric_card(
            "Model confidence",
            percentage(row["confidence"]),
        )

    with col4:
        metric_card(
            "Prediction correct",
            "Yes" if int(row["correct"]) == 1 else "No",
        )

    # A second, compact row makes the context behind each prediction
    # immediately visible without crowding the main result cards.
    st.divider()

    run_value = row.get("run", np.nan)
    run_label = (
        f"Run {int(run_value)}"
        if pd.notna(run_value)
        else "Unavailable"
    )

    decision_value = str(row.get("decision", "Unavailable")).upper()
    temporal_value = percentage(row.get("consistency_score", np.nan))

    quality_raw = row.get("quality_status", "Unavailable")
    quality_label = (
        "Pass" if str(quality_raw).startswith("PASS")
        else "Review" if pd.notna(quality_raw) and str(quality_raw) != "Unavailable"
        else "Unavailable"
    )

    context1, context2, context3, context4 = st.columns(4)

    with context1:
        metric_card("Recording run", run_label)

    with context2:
        metric_card("Reliability decision", decision_value)

    with context3:
        metric_card("Temporal agreement", temporal_value)

    with context4:
        metric_card("Signal quality", quality_label)

    st.divider()

    section_heading("Class prediction scores")

    scores = [
        float(row["p_left"]),
        float(row["p_right"]),
    ]

    fig, ax = plt.subplots(figsize=(7, 3.5))

    bars = ax.bar(
        ["Left imagery", "Right imagery"],
        scores,
        width=0.48,
        color=["#AAB8C5", "#34465A"],
    )

    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.linspace(0, 1, 6))

    ax.set_ylabel("Classifier output")

    chart_style(ax)

    for bar, score in zip(bars, scores):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            score + 0.025,
            f"{score:.1%}",
            ha="center",
            va="bottom",
            color="#34465A",
            fontsize=10,
        )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(
        "Classifier outputs are not necessarily calibrated probabilities "
        "of correctness."
    )

    st.divider()

    section_heading("Decision details")

    decision = str(
        row.get("decision", "Unavailable")
    )

    reason = str(
        row.get("decision_reason", "Unavailable")
    )

    st.markdown(
        f'<span class="ng-decision">'
        f'{escape(decision.upper())}'
        f'</span>',
        unsafe_allow_html=True,
    )

    st.write("Decision reason:", reason)

    st.divider()

    section_heading("Temporal consistency")

    window_columns = [
        "window_1_prediction",
        "window_2_prediction",
        "window_3_prediction",
    ]

    if all(
        col in trials.columns
        for col in window_columns
    ):

        window_values = [
            row[col]
            for col in window_columns
        ]

        window_data = pd.DataFrame({
            "Window": [
                "Window 1",
                "Window 2",
                "Window 3",
            ],
            "Predicted class": [
                class_name(value)
                for value in window_values
            ],
        })

        st.dataframe(
            window_data,
            hide_index=True,
            use_container_width=True,
        )

    st.divider()

    section_heading("Signal quality")

    quality_col1, quality_col2, quality_col3 = st.columns(3)

    if "max_peak_to_peak_uv" in trials.columns:

        value = row["max_peak_to_peak_uv"]

        with quality_col1:
            metric_card(
                "Maximum peak-to-peak",
                f"{value:.2f} µV" if pd.notna(value) else "N/A",
            )

    if "mean_rms_uv" in trials.columns:

        value = row["mean_rms_uv"]

        with quality_col2:
            metric_card(
                "Mean RMS",
                f"{value:.2f} µV" if pd.notna(value) else "N/A",
            )

    if "flat_channel_count" in trials.columns:

        value = row["flat_channel_count"]

        with quality_col3:
            metric_card(
                "Flat channels",
                int(value) if pd.notna(value) else "N/A",
            )

    if "quality_status" in trials.columns:

        st.caption(
            f"Signal quality status: {row['quality_status']}"
        )

    st.divider()

    section_heading("Anomaly monitoring")

    if "anomaly_flag" in trials.columns:

        anomaly_flag = row["anomaly_flag"]

        if pd.notna(anomaly_flag) and int(anomaly_flag) == 1:

            st.markdown(
                '<div class="ng-notice ng-notice-warning">'
                'The experimental anomaly detector flagged this trial.'
                '</div>',
                unsafe_allow_html=True,
            )

        else:

            st.caption(
                "The experimental anomaly detector did not flag this trial."
            )

        if "anomaly_score" in trials.columns:

            st.write(
                "Anomaly score:",
                f"{row['anomaly_score']:.5f}",
            )


# =========================================================
# 11. NOISE ROBUSTNESS
# =========================================================

with noise_tab:

    section_heading(
        "Noise robustness",
        "How simulated EEG noise affects decoder performance "
        "across repeated experimental seeds.",
    )

    noise_data = (
        collapse_summary
        .sort_values("noise_std_uv")
        .reset_index(drop=True)
    )

    x_positions = np.arange(len(noise_data))
    x_labels = noise_labels(noise_data)

    # Decoder performance
    section_heading("Decoder performance under increasing noise")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        x_positions,
        noise_data["mean_accuracy"],
        marker="o",
        linewidth=2,
        markersize=6,
        color="#34465A",
        label="Mean accuracy",
    )

    ax.plot(
        x_positions,
        noise_data["mean_balanced_accuracy"],
        marker="s",
        linewidth=2,
        markersize=6,
        color="#AAB8C5",
        label="Balanced accuracy",
    )

    ax.set_xticks(x_positions, x_labels)
    ax.set_xlabel("Added noise standard deviation (µV)")
    ax.set_ylabel("Performance")
    ax.set_ylim(0, 1.05)

    chart_style(ax)


    ax.legend(
        frameon=False,
        loc="best",
    )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(
        "Each noise level summarizes the available experimental batches."
    )

    st.divider()

    # Confidence and concentration
    section_heading("Confidence and prediction concentration")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        x_positions,
        noise_data["mean_confidence"],
        marker="o",
        linewidth=2,
        markersize=6,
        color="#34465A",
        label="Mean confidence",
    )

    ax.plot(
        x_positions,
        noise_data["mean_dominant_class_fraction"],
        marker="s",
        linewidth=2,
        markersize=6,
        color="#AAB8C5",
        label="Dominant-class fraction",
    )

    ax.set_xticks(x_positions, x_labels)
    ax.set_xlabel("Added noise standard deviation (µV)")
    ax.set_ylabel("Fraction")
    ax.set_ylim(0, 1.08)

    chart_style(ax)


    ax.legend(
        frameon=False,
        loc="best",
    )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.divider()

    section_heading("Noise experiment summary")

    summary_columns = [
        "noise_std_uv",
        "batches",
        "mean_accuracy",
        "mean_balanced_accuracy",
        "mean_confidence",
        "mean_dominant_class_fraction",
        "collapse_flag_rate",
    ]

    st.dataframe(
        noise_data[summary_columns].style.format({
            "mean_accuracy": "{:.1%}",
            "mean_balanced_accuracy": "{:.1%}",
            "mean_confidence": "{:.1%}",
            "mean_dominant_class_fraction": "{:.1%}",
            "collapse_flag_rate": "{:.1%}",
        }),
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "These experiments use simulated added noise and do not "
        "represent every real-world EEG artifact."
    )


# =========================================================
# 12. PREDICTION COLLAPSE
# =========================================================

with collapse_tab:

    section_heading(
        "Prediction-collapse monitor",
        "Monitoring excessive concentration in predicted classes "
        "alongside unusually high classifier confidence.",
    )

    noise_levels = sorted(
        collapse_batches["noise_std_uv"].unique().tolist()
    )

    selected_noise = st.selectbox(
        "Experimental noise level",
        noise_levels,
        format_func=lambda x: f"{x:g} µV",
        key="collapse_noise_level",
    )

    selected_batches = collapse_batches[
        collapse_batches["noise_std_uv"] == selected_noise
    ].copy()

    selected_batches["collapse_flag"] = (
        pd.to_numeric(
            selected_batches["collapse_flag"],
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )

    flagged_count = int(
        selected_batches["collapse_flag"].sum()
    )

    total_batches = len(selected_batches)

    warning_rate = (
        flagged_count / total_batches
        if total_batches
        else np.nan
    )

    mean_confidence = selected_batches[
        "mean_confidence"
    ].mean()

    dominant_fraction = selected_batches[
        "dominant_class_fraction"
    ].mean()

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Batches flagged",
            f"{flagged_count}/{total_batches}",
        )

    with col2:
        metric_card(
            "Warning rate",
            percentage(warning_rate),
        )

    with col3:
        metric_card(
            "Mean confidence",
            percentage(mean_confidence),
        )

    with col4:
        metric_card(
            "Mean dominant-class fraction",
            percentage(dominant_fraction),
        )

    if flagged_count > 0:

        st.markdown(
            '<div class="ng-notice ng-notice-warning">'
            'Prediction-collapse warning detected in one or more '
            'experimental batches.'
            '</div>',
            unsafe_allow_html=True,
        )

    else:

        st.caption(
            "No prediction-collapse warning was triggered "
            "at this noise level."
        )

    st.divider()

    section_heading("Individual batch results")

    batch_columns = [
        "seed",
        "n_trials",
        "dominant_class",
        "dominant_class_fraction",
        "mean_confidence",
        "high_confidence_wrong_fraction",
        "accuracy",
        "balanced_accuracy",
        "collapse_flag",
    ]

    st.dataframe(
        selected_batches[batch_columns].style.format({
            "dominant_class_fraction": "{:.1%}",
            "mean_confidence": "{:.1%}",
            "high_confidence_wrong_fraction": "{:.1%}",
            "accuracy": "{:.1%}",
            "balanced_accuracy": "{:.1%}",
        }),
        hide_index=True,
        use_container_width=True,
    )

    st.divider()

    section_heading("Warning rate across noise levels")

    collapse_chart_data = (
        collapse_summary
        .sort_values("noise_std_uv")
        .reset_index(drop=True)
    )

    chart_positions = np.arange(
        len(collapse_chart_data)
    )

    chart_labels = noise_labels(
        collapse_chart_data
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        chart_positions,
        collapse_chart_data["collapse_flag_rate"],
        marker="o",
        linewidth=2,
        markersize=7,
        color="#34465A",
    )

    ax.set_xticks(chart_positions, chart_labels)
    ax.set_xlabel("Added noise standard deviation (µV)")
    ax.set_ylabel("Fraction of batches flagged")
    ax.set_ylim(-0.03, 1.08)

    chart_style(ax)


    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(
        "This is a batch-level experimental monitor. "
        "It does not independently validate individual trial decisions "
        "or guarantee safe BCI operation."
    )


# =========================================================
# 13. METHODOLOGY
# =========================================================

with methods_tab:

    section_heading(
        "Methodology",
        "How the NeuroGuard experimental framework was developed "
        "and what its current results can establish.",
    )

    section_heading("System architecture")

    st.markdown("""
    NeuroGuard is an experimental reliability-monitoring
    framework for EEG-based motor-imagery classification.

    The research pipeline includes:

    1. EEG preprocessing and filtering.
    2. Common Spatial Patterns (CSP) feature extraction.
    3. Linear Discriminant Analysis (LDA) classification.
    4. Confidence monitoring.
    5. Signal-quality checks.
    6. Temporal consistency analysis.
    7. Anomaly monitoring.
    8. Simulated ACCEPT / ABSTAIN decisions.
    9. Batch-level prediction-collapse monitoring.
    """)

    st.divider()

    section_heading("Prediction-collapse rule")

    st.markdown("""
    The current experimental warning rule flags a batch when:

    - The dominant predicted class represents at least 90% of predictions.
    - Mean classifier confidence is at least 95%.

    These are exploratory heuristic thresholds, not clinically
    validated limits.
    """)

    st.divider()

    section_heading("Important research limitations")

    st.markdown("""
    - The current evaluation uses one participant and a limited
      set of EEG recordings.
    - Leave-One-Run-Out evaluation is not cross-subject validation.
    - LDA classifier outputs are not necessarily calibrated
      probabilities of correctness.
    - Simulated noise does not reproduce every real-world EEG artifact.
    - Existing anomaly detectors did not demonstrate reliable
      discrimination in these experiments.
    - The collapse monitor detects extreme batch-level prediction
      concentration, not all possible forms of model degradation.
    - The ACCEPT / ABSTAIN logic is an experimental demonstration,
      not a validated safety mechanism.
    """)

    st.divider()

    section_heading("System scope")

    st.markdown(
        '<div class="ng-notice">'
        '<strong>NeuroGuard V1 is an offline research demonstration.</strong><br>'
        'It does not diagnose medical conditions, decode arbitrary thoughts, '
        'control actual prosthetics, or guarantee the safety of '
        'brain-computer interfaces.'
        '</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.markdown(
    '<div class="ng-footer">'
    'NEUROGUARD &nbsp; · &nbsp; EXPERIMENTAL EEG RELIABILITY RESEARCH'
    '</div>',
    unsafe_allow_html=True,
)
