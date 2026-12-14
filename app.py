import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------
# SomniTrace: fixed two-state Gaussian HMM application
# ------------------------------------------------------------
st.set_page_config(
    page_title="SomniTrace | Sleep–Wake Research",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Fixed parameters from the trained research notebook.
PI = np.array([0.46048865, 0.53951135], dtype=float)
A = np.array(
    [[0.92954811, 0.07045189],
     [0.04311332, 0.95688668]],
    dtype=float,
)
MEANS = np.array([1.68604457, 4.86266194], dtype=float)
VARIANCES = np.array([0.02248951, 2.16425521], dtype=float)
SLEEP_STATE = int(np.argmin(MEANS))
WAKE_STATE = int(np.argmax(MEANS))
STATE_NAMES = {SLEEP_STATE: "Sleep", WAKE_STATE: "Wake"}
SAMPLE_SECONDS = 30  # REST actigraphy sampling interval

# --------------------------- Styling -------------------------
st.markdown(
    """
    <style>
    :root {
        --st-bg: #080b14;
        --st-panel: #111a2b;
        --st-panel-2: #15233a;
        --st-border: rgba(112, 145, 205, .28);
        --st-purple: #8b5cf6;
        --st-blue: #38bdf8;
        --st-text: #edf2ff;
        --st-muted: #9aa8c2;
    }
    .stApp { background: #080b14; color: var(--st-text); }
    [data-testid="stHeader"] { background: rgba(8,11,20,.92); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101329 0%, #17103b 100%);
        border-right: 1px solid rgba(139,92,246,.20);
    }
    [data-testid="stSidebar"] * { color: #e5e7f5; }
    h1, h2, h3 { color: #f4f5ff !important; }
    p, label, .stCaption { color: #c1cbe0; }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #172943, #111827);
        border: 1px solid var(--st-border);
        padding: 16px 18px;
        border-radius: 15px;
        min-height: 112px;
    }
    [data-testid="stMetricLabel"] { color: #aebbd2 !important; }
    [data-testid="stMetricValue"] { color: #f5f3ff !important; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--st-border);
        border-radius: 16px;
    }
    .hero {
        padding: 24px 26px;
        border-radius: 20px;
        background: radial-gradient(circle at 85% 10%, rgba(99,102,241,.24), transparent 34%),
                    linear-gradient(120deg, #141b31, #101827 70%);
        border: 1px solid var(--st-border);
        margin-bottom: 18px;
    }
    .hero-kicker {
        color: #b9a7ff; font-size: .78rem; letter-spacing: .16em;
        text-transform: uppercase; font-weight: 700;
    }
    .hero-title { color: #f7f5ff; font-size: 2.35rem; font-weight: 750; margin: 4px 0; }
    .hero-sub { color: #aab8d1; font-size: 1rem; }
    .section-note { color: #9eacc5; font-size: .88rem; }
    .notice {
        background: rgba(120, 82, 20, .18);
        border: 1px solid rgba(232, 176, 75, .62);
        border-left: 5px solid #e8b04b;
        border-radius: 12px;
        padding: 15px 17px;
        color: #f5e7c7;
        margin: 12px 0 22px 0;
    }
    .notice strong { color: #ffe2a3; }
    .small-muted { color: #9aa8c2; font-size: .82rem; }
    .stButton button, .stDownloadButton button {
        border-radius: 10px; border: 1px solid #7664d8;
        background: #29234b; color: #f7f5ff !important;
    }
    .stButton button:hover, .stDownloadButton button:hover {
        border-color: #a78bfa; color: #ffffff !important;
        background: #373064;
    }

    /* Consistent high-contrast typography across Streamlit widgets. */
    .stApp, [data-testid="stAppViewContainer"] {
        color: #edf2ff !important;
    }
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
    label, [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {
        color: #d6def0 !important;
    }
    h1, h2, h3, h4, h5, h6,
    [data-testid="stSubheader"] {
        color: #f5f7ff !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: #f0edff !important;
    }
    [data-testid="stFileUploader"] section {
        background: #151f32 !important;
        border: 1px dashed #7183ad !important;
        border-radius: 13px !important;
    }
    [data-testid="stFileUploader"] small,
    [data-testid="stFileUploader"] span,
    [data-testid="stFileUploader"] p {
        color: #d5def0 !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #344663;
        border-radius: 10px;
    }
    [data-testid="stAlert"] {
        border: 1px solid #496080;
        border-radius: 12px;
    }
    [data-testid="stProgressBar"] > div {
        background: #26344c !important;
    }
    [data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, #8b5cf6, #38bdf8) !important;
    }
    [data-testid="stMetricDelta"] { color: #c4b5fd !important; }
    .stCode, [data-testid="stCode"] {
        background: #111a2b !important;
        border: 1px solid #344663 !important;
    }
    /* Prevent low-contrast secondary text in the sidebar. */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: #d9def0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------- Plotly contrast helper ----------------
def apply_chart_theme(fig):
    """Force readable text and grid colours on every Plotly chart."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(14,20,34,0.78)",
        font=dict(family="Arial, sans-serif", size=13, color="#E8EEFC"),
        legend=dict(
            font=dict(color="#E8EEFC", size=12),
            title=dict(font=dict(color="#F4F6FF", size=12)),
            bgcolor="rgba(17,26,43,0.78)",
            bordercolor="rgba(112,145,205,0.25)",
            borderwidth=1,
        ),
        title=dict(font=dict(color="#F4F6FF", size=16)),
        hoverlabel=dict(
            bgcolor="#18243A", bordercolor="#7183AD",
            font=dict(color="#FFFFFF", size=12),
        ),
    )
    fig.update_xaxes(
        color="#DCE6F7",
        tickfont=dict(color="#DCE6F7", size=11),
        title_font=dict(color="#F4F6FF", size=12),
        gridcolor="rgba(157,177,211,0.18)",
        linecolor="#607392",
        zerolinecolor="rgba(157,177,211,0.25)",
    )
    fig.update_yaxes(
        color="#DCE6F7",
        tickfont=dict(color="#DCE6F7", size=11),
        title_font=dict(color="#F4F6FF", size=12),
        gridcolor="rgba(157,177,211,0.18)",
        linecolor="#607392",
        zerolinecolor="rgba(157,177,211,0.25)",
    )
    return fig


# ------------------------- HMM functions ----------------------
def log_emission(x):
    x = np.asarray(x, dtype=float)
    return -0.5 * (
        np.log(2 * np.pi * VARIANCES)[None, :]
        + ((x[:, None] - MEANS[None, :]) ** 2) / VARIANCES[None, :]
    )


def viterbi_log(x):
    """Decode one continuous valid sequence using the fixed HMM."""
    log_b = log_emission(x)
    log_a = np.log(np.maximum(A, 1e-300))
    log_pi = np.log(np.maximum(PI, 1e-300))
    T, n_states = log_b.shape
    delta = np.empty((T, n_states))
    back = np.zeros((T, n_states), dtype=int)
    delta[0] = log_pi + log_b[0]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + log_a
        back[t] = np.argmax(scores, axis=0)
        delta[t] = np.max(scores, axis=0) + log_b[t]
    path = np.zeros(T, dtype=int)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(T - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def posterior_confidence(x, path):
    """Posterior probability of each Viterbi-assigned state."""
    log_b = log_emission(x)
    b = np.exp(np.clip(log_b, -745, 100))
    T = len(x)
    alpha = np.zeros((T, 2))
    scales = np.zeros(T)
    alpha[0] = PI * b[0]
    scales[0] = max(alpha[0].sum(), 1e-300)
    alpha[0] /= scales[0]
    for t in range(1, T):
        alpha[t] = (alpha[t - 1] @ A) * b[t]
        scales[t] = max(alpha[t].sum(), 1e-300)
        alpha[t] /= scales[t]
    beta = np.ones((T, 2))
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (b[t + 1] * beta[t + 1])
        beta[t] /= max(scales[t + 1], 1e-300)
    gamma = alpha * beta
    gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
    return gamma[np.arange(T), path]


def make_segments(valid_mask):
    positions = np.flatnonzero(valid_mask)
    if len(positions) == 0:
        return []
    return [
        part for part in np.split(
            positions, np.where(np.diff(positions) != 1)[0] + 1
        ) if len(part)
    ]


def build_episodes(result):
    """Create state runs without joining across excluded rows."""
    episodes = []
    current_state = None
    start_pos = None
    previous_pos = None

    for row in result[["row_position", "HMM_prediction"]].itertuples(index=False):
        pos, state = int(row.row_position), row.HMM_prediction
        if state not in ("Sleep", "Wake"):
            if current_state is not None:
                episodes.append((current_state, start_pos, previous_pos))
            current_state, start_pos, previous_pos = None, None, None
            continue

        if current_state == state and previous_pos is not None and pos == previous_pos + 1:
            previous_pos = pos
        else:
            if current_state is not None:
                episodes.append((current_state, start_pos, previous_pos))
            current_state, start_pos, previous_pos = state, pos, pos

    if current_state is not None:
        episodes.append((current_state, start_pos, previous_pos))

    frame = pd.DataFrame(episodes, columns=["State", "Start row", "End row"])
    if not frame.empty:
        frame["Duration (min)"] = (
            (frame["End row"] - frame["Start row"] + 1) * SAMPLE_SECONDS / 60
        )
    return frame


def annotation_agreement(result, column):
    """Agreement with an existing annotation; not clinical accuracy."""
    labels = result[column].astype("string").str.strip().str.lower()
    mapped = labels.map({"s": "Sleep", "w": "Wake"})
    usable = result["HMM_prediction"].isin(["Sleep", "Wake"]) & mapped.notna()
    n = int(usable.sum())
    if n == 0:
        return None, 0
    agreement = float(
        (result.loc[usable, "HMM_prediction"].to_numpy()
         == mapped.loc[usable].to_numpy()).mean() * 100
    )
    return agreement, n


def infer_recording_days(raw):
    """Estimate recording-day index from row order and REST sampling interval."""
    return (np.arange(len(raw)) * SAMPLE_SECONDS // 86400) + 1


# ----------------------------- Sidebar ------------------------
with st.sidebar:
    st.markdown("## ☾ SomniTrace")
    st.caption("SLEEP–WAKE RESEARCH")
    page = st.radio(
        "Navigate",
        ["Participant analysis", "Overview", "Model & methodology"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**Research model**")
    st.caption("Two-state Gaussian HMM")
    st.caption("Fixed trained parameters")
    st.caption("REST actigraphy · 30-second epochs")
    st.divider()
    st.caption("Research demonstration only · Not a clinical tool")

# ------------------------------ Header ------------------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Actigraphy · Hidden Markov Models</div>
      <div class="hero-title">☾ SomniTrace</div>
      <div class="hero-sub">Uncovering hidden sleep–wake patterns through movement data.</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Overview":
    st.subheader("Sleep–wake analysis workspace")
    st.markdown(
        "Upload one participant's REST-compatible actigraphy CSV to apply the "
        "pre-trained two-state Gaussian HMM. The model is not retrained on uploaded data."
    )
    st.info(
        "Start with one participant file at a time. Required columns: `vm` and `CK`. "
        "Optional time descriptors: `weekday` and `time`."
    )
    st.markdown("#### Analysis workflow")
    c1, c2, c3 = st.columns(3)
    c1.metric("Hidden states", "2", help="Sleep and Wake")
    c2.metric("Sampling interval", "30 sec", help="REST dataset epoch length")
    c3.metric("Model training", "Completed", help="Fixed parameters from the research notebook")
    st.markdown("#### What the application reports")
    st.write(
        "- Participant file and all supplied attributes\n"
        "- Data quality, valid observations and excluded nonwear rows\n"
        "- HMM sleep–wake predictions and posterior confidence\n"
        "- State timelines, hourly patterns and episode durations\n"
        "- Agreement with available annotations, clearly distinguished from ground truth\n"
        "- Downloadable row-level predictions"
    )

elif page == "Model & methodology":
    st.subheader("Model & methodology")
    st.markdown(
        """
        **Observation:** `log1p(vm)`, where `vm` is vector magnitude.

        **Hidden states:** Sleep and Wake. The state with the lower learned emission
        mean is labelled Sleep; the higher-mean state is labelled Wake.

        **Training:** Baum–Welch in the research notebook. This application uses
        the fixed trained parameters and does not retrain on uploaded participants.

        **Decoding:** Viterbi algorithm. Forward–backward calculations provide
        posterior confidence for the assigned state.

        **Nonwear handling:** `CK = n` rows and invalid movement observations are
        excluded. Predictions are run separately on each continuous valid segment,
        so the model does not transition across excluded rows.

        **Annotation comparison:** Oakley, Sadeh, Fourier HMM and LSTM columns,
        when present, are used only for post-prediction comparison. They are not
        used to train or generate HMM predictions.
        """
    )
    st.markdown("#### Fixed trained parameters")
    st.write("Initial probabilities")
    st.code(np.array2string(PI, precision=8))
    st.write("Transition matrix")
    st.code(np.array2string(A, precision=8))
    st.write("Emission means")
    st.code(np.array2string(MEANS, precision=8))
    st.write("Emission variances")
    st.code(np.array2string(VARIANCES, precision=8))
    st.warning(
        "There is no independent PSG ground truth in this workflow. Agreement with "
        "existing algorithm annotations must not be described as clinical accuracy."
    )

else:
    st.subheader("Participant analysis")
    st.markdown(
        '<div class="section-note">Upload one participant CSV. The file is processed '
        'locally within this Streamlit session using the fixed trained HMM.</div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Upload participant actigraphy CSV",
        type=["csv"],
        help="One participant per file. Required columns: vm and CK.",
    )

    if uploaded is None:
        st.info("Upload a participant CSV to view its attributes and sleep–wake analysis.")
    else:
        try:
            raw = pd.read_csv(uploaded)
            required = {"vm", "CK"}
            missing = required - set(raw.columns)

            if missing:
                st.error("Missing required column(s): " + ", ".join(sorted(missing)))
                st.stop()
            if raw.empty:
                st.error("The uploaded CSV contains no observations.")
                st.stop()

            st.markdown("#### Participant file")
            file_col, rows_col, cols_col, interval_col = st.columns(4)
            file_col.metric("File", uploaded.name[:22] + ("…" if len(uploaded.name) > 22 else ""))
            rows_col.metric("Observations", f"{len(raw):,}")
            cols_col.metric("Attributes", f"{len(raw.columns):,}")
            interval_col.metric("Epoch length", "30 seconds")

            # Data cleaning and validity mask.
            vm = pd.to_numeric(raw["vm"], errors="coerce")
            ck = raw["CK"].astype("string").str.strip().str.lower()
            invalid_vm = vm.isna() | ~np.isfinite(vm) | (vm < 0)
            nonwear = ck.eq("n").fillna(False)
            missing_ck = ck.isna()
            valid = (~invalid_vm) & (~nonwear) & (~missing_ck)
            segments = make_segments(valid.to_numpy())

            if not segments:
                st.error("No valid wear observations were found in this file.")
                st.stop()

            result = raw.copy()
            result.insert(0, "row_position", np.arange(len(raw)))
            result["log1p_vm"] = np.nan
            result["HMM_prediction"] = "Excluded"
            result["HMM_state_index"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
            result["HMM_posterior_confidence"] = np.nan
            result["exclusion_reason"] = ""
            result.loc[nonwear, "exclusion_reason"] = "CK nonwear"
            result.loc[invalid_vm, "exclusion_reason"] = "Invalid or missing vm"
            result.loc[missing_ck, "exclusion_reason"] = "Missing CK label"

            progress = st.progress(0, text="Applying the trained HMM…")
            for i, positions in enumerate(segments):
                x = np.log1p(vm.iloc[positions].to_numpy(dtype=float))
                path = viterbi_log(x)
                confidence = posterior_confidence(x, path)
                labels = [STATE_NAMES[int(state)] for state in path]
                result.loc[positions, "log1p_vm"] = x
                result.loc[positions, "HMM_prediction"] = labels
                result.loc[positions, "HMM_state_index"] = path
                result.loc[positions, "HMM_posterior_confidence"] = confidence
                progress.progress((i + 1) / len(segments), text=f"Processing segment {i + 1}/{len(segments)}")
            progress.empty()

            predicted = result[result["HMM_prediction"].isin(["Sleep", "Wake"])].copy()
            n_valid = len(predicted)
            sleep_n = int((predicted["HMM_prediction"] == "Sleep").sum())
            wake_n = int((predicted["HMM_prediction"] == "Wake").sum())
            excluded_n = len(result) - n_valid
            sleep_pct = sleep_n / n_valid * 100
            wake_pct = wake_n / n_valid * 100

            st.success(
                f"Analysis completed · {n_valid:,} valid observations · "
                f"{len(segments):,} continuous segments"
            )

            # All source attributes, types, missingness and descriptive statistics.
            with st.expander("Explore all participant attributes", expanded=False):
                st.markdown("**All columns supplied in the uploaded file**")
                st.dataframe(raw.head(100), use_container_width=True, height=260)
                profile = pd.DataFrame({
                    "Attribute": raw.columns,
                    "Data type": [str(raw[c].dtype) for c in raw.columns],
                    "Missing values": [int(raw[c].isna().sum()) for c in raw.columns],
                    "Unique values": [int(raw[c].nunique(dropna=True)) for c in raw.columns],
                })
                st.dataframe(profile, use_container_width=True, hide_index=True)
                st.markdown("**Numeric descriptive statistics**")
                numeric = raw.select_dtypes(include=np.number)
                if not numeric.empty:
                    st.dataframe(numeric.describe().T, use_container_width=True)
                else:
                    st.caption("No numeric columns available.")

            st.markdown("#### Data quality")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Valid observations", f"{n_valid:,}")
            q2.metric("Nonwear rows", f"{int(nonwear.sum()):,}")
            q3.metric("Other invalid rows", f"{int((~valid & ~nonwear).sum()):,}")
            q4.metric("Continuous segments", f"{len(segments):,}")

            # Main predicted outcomes.
            st.markdown("#### Sleep–wake predictions")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Sleep", f"{sleep_pct:.2f}%")
            m2.metric("Predicted Wake", f"{wake_pct:.2f}%")
            m3.metric("Sleep epochs", f"{sleep_n:,}")
            m4.metric("Wake epochs", f"{wake_n:,}")

            # This notice is intentionally immediately below the prediction metrics.
            st.markdown(
                """
                <div class="notice">
                  <strong>⚠ Important: Research interpretation notice</strong><br><br>
                  The sleep–wake states shown above are experimental predictions from
                  a two-state Gaussian Hidden Markov Model using actigraphy movement
                  data. They have <strong>not been clinically validated against
                  independent Polysomnography (PSG) ground truth</strong>.<br><br>
                  Interpret these results as research estimates, not definitive
                  measurements of actual sleep or wakefulness. Do not rely on them
                  alone for health-related or clinical decisions.
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Sleep/wake distribution.
            left, right = st.columns([0.9, 1.5])
            with left:
                st.markdown("##### Predicted state distribution")
                distribution = pd.DataFrame({
                    "State": ["Sleep", "Wake"],
                    "Percentage": [sleep_pct, wake_pct],
                })
                fig_dist = px.pie(
                    distribution, names="State", values="Percentage", hole=0.68,
                    color="State",
                    color_discrete_map={"Sleep": "#9b7cff", "Wake": "#38bdf8"},
                )
                fig_dist.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#dce6f7", margin=dict(t=15, b=10, l=5, r=5),
                    legend_title_text="",
                )
                apply_chart_theme(fig_dist)
                st.plotly_chart(fig_dist, use_container_width=True)
            with right:
                st.markdown("##### Sleep–wake timeline")
                timeline = result[["row_position", "HMM_prediction"]].copy()
                timeline["State value"] = timeline["HMM_prediction"].map(
                    {"Sleep": 1, "Wake": 0}
                )
                timeline["State"] = timeline["HMM_prediction"]
                fig_timeline = px.scatter(
                    timeline, x="row_position", y="State value", color="State",
                    color_discrete_map={"Sleep": "#9b7cff", "Wake": "#38bdf8", "Excluded": "#64748b"},
                    render_mode="webgl",
                )
                fig_timeline.update_traces(marker=dict(size=3), selector=dict(mode="markers"))
                fig_timeline.update_yaxes(
                    tickmode="array", tickvals=[0, 1], ticktext=["Wake", "Sleep"],
                    range=[-0.3, 1.3], title=""
                )
                fig_timeline.update_xaxes(title="Observation row")
                fig_timeline.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#dce6f7", margin=dict(t=15, b=35, l=10, r=10),
                    legend_title_text="",
                )
                apply_chart_theme(fig_timeline)
                st.plotly_chart(fig_timeline, use_container_width=True)

            # Episode/run-duration statistics.
            st.markdown("#### Sleep and wake episodes")
            episodes = build_episodes(result)
            if not episodes.empty:
                sleep_runs = episodes[episodes["State"] == "Sleep"]["Duration (min)"]
                wake_runs = episodes[episodes["State"] == "Wake"]["Duration (min)"]
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("Sleep episodes", f"{len(sleep_runs):,}")
                e2.metric("Median sleep episode", f"{sleep_runs.median():.1f} min" if len(sleep_runs) else "—")
                e3.metric("Wake episodes", f"{len(wake_runs):,}")
                e4.metric("Median wake episode", f"{wake_runs.median():.1f} min" if len(wake_runs) else "—")
                fig_runs = px.box(
                    episodes, x="State", y="Duration (min)", color="State",
                    color_discrete_map={"Sleep": "#9b7cff", "Wake": "#38bdf8"},
                    points="outliers", title="Distribution of continuous state-run durations",
                )
                fig_runs.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#dce6f7", margin=dict(t=45, b=10),
                    showlegend=False,
                )
                apply_chart_theme(fig_runs)
                st.plotly_chart(fig_runs, use_container_width=True)
                with st.expander("View episode table"):
                    st.dataframe(episodes, use_container_width=True, hide_index=True)
            else:
                st.info("No continuous sleep/wake episodes could be summarised.")

            # Weekday patterns are shown only when the source supplies weekday.
            if "weekday" in result.columns:
                st.markdown("#### Sleep–wake pattern by weekday")
                day_data = result[result["HMM_prediction"].isin(["Sleep", "Wake"])].copy()
                day_data["weekday"] = day_data["weekday"].astype("string").str.strip()
                day_data = day_data[day_data["weekday"].notna()]
                if not day_data.empty:
                    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday",
                                     "Friday", "Saturday", "Sunday"]
                    daily = (
                        day_data.groupby(["weekday", "HMM_prediction"])
                        .size().rename("Epochs").reset_index()
                    )
                    daily["Hours"] = daily["Epochs"] * SAMPLE_SECONDS / 3600
                    daily["weekday"] = pd.Categorical(
                        daily["weekday"], categories=weekday_order, ordered=True
                    )
                    fig_day = px.bar(
                        daily, x="weekday", y="Hours", color="HMM_prediction",
                        barmode="stack",
                        color_discrete_map={"Sleep": "#9b7cff", "Wake": "#38bdf8"},
                        labels={"weekday": "Weekday", "Hours": "Recorded hours", "HMM_prediction": "Predicted state"},
                    )
                    fig_day.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#dce6f7", margin=dict(t=15, b=10),
                    )
                    apply_chart_theme(fig_day)
                    st.plotly_chart(fig_day, use_container_width=True)
                    st.caption("Totals pool observations sharing the same weekday label across the recording; they are not individual-night sleep durations.")

            # Existing annotations are comparison references only.
            annotation_cols = [
                c for c in ["Oakley", "Sadeh", "fourier_HMM", "LSTM"] if c in result.columns
            ]
            if annotation_cols:
                st.markdown("#### Comparison with existing annotations")
                st.caption(
                    "Agreement is calculated only where both the HMM and the annotation "
                    "provide Sleep/Wake labels. These annotations are not independent PSG ground truth."
                )
                comparison = []
                for col in annotation_cols:
                    agreement, compared_n = annotation_agreement(result, col)
                    if agreement is not None:
                        comparison.append({
                            "Annotation": col,
                            "Agreement (%)": round(agreement, 2),
                            "Compared observations": compared_n,
                        })
                    else:
                        comparison.append({
                            "Annotation": col,
                            "Agreement (%)": np.nan,
                            "Compared observations": 0,
                        })
                st.dataframe(pd.DataFrame(comparison), use_container_width=True, hide_index=True)

            # Full row-level result and export.
            st.markdown("#### Prediction table")
            st.dataframe(result.head(1000), use_container_width=True, height=330)
            csv_bytes = result.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇ Download complete participant predictions",
                data=csv_bytes,
                file_name=f"{uploaded.name.rsplit('.', 1)[0]}_somnitrace_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.caption(
                "Posterior confidence is conditional on this HMM. It is not an independent "
                "measure of physiological correctness."
            )

        except Exception as exc:
            st.error(f"Could not process this CSV: {exc}")
            st.info("Check that this is a valid participant CSV containing vm and CK columns.")

st.divider()
st.caption(
    "SomniTrace · Research application · Fixed two-state Gaussian HMM · "
    "Predictions are experimental estimates, not clinical diagnoses."
)
