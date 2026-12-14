import io
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Final parameters from the trained model in project(1).ipynb.
PI = np.array([0.46048865, 0.53951135], dtype=float)
A = np.array([
    [0.92954811, 0.07045189],
    [0.04311332, 0.95688668]
], dtype=float)
MEANS = np.array([1.68604457, 4.86266194], dtype=float)
VARIANCES = np.array([0.02248951, 2.16425521], dtype=float)

SLEEP_STATE = int(np.argmin(MEANS))
WAKE_STATE = int(np.argmax(MEANS))
STATE_NAMES = {SLEEP_STATE: "sleep", WAKE_STATE: "wake"}

st.set_page_config(page_title="SomniTrace", page_icon="🌙", layout="wide")

st.title("🌙 SomniTrace")
st.subheader("Uncovering Hidden Sleep–Wake Patterns")
st.write(
    "Upload one participant's actigraphy CSV to apply the trained "
    "two-state Gaussian Hidden Markov Model."
)

with st.expander("About this model"):
    st.write(
        "This application uses the final parameters learned in the research notebook. "
        "It does not retrain the model on uploaded data. The lower-emission-mean state "
        "is labelled sleep and the higher-emission-mean state wake."
    )
    st.caption(
        "CK annotations are used only to identify nonwear observations. "
        "Existing sleep/wake labels are not used to generate predictions. "
        "Predictions are model-based estimates, not clinically verified measurements."
    )
uploaded = st.file_uploader("Upload participant CSV", type=["csv"])

def log_emission(x):
    """Return log Gaussian emission probabilities, shape (T, 2)."""
    x = np.asarray(x, dtype=float)
    return -0.5 * (
        np.log(2 * np.pi * VARIANCES)[None, :]
        + ((x[:, None] - MEANS[None, :]) ** 2) / VARIANCES[None, :]
    )

def viterbi_log(x):
    """Viterbi decoding for one continuous sequence."""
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
    """Scaled forward-backward posterior for the Viterbi-assigned state."""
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
    """Return original row positions, splitting at every excluded row."""
    positions = np.flatnonzero(valid_mask)
    if len(positions) == 0:
        return []
    return [part for part in np.split(
        positions, np.where(np.diff(positions) != 1)[0] + 1
    ) if len(part)]

if uploaded is not None:
    try:
        raw = pd.read_csv(uploaded)
        st.write("### Uploaded data")
        st.caption(f"{len(raw):,} rows · {len(raw.columns)} columns")
        st.dataframe(raw.head(8), use_container_width=True)

        required = {"vm", "CK"}
        missing = required - set(raw.columns)
        if missing:
            st.error("Missing required column(s): " + ", ".join(sorted(missing)))
            st.info("The uploaded file must contain at least the 'vm' and 'CK' columns.")
            st.stop()

        vm = pd.to_numeric(raw["vm"], errors="coerce")
        ck = raw["CK"].astype("string").str.strip().str.lower()

        valid = (
            vm.notna()
            & np.isfinite(vm)
            & (vm >= 0)
            & ck.notna()
            & (ck != "n")
        )

        segments = make_segments(valid.to_numpy())
        if not segments:
            st.error("No valid wear observations were found in this file.")
            st.stop()

        result = raw.copy()
        result.insert(0, "row_position", np.arange(len(raw)))
        result["log1p_vm"] = np.nan
        result["HMM_prediction"] = "excluded"
        result["HMM_state_index"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
        result["HMM_posterior_confidence"] = np.nan
        result["exclusion_reason"] = ""

        result.loc[ck.eq("n").fillna(False), "exclusion_reason"] = "CK nonwear"
        invalid_movement = vm.isna() | ~np.isfinite(vm) | (vm < 0)
        result.loc[invalid_movement, "exclusion_reason"] = "Invalid or missing vm"
        result.loc[ck.isna(), "exclusion_reason"] = "Missing CK label"

        progress = st.progress(0, text="Running HMM predictions...")
        for i, pos in enumerate(segments):
            x = np.log1p(vm.iloc[pos].to_numpy(dtype=float))
            path = viterbi_log(x)
            conf = posterior_confidence(x, path)
            labels = [STATE_NAMES[int(state)] for state in path]

            result.loc[pos, "log1p_vm"] = x
            result.loc[pos, "HMM_prediction"] = labels
            result.loc[pos, "HMM_state_index"] = path
            result.loc[pos, "HMM_posterior_confidence"] = conf
            progress.progress((i + 1) / len(segments),
                              text=f"Processing continuous segment {i+1} of {len(segments)}")
        progress.empty()

        predicted = result[result["HMM_prediction"].isin(["sleep", "wake"])].copy()
        n_valid = len(predicted)
        sleep_n = int((predicted["HMM_prediction"] == "sleep").sum())
        wake_n = int((predicted["HMM_prediction"] == "wake").sum())
        excluded_n = len(result) - n_valid

        st.success(f"Prediction completed: {n_valid:,} valid observations across {len(segments):,} continuous segment(s).")
        st.write("### Prediction summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Valid observations", f"{n_valid:,}")
        c2.metric("Predicted sleep", f"{sleep_n:,}", f"{sleep_n/n_valid*100:.2f}%")
        c3.metric("Predicted wake", f"{wake_n:,}", f"{wake_n/n_valid*100:.2f}%")
        c4.metric("Excluded rows", f"{excluded_n:,}")

        st.write("### Sleep–wake distribution")
        distribution = pd.DataFrame({
            "State": ["Sleep", "Wake"],
            "Observations": [sleep_n, wake_n]
        })
        fig = px.bar(distribution, x="State", y="Observations", color="State",
                     text="Observations", title="Predicted sleep and wake observations")
        st.plotly_chart(fig, use_container_width=True)

        if "time" in predicted.columns:
            times = pd.to_datetime(
                predicted["time"].astype(str), format="%H:%M:%S", errors="coerce"
            )
            if times.notna().any():
                hourly = predicted.loc[times.notna(), ["HMM_prediction"]].copy()
                hourly["Hour"] = times[times.notna()].dt.hour.to_numpy()
                hourly = (
                    hourly.groupby(["Hour", "HMM_prediction"]).size()
                    .unstack(fill_value=0).reindex(range(24), fill_value=0)
                )
                for state in ["sleep", "wake"]:
                    if state not in hourly:
                        hourly[state] = 0
                denom = hourly["sleep"] + hourly["wake"]
                hourly["Sleep %"] = np.where(denom > 0, hourly["sleep"] / denom * 100, np.nan)
                hourly["Wake %"] = np.where(denom > 0, hourly["wake"] / denom * 100, np.nan)
                st.write("### Hourly sleep–wake pattern")
                hourly_plot = hourly.reset_index().melt(
                    id_vars="Hour", value_vars=["Sleep %", "Wake %"],
                    var_name="State", value_name="Percentage"
                )
                st.plotly_chart(
                    px.line(hourly_plot, x="Hour", y="Percentage", color="State",
                            markers=True, title="Predicted state distribution by hour"),
                    use_container_width=True
                )
                st.dataframe(hourly[["sleep", "wake", "Sleep %", "Wake %"]].round(2),
                             use_container_width=True)

        st.write("### Predicted observations")
        display_cols = ["row_position", "log1p_vm", "HMM_prediction",
                        "HMM_posterior_confidence", "exclusion_reason"]
        if "weekday" in result.columns:
            display_cols.insert(1, "weekday")
        if "time" in result.columns:
            display_cols.insert(2 if "weekday" in result.columns else 1, "time")
        st.dataframe(result[display_cols].head(1000), use_container_width=True)

        csv_bytes = result.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download predictions as CSV",
            data=csv_bytes,
            file_name="somnitrace_predictions.csv",
            mime="text/csv"
       )

        st.caption(
            "Confidence is the model posterior probability of the Viterbi-assigned state. "
            "It is conditional on the model and is not an independent measure of correctness."
        )
    except Exception as exc:
        st.error(f"Could not process this CSV: {exc}")
        st.info("Check that the file is a valid participant CSV with 'vm' and 'CK' columns.")
else:
    st.info("Upload a participant CSV to begin.")
    st.write("Expected columns: `vm` and `CK`. The `weekday` and `time` columns are optional.")
