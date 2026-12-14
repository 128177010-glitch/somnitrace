# SomniTrace – Interactive HMM Application

SomniTrace is an interactive application for analysing hidden sleep–wake patterns using a custom two-state Gaussian Hidden Markov Model (HMM).

Developed using the REST dataset of elite female football athletes, the application applies the trained HMM to actigraphy data to infer sleep and wake states from movement measurements.

Built using Python and Streamlit.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the application:

   ```bash
   streamlit run app.py
   ```

## Deploy online using Streamlit Community Cloud

1. Create a GitHub repository for this application.
2. Upload `app.py` and `requirements.txt` to the repository root.
3. Sign in to Streamlit Community Cloud using GitHub.
4. Create a new app, select the repository, branch, and `app.py`.
5. Deploy and share the generated app URL with your faculty member.

## Input CSV requirements

Required:
- `vm`: vector magnitude movement observations
- `CK`: annotation column used only to identify nonwear rows (`n`)

Optional:
- `weekday`
- `time` in HH:MM:SS format

The application uses the fixed final HMM parameters from the research notebook.
It does not retrain the HMM on uploaded files. Nonwear and invalid rows are
excluded from prediction; the Viterbi algorithm is run separately within each
continuous valid segment, so no transition is made across an excluded row.

## Important interpretation note

Predictions are model-based estimates. Existing classifier annotations are not
used to produce predictions, and posterior confidence is not an independent
measure of physiological correctness. This application is intended for research
demonstration, not clinical use.
