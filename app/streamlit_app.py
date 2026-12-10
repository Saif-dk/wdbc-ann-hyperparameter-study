"""Research demo: malignancy risk score from the 30 Wisconsin Diagnostic Breast Cancer measurements.

Run from the repository root:   streamlit run app/streamlit_app.py

The model is loaded from the MLflow registry (alias in config.yaml); if the registry is not available the
local copy in models/ is used. Not a medical device.
"""
import json
import os
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.final_model import linear_contributions  # noqa: E402
from src.utils import load_config  # noqa: E402

st.set_page_config(page_title="Breast cancer risk score (research demo)", layout="wide")
CONFIG = load_config(str(ROOT / "config.yaml"))
FM = CONFIG["final_model"]
MODELS_DIR = Path(os.environ.get("WDBC_MODELS_DIR", ROOT / FM["models_dir"]))
USE_REGISTRY = os.environ.get("WDBC_USE_REGISTRY", "1") == "1"
HARD_ROWS = [40, 73, 135, 297]          # malignant patients that every model tested classifies as benign


@st.cache_data
def reference_data():
    bunch = load_breast_cancer(as_frame=True)
    return bunch.data.copy(), (1 - bunch.target).rename("malignant")      # 1 = malignant


@st.cache_resource
def load_artifacts(models_dir: str, use_registry: bool):
    d = Path(models_dir)
    info = json.loads((d / "final_model_info.json").read_text())
    ops = pd.read_csv(d / "operating_points.csv")
    card = (d / "model_card.md").read_text(encoding="utf-8")
    model, source = None, f"local file ({d.name}/final_model.joblib)"
    if use_registry:
        try:
            import mlflow
            uri = FM["tracking_uri"]
            if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
                uri = "sqlite:///" + str(ROOT / uri[len("sqlite:///"):])           # make the relative path absolute
            mlflow.set_tracking_uri(uri)
            model = mlflow.sklearn.load_model(f"models:/{FM['model_name']}@{FM['alias']}")
            source = f"MLflow registry ({FM['model_name']}@{FM['alias']})"
        except Exception:
            model = None
    if model is None:
        model = joblib.load(d / "final_model.joblib")
    return model, info, ops, card, source


model, info, ops, card, source = load_artifacts(str(MODELS_DIR), USE_REGISTRY)
names = info["feature_names"]
X_ref, y_ref = reference_data()
lo, hi = X_ref.min(), X_ref.max()

presets = {"Average patient": X_ref.mean(), "Typical benign tumour": X_ref[y_ref == 0].median(),
           "Typical malignant tumour": X_ref[y_ref == 1].median()}
for r in HARD_ROWS:
    presets[f"Hard case: row {r} (malignant, looks benign)"] = X_ref.iloc[r]


def apply_preset():
    row = presets[st.session_state["preset"]]
    for f in names:
        st.session_state[f"in::{f}"] = float(row[f])


if "initialized" not in st.session_state:
    st.session_state["preset"] = "Average patient"
    apply_preset()
    st.session_state["initialized"] = True

st.title("Breast cancer risk score")
st.warning("**Research demonstration. Not a medical device and not for clinical use.** The model was built on a public benchmark "
           "data set (569 patients) and has not been validated on other populations.")

# ---- operating point ----
st.sidebar.header("Operating point")
mode = st.sidebar.radio("How to set the threshold", ["By the cost of a missed cancer", "Custom threshold"], key="mode")
if mode == "By the cost of a missed cancer":
    ratios = [int(r) for r in ops["cost_ratio"]]
    ratio = st.sidebar.select_slider("One missed cancer counts as this many false alarms", options=ratios,
                                     value=int(info["default_cost_ratio"]), key="ratio")
    op = ops[ops["cost_ratio"] == ratio].iloc[0]
    threshold = float(op["threshold"])
    st.sidebar.write(f"Threshold **{threshold:.3f}**. Across the 569 patients of the data set (cross-validated) this setting misses about "
                     f"**{op['fn_per_fold'] * 10:.1f}** cancers and raises about **{op['fp_per_fold'] * 10:.1f}** false alarms.")
    st.sidebar.caption("The default ratio is a placeholder: the right value is a clinical decision.")
else:
    threshold = st.sidebar.slider("Probability threshold", 0.01, 0.99, 0.5, 0.01, key="threshold")
st.sidebar.caption(f"Model: {info['candidate_label']}, trained {info['date']}. Loaded from: {source}.")

tab_one, tab_batch, tab_about = st.tabs(["Single patient", "Batch (CSV)", "About the model"])

# ---- single patient ----
with tab_one:
    st.selectbox("Example patient", list(presets), key="preset", on_change=apply_preset)
    groups = {"Mean values": [n for n in names if n.startswith("mean ")],
              "Standard errors": [n for n in names if n.endswith(" error")],
              "Worst values": [n for n in names if n.startswith("worst ")]}
    for col, (title, feats) in zip(st.columns(3), groups.items()):
        col.subheader(title)
        for f in feats:
            col.number_input(f, key=f"in::{f}", format="%.5f", step=float((hi[f] - lo[f]) / 200) or 0.01)

    values = {f: float(st.session_state[f"in::{f}"]) for f in names}
    x = pd.DataFrame([values], columns=names)
    p = float(model.predict_proba(x)[0, 1])
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Probability of malignancy", f"{p:.1%}")
    c2.metric("Threshold", f"{threshold:.3f}")
    c3.metric("Decision", "Flag for follow-up" if p >= threshold else "Below threshold")

    outside = [f for f in names if not lo[f] <= values[f] <= hi[f]]
    if outside:
        st.warning("Values outside the range seen in training (predictions are unreliable): " + ", ".join(outside))
    if info["candidate"] != "logreg":
        st.info("Feature contributions are shown for the logistic-regression model only.")
    else:
        contrib = linear_contributions(model, x)
        top = contrib.reindex(contrib["contribution"].abs().sort_values(ascending=False).head(10).index)
        st.subheader("What drives this score")
        st.caption("Contribution of each feature to the log-odds of malignancy, relative to the average training patient "
                   "(positive = toward malignant). Exact for this linear model; the features are correlated, so credit is shared.")
        st.bar_chart(top["contribution"])
        intercept = float(model.named_steps["model"].intercept_[0])
        st.caption(f"Log-odds of the average patient: {intercept:.2f}. Sum of all contributions: {contrib['contribution'].sum():+.2f}.")

# ---- batch ----
with tab_batch:
    st.write("Upload a CSV with one row per patient and these 30 columns (same names as the scikit-learn data set): " + ", ".join(names[:3]) + ", ...")
    upload = st.file_uploader("CSV file", type="csv", key="upload")
    if upload is not None:
        df = pd.read_csv(upload)
        missing = [f for f in names if f not in df.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            probs = model.predict_proba(df[names])[:, 1]
            out = df.assign(probability_malignant=probs, flagged=probs >= threshold)
            st.dataframe(out)
            st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv", "text/csv")

# ---- about ----
with tab_about:
    st.markdown(card)
    st.subheader("Operating points")
    st.dataframe(ops, hide_index=True)
