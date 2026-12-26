"""Local research demonstration of the locked primary Fusion-A model."""

import calendar
from importlib import import_module
import json
from pathlib import Path
import sys
from threading import Lock

import altair as alt
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
import streamlit as st
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
tab = import_module("03_train_tabular")
multimodal = import_module("04_train_multimodal")
scrub = import_module("02_leakage_scrub").scrub
MODEL = "primary_Fusion-A.joblib"
NOTICE = "Research Prototype Only — Not for Clinical Decision Making"
CODES_SOURCE = "https://www.cpsc.gov/s3fs-public/JANUARY-2025-NEISS-CPSC-only-Coding-Manual-Rev-1_0.pdf"

BODY_PARTS = {87: "Not stated", 37: "Ankle", 94: "Ear", 32: "Elbow", 77: "Eye", 76: "Face",
              92: "Finger", 83: "Foot", 82: "Hand", 75: "Head", 35: "Knee", 33: "Lower arm",
              36: "Lower leg", 79: "Lower trunk", 88: "Mouth", 89: "Neck", 38: "Pubic region",
              30: "Shoulder", 93: "Toe", 80: "Upper arm", 81: "Upper leg", 31: "Upper trunk", 34: "Wrist",
              0: "Internal", 84: "25–50% of body", 85: "All parts of body"}
DIAGNOSES = {71: "Other or not stated", **tab.ingest.DIAGNOSIS_LABELS,
             50: "Amputation", 65: "Anoxia", 42: "Aspirated foreign object", 72: "Avulsion",
             49: "Chemical burn", 46: "Electrical burn", 73: "Radiation burn", 48: "Scald burn",
             51: "Thermal burn", 47: "Burn, unspecified", 54: "Crushing", 60: "Dental injury",
             74: "Dermatitis or conjunctivitis", 67: "Electric shock", 56: "Foreign body", 58: "Hematoma",
             66: "Hemorrhage", 41: "Ingested foreign object", 61: "Nerve damage", 68: "Poisoning",
             63: "Puncture", 69: "Submersion"}
MONTHS = {month: calendar.month_name[month] for month in range(1, 13)}
FEATURE_NAMES = {"Sex": "Recorded sex", "Sport": "Sport", "Body_Part": "Primary body part",
                 "Diagnosis": "Primary diagnosis", "Location": "Injury location", "Month": "Treatment month",
                 "Age_Years": "Age", "embedding": "ClinicalBERT embedding"}

EXAMPLE = {"age": 26.0, "sex": 1, "sport": "Snow skiing", "body_part": 35, "diagnosis": 64,
           "location": 9, "month": 1,
           "narrative": "26-year-old fell during a ski turn and twisted the left knee. DX: knee sprain."}


def load_locked_model():
    run = tab.RUN
    evaluation = json.loads((run / "g2_evaluation_manifest.json").read_text(encoding="utf-8"))
    if not evaluation["race_exclusion"]["primary_excludes_race"]:
        raise ValueError("The current lock does not describe the primary assessment model")
    signed = evaluation["pre_external_lock_sha256"]
    for name in (MODEL, "multimodal_manifest.json"):
        if tab.ingest.sha256(run / name) != signed[name]:
            raise ValueError(f"Model lock mismatch for {name}")
    manifest = json.loads((run / "multimodal_manifest.json").read_text(encoding="utf-8"))
    meta = next(model for model in manifest["models"] if model["file"] == MODEL)
    if (evaluation["selected_fusion"] != "Fusion-A" or meta["profile"] != "primary" or
            meta["modality"] != "fusion_a" or manifest["max_tokens"] != multimodal.MAX_TOKENS):
        raise ValueError("Incompatible Fusion-A manifest")
    checkpoint = manifest["checkpoint"]
    if checkpoint["model"] != multimodal.MODEL_ID or checkpoint["revision"] != multimodal.REVISION:
        raise ValueError("Unexpected ClinicalBERT revision")
    checkpoint_path = run / "Bio_ClinicalBERT"
    for name, checksum in checkpoint["sha256"].items():
        if tab.ingest.sha256(checkpoint_path / name) != checksum:
            raise ValueError(f"Model lock mismatch for ClinicalBERT/{name}")
    if set(meta["features"]) & tab.FORBIDDEN:
        raise ValueError("Prohibited input in the primary model")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    encoder = multimodal.ClinicalBert(checkpoint_path, torch.device("cpu"), 1)
    pipeline = joblib.load(run / MODEL)
    return pipeline, encoder, meta, Lock()


@st.cache_resource(show_spinner=False)
def resources():
    return load_locked_model()


def score_visit(bundle, predictors, narrative):
    cleaned, rules, redacted, _ = scrub(narrative)
    if not cleaned:
        raise ValueError("Enter a nonempty injury description after disposition and care wording is removed.")
    pipeline, encoder, meta, lock = bundle
    with lock:
        embedding, _, _, truncated = encoder.encode([cleaned])
        inputs, _ = tab.design_frame(pd.DataFrame([predictors]), "primary", "fusion_a", embedding)
        if list(inputs.columns) != meta["features"] or set(inputs.columns) & tab.FORBIDDEN:
            raise ValueError("The input columns do not match the locked feature manifest.")
        preprocess = pipeline.named_steps["preprocess"]
        matrix = preprocess.transform(inputs)
        booster = pipeline.named_steps["model"].booster_
        probability_raw = booster.predict(matrix, num_threads=2)
        margin_shap = booster.predict(matrix, pred_contrib=True, num_threads=2)[0]
    calibration = meta["platt"]
    risk = float(tab.calibrated(probability_raw, calibration)[0])
    threshold = float(meta["threshold"])
    values = margin_shap[:-1] * calibration["slope"]
    base = float(margin_shap[-1] * calibration["slope"] + calibration["intercept"])
    np.testing.assert_allclose(expit(base + values.sum()), risk, atol=1e-8)

    contributions = {label: 0.0 for key, label in FEATURE_NAMES.items() if key == "embedding" or key in inputs.columns}
    for name, value in zip(preprocess.get_feature_names_out(), values, strict=True):
        if name.startswith("clinical_bert__"):
            field = "embedding"
        elif name.startswith("numeric__"):
            field = "Age_Years"
        else:
            field = next(field for field in predictors if name.startswith(f"category__{field}_"))
        contributions[FEATURE_NAMES[field]] += float(value)
    category_encoder = preprocess.named_transformers_["category"]
    unseen = [FEATURE_NAMES[key] for key, accepted in zip(category_encoder.feature_names_in_, category_encoder.categories_, strict=True)
              if inputs[key].iat[0] not in accepted]
    return {"risk": risk, "threshold": threshold, "higher": risk >= threshold, "base_log_odds": base,
            "contributions": contributions, "cleaned": cleaned, "redacted": redacted,
            "rules": rules.split("|") if rules else [], "truncated": bool(truncated), "unseen": unseen}


def coded(label, values, *, key, default=None, help_text=None):
    return st.selectbox(label, list(values), index=list(values).index(default) if default is not None else None,
                        format_func=values.__getitem__, key=key, help=help_text, placeholder="Select an option")


def feature_chart(values):
    frame = pd.DataFrame(values.items(), columns=["Feature", "Contribution"])
    frame["Magnitude"] = frame.Contribution.abs()
    frame["Direction"] = np.where(frame.Contribution >= 0, "Raises score", "Lowers score")
    order = frame.sort_values("Magnitude", ascending=False).Feature.to_list()
    return alt.Chart(frame).mark_bar(cornerRadius=2, size=15).encode(
        x=alt.X("Contribution:Q", title="Contribution to calibrated log-odds", axis=alt.Axis(tickCount=7, labelFontSize=11)),
        y=alt.Y("Feature:N", title=None, sort=order,
                axis=alt.Axis(labelLimit=220, labelOverlap=False, labelFontSize=12, ticks=False)),
        color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises score", "Lowers score"], range=["#9A4933", "#195C70"]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=["Feature", alt.Tooltip("Contribution:Q", format="+.3f")],
    ).properties(height=alt.Step(27)).configure_view(strokeWidth=0)


def load_example():
    st.session_state.update(EXAMPLE)


def main():
    st.set_page_config(page_title="Winter sports disposition risk", layout="wide")
    st.html("""
    <style>
      .block-container {max-width: 1130px; padding-top: 4.5rem; padding-bottom: 3rem;}
      .prototype-notice {background:#fff1e8;color:#862f21;border:1px solid #e8b3a6;border-left:6px solid #a44531;
        padding:0.85rem 1rem;border-radius:8px;font-size:1.03rem;font-weight:700;margin-bottom:1.25rem;}
      .st-key-risk_form [data-testid="stForm"] {border-color:#ccdadd;}
    </style>
    """ f'<div class="prototype-notice" role="note">{NOTICE}</div>')
    st.title("Winter sports disposition risk")
    st.markdown("**NEISS research calculator** · Explore the locked model for winter-sport injury visits during ED assessment.")
    st.caption("The study outcome combines hospital transfer, admission, observation, and fatality recorded for the index visit.")
    try:
        bundle = resources()
    except (ValueError, KeyError, OSError, RuntimeError, StopIteration) as error:
        st.error(f"The locked model could not be loaded. {error}")
        return
    st.button("Load a synthetic example", on_click=load_example, key="example")
    with st.form("risk_form", enter_to_submit=False):
        details, note = st.columns([1.22, 1], gap="large")
        with details:
            st.subheader("Visit details")
            a, b = st.columns(2)
            with a:
                sport = coded("Sport", {name: name for name in tab.ingest.PRODUCTS.values()}, key="sport")
                age = st.number_input("Age (years)", min_value=0.0, max_value=115.0, value=None, step=.1,
                                      format="%.1f", key="age", placeholder="Unknown")
                sex = coded("Recorded sex", tab.ingest.SEX_LABELS, default=0, key="sex")
                month = coded("Treatment month", MONTHS, key="month", help_text="Only the month is used by the model.")
            with b:
                body = coded("Primary body part", BODY_PARTS, default=87, key="body_part")
                diagnosis = coded("Primary diagnosis", DIAGNOSES, default=71, key="diagnosis",
                                   help_text="Use the NEISS category available at ED assessment.")
                location = coded("Injury location", tab.ingest.LOCATION_LABELS, default=0, key="location")
        with note:
            st.subheader("Injury narrative")
            narrative = st.text_area("English-language case summary", key="narrative", height=174, max_chars=400,
                                     placeholder="Injury mechanism, symptoms, and findings during ED assessment.")
            st.caption("Use synthetic or de-identified text. The study’s rules remove recognized dispositions and care cues before scoring.")
            st.markdown(f"[NEISS coding reference]({CODES_SOURCE})")
        submitted = st.form_submit_button("Estimate research risk", type="primary")
    if not submitted:
        return
    if not narrative.strip() or sport is None or month is None:
        st.error("Select a sport and treatment month, then enter an injury narrative.")
        return
    if not scrub(narrative)[0]:
        st.error("Enter an injury description that remains after disposition and care wording is removed.")
        return
    predictors = {"Age_Years": age, "Sex": sex, "Sport": sport, "Body_Part": body,
                  "Diagnosis": diagnosis, "Location": location, "Month": month}
    try:
        with st.spinner("Scoring with the locked Fusion-A model…"):
            result = score_visit(bundle, predictors, narrative)
    except (ValueError, KeyError, OSError, RuntimeError, StopIteration) as error:
        st.error(f"The locked model could not score this input. {error}")
        return

    st.subheader("Estimated non-routine disposition risk")
    probability, stratum = st.columns([1, 2])
    probability.metric("Calibrated probability", f"{result['risk']:.2%}")
    stratum.metric("Research risk stratum", "Higher" if result["higher"] else "Lower")
    st.caption(f"Higher stratum begins at {result['threshold']:.2%}, the Youden threshold locked on the development set.")
    if result["unseen"]:
        st.warning(f"Categories unseen during development were encoded by the frozen pipeline ({', '.join(result['unseen'])}).")
    if result["truncated"]:
        st.warning(f"Scoring used the first {multimodal.MAX_TOKENS} WordPiece tokens, including special tokens.")
    st.subheader("Local feature contributions")
    st.altair_chart(feature_chart(result["contributions"]), width="stretch")
    st.caption(f"Grouped TreeSHAP values explain change from the calibrated baseline log-odds ({result['base_log_odds']:.3f}).")
    with st.expander("Inspect the narrative used for scoring"):
        st.caption("Recognized cues were removed." if result["redacted"] else "No disposition or care cues matched the rules.")
        if result["rules"]:
            st.caption("Matched rules · " + ", ".join(rule.replace("_", " ") for rule in result["rules"]))
        st.text(result["cleaned"])


if __name__ == "__main__":
    main()
