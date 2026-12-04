"""Streamlit research demo for the uterine-ai project.

Reads only the small tables in data/manifests/, so it deploys without the tiles.
Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

MANIFESTS = Path(__file__).parent / "data" / "manifests"
SAMPLE_TILES = Path(__file__).parent / "data" / "sample_tiles"

st.set_page_config(page_title="Uterine-AI research demo", layout="wide")


@st.cache_data
def load_csv(name: str):
    p = MANIFESTS / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_json(name: str):
    p = MANIFESTS / name
    return json.loads(p.read_text()) if p.exists() else None


def pick(df, names):
    lower = {c.lower(): c for c in df.columns}
    return next((lower[n] for n in names if n in lower), None)


st.title("Endometrial cancer: histopathology and HistoAtlas features")
st.warning("Research demo only. Not a diagnostic tool. Small cohort (TCGA-UCEC); "
           "all metrics are from patient-grouped cross-validation and are preliminary.")

patients = load_csv("patient_manifest.csv")
slides = load_csv("atlas_slides_clean.csv")
tiles = load_csv("patch_index.csv")
report = load_json("manifest_report.json")
metrics = load_json("tabular_metrics.json")
oof = load_csv("tabular_oof.csv")

tab_cohort, tab_model, tab_slides, tab_tiles = st.tabs(
    ["Cohort", "Grade model", "Slide explorer", "Tiles"])

with tab_cohort:
    if report:
        c = st.columns(4)
        c[0].metric("Patients (any source)", report.get("patients_total"))
        c[1].metric("With tiles", report.get("patients_with_tiles"))
        c[2].metric("In atlas", report.get("patients_in_atlas"))
        c[3].metric("In both (fusion-ready)", report.get("ready_for_fusion"))
        st.caption("Tiles exist for only 39 patients; the atlas covers 421. "
                   "The 34 overlapping patients are the only ones usable for fusion.")
    if patients is not None:
        st.subheader("Patient manifest")
        for col_names, title in ((["grade", "atlas_grade"], "Grade"),
                                 (["immune_subtype", "atlas_immune_subtype", "immune"], "Immune subtype")):
            col = pick(patients, col_names)
            if col:
                st.write(f"**{title}**")
                st.bar_chart(patients[col].fillna("missing").value_counts())
        st.dataframe(patients, width="stretch", height=300)
    else:
        st.info("patient_manifest.csv not found. Run scripts/02_build_master_manifest.py.")

with tab_model:
    if metrics:
        st.write(f"Task: high grade (G3) vs G1/G2 from {metrics['n_features']} slide features. "
                 f"{metrics['n_slides']} labelled slides, {metrics['n_patients']} patients, "
                 f"G3 share {metrics['g3_share']:.0%}.")
        st.caption(f"Validation: {metrics['cv']}.")
        rows = [{"model": k, **v} for k, v in metrics["models"].items()]
        st.dataframe(pd.DataFrame(rows), width="stretch")
        st.success(f"Selected model: {metrics['best_model']}")
        if oof is not None:
            from sklearn.metrics import roc_curve
            fpr, tpr, _ = roc_curve(oof["grade_high"], oof["oof_prob_g3"])
            st.write("**Out-of-fold ROC curve**")
            st.line_chart(pd.DataFrame({"false positive rate": fpr, "true positive rate": tpr}),
                          x="false positive rate", y="true positive rate")
    else:
        st.info("tabular_metrics.json not found. Run scripts/03_train_tabular.py.")

with tab_slides:
    if oof is not None:
        sel = st.selectbox("Slide", oof["slide"].tolist())
        row = oof[oof["slide"] == sel].iloc[0]
        a, b, c = st.columns(3)
        a.metric("Patient", row["patient"])
        b.metric("Recorded grade", "G3 (high)" if row["grade_high"] == 1 else "G1/G2")
        c.metric("Predicted P(G3), held-out", f"{row['oof_prob_g3']:.2f}")
        st.caption("Prediction comes from a model that never saw this patient during training.")
        if slides is not None:
            scol = pick(slides, ["slide", "slide_id", "slide_name", "slide_barcode", "filename"])
            if scol:
                st.dataframe(slides[slides[scol].astype(str) == str(sel)].T.astype(str), width="stretch")
    else:
        st.info("Run scripts/03_train_tabular.py to enable the slide explorer.")

with tab_tiles:
    if tiles is not None:
        st.write(f"{len(tiles):,} tiles from {tiles['patient'].nunique()} patients.")
        st.bar_chart(tiles["cls"].value_counts())
        flags = [f for f in ("flag_corrupt", "flag_blank", "flag_blurry") if f in tiles.columns]
        if flags:
            st.write("**Quality flags per class**")
            st.dataframe(tiles.groupby("cls")[flags].sum())
    else:
        st.info("patch_index.csv not found. Run scripts/01_build_patch_index.py.")
    imgs = sorted(SAMPLE_TILES.glob("*.jpg"))[:12] if SAMPLE_TILES.exists() else []
    if imgs:
        st.write("**Sample tiles**")
        cols = st.columns(4)
        for i, p in enumerate(imgs):
            cols[i % 4].image(str(p), caption=p.stem[:24])