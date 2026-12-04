"""Step 3: tabular grade model (G3 vs G1/G2) on HistoAtlas slide features.

Patient-grouped cross-validation only (no patient ever appears in both train
and test). Writes:
    data/manifests/tabular_metrics.json   summary numbers
    data/manifests/tabular_oof.csv        out-of-fold probability per slide
    models/tabular_grade.joblib           final model fit on all labelled slides

Usage (from the project root):
    python scripts/03_train_tabular.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "data" / "manifests"
MODEL_DIR = ROOT / "models"

PATIENT_CANDIDATES = ["patient", "patient_id", "case_id", "bcr_patient_barcode"]
SLIDE_CANDIDATES = ["slide", "slide_id", "slide_name", "slide_barcode", "filename"]
# Columns that must never be model inputs (labels, ids, cluster ids computed on the cohort).
EXCLUDE_RE = re.compile(r"grade|cluster|patient|slide|case|barcode|label|^unnamed|(^|_)id$",
                        re.IGNORECASE)
N_SPLITS, SEEDS = 5, (0, 1, 2)


def first_present(df: pd.DataFrame, names: list[str]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n in lower:
            return lower[n]
    return None


def models() -> dict:
    return {
        "logreg": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                   class_weight="balanced", n_jobs=1, random_state=0)),
    }


def main() -> None:
    path = MANIFEST_DIR / "atlas_slides_clean.csv"
    if not path.exists():
        sys.exit(f"Missing {path}. Run scripts/02_build_master_manifest.py first.")
    df = pd.read_csv(path)
    if "grade_high" not in df.columns:
        sys.exit(f"'grade_high' column not found. Columns: {list(df.columns)}")

    slide_col = first_present(df, SLIDE_CANDIDATES)
    patient_col = first_present(df, PATIENT_CANDIDATES)
    if patient_col is None:
        if slide_col is None:
            sys.exit("Need a patient or slide column to group by patient. "
                     f"Columns: {list(df.columns)}")
        # TCGA slide barcodes start with the 12-character patient barcode.
        df["patient"] = df[slide_col].astype(str).str[:12]
        patient_col = "patient"
        print("[info] patient column derived from first 12 chars of", slide_col)
    if slide_col is None:
        df["slide"] = df.index.astype(str)
        slide_col = "slide"

    df = df.dropna(subset=["grade_high"]).reset_index(drop=True)
    y = df["grade_high"].astype(int).to_numpy()
    groups = df[patient_col].astype(str).to_numpy()

    feats = [c for c in df.columns
             if pd.api.types.is_numeric_dtype(df[c]) and not EXCLUDE_RE.search(c)
             and df[c].notna().any() and df[c].nunique(dropna=True) > 1]
    if not feats:
        sys.exit("No usable numeric feature columns found.")
    X = df[feats]
    print(f"{len(df)} labelled slides | {len(set(groups))} patients | "
          f"{len(feats)} features | G3 share {y.mean():.2f}")

    results, oof_all = {}, {}
    for name, model in models().items():
        fold_auc, oof_runs = [], []
        for seed in SEEDS:
            oof = np.full(len(df), np.nan)
            cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            for tr, te in cv.split(X, y, groups):
                model.fit(X.iloc[tr], y[tr])
                oof[te] = model.predict_proba(X.iloc[te])[:, 1]
                if len(set(y[te])) == 2:
                    fold_auc.append(roc_auc_score(y[te], oof[te]))
            oof_runs.append(oof)
        oof_mean = np.mean(oof_runs, axis=0)
        # Patient-level: average slide probabilities per patient.
        pt = (pd.DataFrame({"g": groups, "y": y, "p": oof_mean})
              .groupby("g").agg(y=("y", "max"), p=("p", "mean")))
        results[name] = {
            "slide_auc_pooled_oof": round(float(roc_auc_score(y, oof_mean)), 3),
            "patient_auc_oof": round(float(roc_auc_score(pt["y"], pt["p"])), 3),
            "fold_auc_mean": round(float(np.mean(fold_auc)), 3),
            "fold_auc_sd": round(float(np.std(fold_auc)), 3),
            "n_folds_scored": len(fold_auc),
        }
        oof_all[name] = oof_mean
        print(name, results[name])

    best = max(results, key=lambda k: results[k]["patient_auc_oof"])
    final = models()[best].fit(X, y)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": final, "features": feats, "name": best},
                MODEL_DIR / "tabular_grade.joblib")

    out = df[[slide_col, patient_col, "grade_high"]].copy()
    out.columns = ["slide", "patient", "grade_high"]
    out["oof_prob_g3"] = np.round(oof_all[best], 4)
    out.to_csv(MANIFEST_DIR / "tabular_oof.csv", index=False)

    summary = {"best_model": best, "n_slides": int(len(df)),
               "n_patients": int(len(set(groups))), "n_features": len(feats),
               "g3_share": round(float(y.mean()), 3), "cv": f"{N_SPLITS}-fold x {len(SEEDS)} repeats, grouped by patient",
               "models": results, "features": feats}
    (MANIFEST_DIR / "tabular_metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nBest: {best}. Wrote tabular_metrics.json, tabular_oof.csv, models/tabular_grade.joblib")


if __name__ == "__main__":
    main()