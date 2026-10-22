"""Step 2: link tile patients and HistoAtlas slides into one master manifest.

Inputs
    data/manifests/patch_index.csv     (from step 1)
    data/atlas/slides.csv              (HistoAtlas, unzipped)

Outputs (data/manifests/)
    patient_manifest.csv     one row per patient (union of tile + atlas patients)
    atlas_slides_clean.csv   atlas slide table + patient_id + cleaned grade labels
    manifest_report.json     summary numbers for this run

Usage:
    python scripts/02_build_master_manifest.py
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from common import (ATLAS_DIR, GRADE_REMAP, GRADE_TO_HIGH, MANIFEST_DIR,
                    VALID_GRADES, patient_id_from_barcode, site_from_patient)

REQUIRED_ATLAS_COLS = {"slide_id", "grade", "immune_subtype", "cluster_id"}


def first_valid(s: pd.Series):
    s = s.dropna()
    return s.iloc[0] if len(s) else np.nan


def has_conflict(s: pd.Series) -> bool:
    return s.dropna().nunique() > 1


def clean_atlas(slides: pd.DataFrame) -> pd.DataFrame:
    slides = slides.copy()
    slides["patient_id"] = slides["slide_id"].map(patient_id_from_barcode)
    raw = slides["grade"]
    unknown = set(raw.dropna().unique()) - VALID_GRADES - set(GRADE_REMAP)
    if unknown:
        print(f"[warn] unexpected grade values treated as missing: {sorted(unknown)}")
    clean = raw.replace(GRADE_REMAP)
    clean = clean.where(clean.isin(VALID_GRADES))
    slides["grade_clean"] = clean
    slides["grade_was_remapped"] = raw.isin(GRADE_REMAP).astype(int)
    slides["grade_high"] = clean.map(GRADE_TO_HIGH)  # 1 = G3, 0 = G1/G2, NaN = missing
    return slides


def tile_patient_table(patch: pd.DataFrame) -> pd.DataFrame:
    g = patch.groupby("patient")
    t = pd.DataFrame({
        "n_tiles": g.size(),
        "n_tumour_tiles": g["label"].sum(),
        "n_tile_slides": g["slide"].nunique(),
    })
    t["n_nontumour_tiles"] = t["n_tiles"] - t["n_tumour_tiles"]
    t["tile_class_mix"] = np.select(
        [(t.n_tumour_tiles > 0) & (t.n_nontumour_tiles > 0), t.n_tumour_tiles > 0],
        ["both", "tumour_only"], default="non_tumour_only")
    if "flag_blank" in patch.columns:
        t["n_blank_tiles"] = g["flag_blank"].sum()
        t["n_blurry_tiles"] = g["flag_blurry"].sum()
    t.index.name = "patient_id"
    return t


def atlas_patient_table(slides: pd.DataFrame) -> pd.DataFrame:
    g = slides.groupby("patient_id")
    a = pd.DataFrame({
        "n_atlas_slides": g.size(),
        "grade": g["grade_clean"].agg(first_valid),
        "immune_subtype": g["immune_subtype"].agg(first_valid),
        "cluster_id": g["cluster_id"].agg(first_valid),
        "grade_conflict": g["grade_clean"].agg(has_conflict),
        "immune_conflict": g["immune_subtype"].agg(has_conflict),
        "grade_was_remapped": g["grade_was_remapped"].max(),
    })
    a["grade_high"] = a["grade"].map(GRADE_TO_HIGH)
    return a


def main() -> None:
    patch_path = MANIFEST_DIR / "patch_index.csv"
    atlas_path = ATLAS_DIR / "slides.csv"
    if not patch_path.exists():
        sys.exit("Missing data/manifests/patch_index.csv. Run step 1 first.")
    if not atlas_path.exists():
        sys.exit("Missing data/atlas/slides.csv. Unzip the HistoAtlas archive "
                 "into data/atlas/ (files must sit directly in that folder).")

    patch = pd.read_csv(patch_path)
    slides = pd.read_csv(atlas_path)
    missing = REQUIRED_ATLAS_COLS - set(slides.columns)
    if missing:
        sys.exit(f"slides.csv is missing expected columns: {sorted(missing)}")

    slides = clean_atlas(slides)
    tiles = tile_patient_table(patch)
    atlas = atlas_patient_table(slides)

    m = tiles.join(atlas, how="outer")
    assert m.index.is_unique
    m.index.name = "patient_id"
    m = m.reset_index()
    m.insert(1, "source", "TCGA-UCEC")
    m.insert(2, "tss", m["patient_id"].map(site_from_patient))
    m["in_tiles"] = m["n_tiles"].notna().astype(int)
    m["in_atlas"] = m["n_atlas_slides"].notna().astype(int)
    count_cols = [c for c in m.columns if c.startswith("n_")]
    m[count_cols] = m[count_cols].fillna(0).astype(int)
    m["tile_class_mix"] = m["tile_class_mix"].fillna("no_tiles")
    m["ready_for_fusion"] = ((m.in_tiles == 1) & (m.in_atlas == 1)
                             & m["grade_high"].notna()).astype(int)
    m = m.sort_values("patient_id").reset_index(drop=True)

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    m.to_csv(MANIFEST_DIR / "patient_manifest.csv", index=False)
    slides.to_csv(MANIFEST_DIR / "atlas_slides_clean.csv", index=False)

    both = m[(m.in_tiles == 1) & (m.in_atlas == 1)]
    report = {
        "patients_total": int(len(m)),
        "patients_with_tiles": int(m.in_tiles.sum()),
        "patients_in_atlas": int(m.in_atlas.sum()),
        "patients_in_both": int(len(both)),
        "tile_patients_missing_from_atlas": sorted(
            m[(m.in_tiles == 1) & (m.in_atlas == 0)].patient_id),
        "tile_class_mix": m[m.in_tiles == 1].tile_class_mix.value_counts().to_dict(),
        "grade_of_overlap_patients": both.grade.value_counts(dropna=False)
                                         .rename(str).to_dict(),
        "atlas_slides": int(len(slides)),
        "atlas_slides_grade_missing": int(slides.grade_clean.isna().sum()),
        "atlas_slides_high_grade_remapped": int(slides.grade_was_remapped.sum()),
        "atlas_patients_with_conflicting_grade": int(atlas.grade_conflict.sum()),
        "ready_for_fusion": int(m.ready_for_fusion.sum()),
    }
    (MANIFEST_DIR / "manifest_report.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    print(f"\nWrote {MANIFEST_DIR / 'patient_manifest.csv'} ({len(m)} patients)")
    print(f"Wrote {MANIFEST_DIR / 'atlas_slides_clean.csv'} ({len(slides)} slides)")


if __name__ == "__main__":
    main()
