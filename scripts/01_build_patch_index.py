"""Step 1: scan the tile folders and write data/manifests/patch_index.csv

One row per tile image, parsed from the filename (patient, slide, coordinates).
Memory-safe: images are opened one at a time and never kept.

Usage (from the project root):
    python scripts/01_build_patch_index.py              # filenames only, fast
    python scripts/01_build_patch_index.py --quality    # also flag blank/blurry tiles
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from common import (CLASS_TO_LABEL, MANIFEST_DIR, TILE_RE, TILES_DIR,
                    TILES_ROOT, site_from_patient)


def scan_tiles() -> tuple[pd.DataFrame, list[str]]:
    rows, bad = [], []
    for cls_dir in sorted(p for p in TILES_DIR.iterdir() if p.is_dir()):
        cls = cls_dir.name
        if cls not in CLASS_TO_LABEL:
            print(f"[warn] skipping unexpected folder: {cls}")
            continue
        for f in sorted(cls_dir.iterdir()):
            if not f.is_file():
                continue
            m = TILE_RE.match(f.name)
            if not m:
                bad.append(str(f.relative_to(TILES_ROOT)))
                continue
            patient, sample, portion, dx, x, y = m.group(1, 2, 3, 4, 5, 6)
            rows.append({
                "file": f.name,
                "rel_path": f.relative_to(TILES_ROOT).as_posix(),
                "cls": cls,
                "label": CLASS_TO_LABEL[cls],
                "patient": patient,
                "slide": f"{patient}-{sample}-{portion}-{dx}",
                "tss": site_from_patient(patient),
                "x": int(x),
                "y": int(y),
                "size_kb": round(f.stat().st_size / 1024, 1),
            })
    return pd.DataFrame(rows), bad


def tile_quality(path) -> tuple[float, float]:
    """(fraction of near-white pixels, variance of the Laplacian = sharpness)."""
    with Image.open(path) as im:
        gray = np.asarray(im.convert("RGB"), dtype=np.float32).mean(axis=2)
    return float((gray > 220).mean()), float(ndimage.laplace(gray).var())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", action="store_true",
                    help="compute blank/blurry flags (about a minute for 6k tiles)")
    args = ap.parse_args()

    if not TILES_DIR.exists():
        sys.exit(f"Tile folder not found: {TILES_DIR}\n"
                 "Unzip the tile archive into data/real/ so that "
                 "data/real/Uterus-Cancer/tumour/ exists.")

    df, bad = scan_tiles()
    if bad:
        print(f"[warn] {len(bad)} files did not match the expected name pattern, "
              f"e.g. {bad[:3]}")
    if df.empty:
        sys.exit("No tiles found.")

    if args.quality:
        white, lap = [], []
        for i, rel in enumerate(df["rel_path"], 1):
            w, l = tile_quality(TILES_ROOT / rel)
            white.append(w)
            lap.append(l)
            if i % 1000 == 0:
                print(f"  quality: {i}/{len(df)}")
        df["white_frac"] = np.round(white, 4)
        df["lap_var"] = np.round(lap, 2)
        df["flag_blank"] = (df["white_frac"] > 0.8).astype(int)
        df["flag_blurry"] = (df["lap_var"] < df["lap_var"].quantile(0.02)).astype(int)

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out = MANIFEST_DIR / "patch_index.csv"
    df.to_csv(out, index=False)

    print(f"\nWrote {out}  ({len(df)} tiles)")
    print("Tiles per class:", df["cls"].value_counts().to_dict())
    print("Patients:", df["patient"].nunique(), "| slides:", df["slide"].nunique())
    if args.quality:
        print("Blank tiles per class:", df.groupby("cls")["flag_blank"].sum().to_dict())
        print("Blurry tiles per class:", df.groupby("cls")["flag_blurry"].sum().to_dict())


if __name__ == "__main__":
    main()
