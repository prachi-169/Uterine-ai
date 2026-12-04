"""Step 1: scan the tile folders and write data/manifests/patch_index.csv

One row per tile image, parsed from the filename (patient, slide, coordinates).
Memory-safe: images are opened one at a time and never kept.

Usage (from the project root):
    python scripts/01_build_patch_index.py                         # filenames only, fast
    python scripts/01_build_patch_index.py --quality               # also flag blank/blurry/corrupt tiles
    python scripts/01_build_patch_index.py --quality --workers 4   # parallel quality pass
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from common import (CLASS_TO_LABEL, MANIFEST_DIR, TILE_RE, TILES_DIR,
                    TILES_ROOT, site_from_patient)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def is_tile_file(f) -> bool:
    """Skip directories, hidden files (.DS_Store, ._foo) and non-image files."""
    return (f.is_file()
            and not f.name.startswith(".")
            and f.suffix.lower() in IMAGE_SUFFIXES)


def scan_tiles() -> tuple[pd.DataFrame, list[str]]:
    rows, bad = [], []
    for cls_dir in sorted(p for p in TILES_DIR.iterdir() if p.is_dir()):
        cls = cls_dir.name
        if cls not in CLASS_TO_LABEL:
            print(f"[warn] skipping unexpected folder: {cls}")
            continue
        for f in sorted(cls_dir.iterdir()):
            if not is_tile_file(f):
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


def tile_quality(rel_path: str) -> tuple[float, float]:
    """(fraction of near-white pixels, variance of the Laplacian = sharpness).

    Returns (nan, nan) if the image is corrupt or truncated.
    """
    try:
        with Image.open(TILES_ROOT / rel_path) as im:
            gray = np.asarray(im.convert("RGB"), dtype=np.float32).mean(axis=2)
    except Exception:
        return float("nan"), float("nan")
    return float((gray > 220).mean()), float(ndimage.laplace(gray).var())


def add_quality_columns(df: pd.DataFrame, workers: int) -> pd.DataFrame:
    paths = df["rel_path"].tolist()
    results = []

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, res in enumerate(ex.map(tile_quality, paths, chunksize=64), 1):
                results.append(res)
                if i % 1000 == 0:
                    print(f"  quality: {i}/{len(paths)}")
    else:
        for i, rel in enumerate(paths, 1):
            results.append(tile_quality(rel))
            if i % 1000 == 0:
                print(f"  quality: {i}/{len(paths)}")

    white, lap = zip(*results)
    df["white_frac"] = np.round(white, 4)
    df["lap_var"] = np.round(lap, 2)

    df["flag_corrupt"] = df["white_frac"].isna().astype(int)
    df["flag_blank"] = (df["white_frac"] > 0.8).astype(int)

    # Blurry = bottom 2% of sharpness among tiles that are readable and not blank,
    # so blank tiles (near-zero Laplacian variance) don't fill the quantile.
    usable = (df["flag_corrupt"] == 0) & (df["flag_blank"] == 0)
    thr = df.loc[usable, "lap_var"].quantile(0.02)
    df["flag_blurry"] = ((df["lap_var"] < thr) & usable).astype(int)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", action="store_true",
                    help="compute blank/blurry/corrupt flags (about a minute for 6k tiles)")
    ap.add_argument("--workers", type=int, default=1,
                    help="processes for the quality pass (default 1 = serial)")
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
        df = add_quality_columns(df, args.workers)

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out = MANIFEST_DIR / "patch_index.csv"
    df.to_csv(out, index=False)

    print(f"\nWrote {out}  ({len(df)} tiles)")
    print("Tiles per class:", df["cls"].value_counts().to_dict())
    print("Patients:", df["patient"].nunique(), "| slides:", df["slide"].nunique())
    if args.quality:
        for flag in ("flag_corrupt", "flag_blank", "flag_blurry"):
            print(f"{flag} per class:", df.groupby("cls")[flag].sum().to_dict())


if __name__ == "__main__":
    # Guard is required for ProcessPoolExecutor on Windows/macOS (spawn).
    main()