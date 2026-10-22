"""Shared paths, constants and helpers for all scripts.

Everything is relative to the project root, so the project can live anywhere.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

TILES_ROOT = DATA / "real"                 # unzip the tile archive here
TILES_DIR = TILES_ROOT / "Uterus-Cancer"   # -> contains tumour/ and non-tumour/
ATLAS_DIR = DATA / "atlas"                 # unzip the HistoAtlas archive here
MANIFEST_DIR = DATA / "manifests"          # all generated tables go here

CLASS_TO_LABEL = {"non-tumour": 0, "tumour": 1}

# Atlas grade handling: 5 slides carry the stray label "High Grade".
# Assumption (confirm before publishing): it is equivalent to G3.
VALID_GRADES = {"G1", "G2", "G3"}
GRADE_REMAP = {"High Grade": "G3"}
GRADE_TO_HIGH = {"G1": 0, "G2": 0, "G3": 1}

# Tile filename: TCGA-2E-A9G8-01Z-00-DX1_17920_15360.jpg
#   patient = TCGA-2E-A9G8, sample = 01Z, portion = 00, slide type = DX1,
#   then x and y tile coordinates in the slide.
TILE_RE = re.compile(
    r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(\w{3})-(\w{2})-(\w+)_(\d+)_(\d+)\.(jpg|jpeg|png)$",
    re.IGNORECASE,
)


def patient_id_from_barcode(barcode: str) -> str:
    """First 12 characters of any TCGA barcode identify the patient."""
    return str(barcode)[:12]


def site_from_patient(patient_id: str) -> str:
    """Tissue source site code (characters 6-7), e.g. 'TCGA-2E-A9G8' -> '2E'."""
    return patient_id[5:7]
