# uterine-ai

Endometrial (uterine) cancer ML project: histopathology tiles, HistoAtlas slide features, and (later) patient-level fusion.

## Project layout

```
uterine-ai/
├── data/
│   ├── real/Uterus-Cancer/{tumour,non-tumour}/   <- unzip the tile archive here (NOT in git)
│   ├── atlas/                                    <- unzip HistoAtlas files here (slides.csv, features.csv, ...)
│   ├── manifests/                                <- generated tables (patch_index, patient_manifest, ...)
│   └── synthetic/                                <- simulated clinical table (sandbox only, never report its metrics)
├── scripts/                                      <- numbered, re-runnable pipeline steps
│   ├── common.py                                 <- shared paths and constants
│   ├── 01_build_patch_index.py
│   └── 02_build_master_manifest.py
├── notebooks/                                    <- exploration
├── models/                                       <- saved weights (not in git)
├── backend/  frontend/                           <- later
├── requirements.txt
└── .gitignore
```

## One-time setup (Windows, PowerShell)

Open the `uterine-ai` folder in VS Code, then open a terminal (Ctrl + `).

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process Bypass` once in that terminal and retry.
In VS Code press Ctrl+Shift+P, choose "Python: Select Interpreter", and pick the one inside `.venv`.

## Put the data in place

1. Unzip the tile archive into `data/real/`. You should end with `data/real/Uterus-Cancer/tumour/...jpg` and `data/real/Uterus-Cancer/non-tumour/...jpg`.
2. Unzip the HistoAtlas archive into `data/atlas/` so `data/atlas/slides.csv` exists (files directly in that folder, not in a sub-folder).
   (The atlas files are already included in this project, so this step is only needed if you start from scratch.)

## Run the pipeline

```powershell
python scripts/01_build_patch_index.py --quality
python scripts/02_build_master_manifest.py
```

Step 1 takes about a minute with `--quality`. Expected output: 6,334 tiles, 39 patients, 210 blank and 126 blurry non-tumour tiles.
Step 2 expects: 426 patients total, 34 in both the tile set and the atlas, 5 tile patients missing from the atlas.
Each script stops with a plain message if an input is missing.

## Tables produced (data/manifests/)

| File | One row per | Use |
|---|---|---|
| `patch_index.csv` | tile | image loaders, quality filtering |
| `patient_manifest.csv` | patient (426) | master index: tiles, atlas grade, immune subtype, `ready_for_fusion` |
| `atlas_slides_clean.csv` | atlas slide (459) | tabular grade baseline (38 features + cleaned `grade_high`) |
| `manifest_report.json` | run | summary numbers |

## Rules that protect the results

- **Always split by patient**, never by tile. A random tile split inflates AUC from about 0.86 to about 0.98 on color statistics alone.
- Do not use `cluster_id` as a model input; clusters were computed on the same features across the whole cohort.
- `grade_high`: 1 = G3 (including 5 slides labeled "High Grade", an assumption), 0 = G1/G2, empty = missing.
- The synthetic table is for practising the workflow only.

## Memory notes (7 GB RAM machines)

Close browsers before heavy runs. Never load all tiles at once; use a lazy `Dataset`/`DataLoader` with `num_workers=0` on Windows.
Train the image model on a free cloud GPU (Kaggle or Colab); keep everything else local.

## Git

```powershell
git add .
git commit -m "Add project scaffold and master manifest scripts"
```
