"""
uterine-ai | Task 1: Synthetic clinical dataset V1.1
V1.1 changes: (1) menopause-aware thickness threshold in risk engine and generator,
(2) one weak extra factor: nulliparity (+1). Other noise features left untouched.
Generates 50,000 patients, then validates: class balance, missing values,
distributions, correlations, and a stratified train/val/test split.

Run from project root:  python notebooks/01_generate_and_validate.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
N = 50_000
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "synthetic"
REP = OUT / "reports"
REP.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)


def generate(n: int = N) -> tuple[pd.DataFrame, pd.DataFrame]:
    # ---------------- Age (bracketed, uniform inside bracket) ----------------
    brackets = [(20, 40), (41, 50), (51, 65), (66, 85)]
    probs = [0.25, 0.20, 0.35, 0.20]
    b = rng.choice(len(brackets), size=n, p=probs)
    lo = np.array([brackets[i][0] for i in b])
    hi = np.array([brackets[i][1] for i in b])
    age = rng.integers(lo, hi + 1)

    # ---------------- BMI (30 / 40 / 30 split) ----------------
    cat = rng.choice(3, size=n, p=[0.30, 0.40, 0.30])  # 0 normal, 1 over, 2 obese
    bmi = np.empty(n)
    m0, m1, m2 = cat == 0, cat == 1, cat == 2
    bmi[m0] = np.clip(rng.normal(22.0, 1.6, m0.sum()), 18.0, 24.9)
    bmi[m1] = rng.uniform(25.0, 29.9, m1.sum())
    bmi[m2] = np.clip(30.0 + rng.gamma(2.0, 2.6, m2.sum()), 30.0, 45.0)
    bmi = bmi.round(1)
    obese = bmi > 30

    # ---------------- Menopause (derived) ----------------
    meno = (age >= 50).astype(int)

    # ---------------- Diabetes: rises with age and BMI ----------------
    logit = -3.2 + 0.035 * (age - 20) + 0.07 * np.maximum(bmi - 22, 0)
    p_dm = expit(logit)
    diabetes = rng.binomial(1, p_dm)

    # ---------------- Hypertension: age-dependent (+BMI, +diabetes) ----------------
    p_htn = np.where(age > 55, 0.45, np.where(age > 40, 0.22, 0.07))
    p_htn = p_htn + 0.08 * obese + 0.08 * diabetes
    hypertension = rng.binomial(1, np.clip(p_htn, 0, 0.85))

    # ---------------- Low-prevalence exposures ----------------
    hormone_therapy = rng.binomial(1, np.where(meno == 1, 0.11, 0.03))
    smoking = rng.binomial(1, np.where(age < 65, 0.13, 0.08))
    family_history = rng.binomial(1, 0.12, n)

    # ---------------- Physical activity: lower with higher BMI ----------------
    act_p = np.array([[0.25, 0.45, 0.30],
                      [0.35, 0.45, 0.20],
                      [0.50, 0.38, 0.12]])
    physical_activity = np.array([rng.choice(3, p=act_p[c]) for c in cat])

    # ---------------- Pregnancy count: grows with age ----------------
    lam = np.minimum(0.8 + 0.04 * (age - 20), 2.6)
    pregnancy_count = np.clip(rng.poisson(lam), 0, 8)

    # ---------------- Abnormal bleeding ----------------
    p_bleed = 0.05 + 0.10 * (age > 50) + 0.03 * obese + 0.03 * hypertension + 0.04 * hormone_therapy
    abnormal_bleeding = rng.binomial(1, np.clip(p_bleed, 0, 0.6))

    # ---------------- Latent pre-risk -> drives CA125 / thickness ----------------
    # The label depends on CA125 and thickness, so they can't be generated FROM the
    # label. Instead they're driven by a proxy of underlying risk (age, bleeding,
    # BMI, family hx ...) plus noise. Hidden in the final CSV.
    z_ca = (-3.0 + 0.80 * abnormal_bleeding + 0.03 * (age - 50) + 0.40 * family_history
            + 0.30 * obese + 0.20 * diabetes + 0.30 * (meno == 0))  # pre-meno benign elevations
    ca125_elev = rng.binomial(1, expit(z_ca)).astype(bool)
    ca_norm = np.clip(rng.lognormal(np.log(12), 0.5, n), 5, 35)
    ca_high = np.clip(36 + rng.lognormal(3.3, 0.9, n), 36, 200)
    ca125 = np.where(ca125_elev, ca_high, ca_norm).round(1)

    z_th = (-3.2 + 1.10 * abnormal_bleeding + 0.02 * (age - 50) + 0.40 * obese
            + 0.60 * hormone_therapy + 0.30 * family_history + 0.20 * diabetes)
    thick_flag = rng.binomial(1, expit(z_th)).astype(bool)
    base = np.where(meno == 1,
                    rng.normal(3.6, 0.9, n),    # post-menopausal: thin (atrophic)
                    rng.normal(7.5, 2.5, n))    # pre-menopausal: cycle dependent
    base = base + 0.04 * np.maximum(bmi - 25, 0) + 0.8 * hormone_therapy
    thickened = np.where(meno == 1,
                         5.5 + rng.gamma(2.0, 2.0, n),    # post-meno abnormal: >5 mm
                         12.0 + rng.gamma(2.0, 2.6, n))   # pre-meno abnormal: >12 mm
    endo = np.clip(np.where(thick_flag, thickened, base), 2.0, 30.0).round(1)

    # ---------------- Hidden risk engine (exactly as specified) ----------------
    risk = (3 * (age > 50) + 2 * (bmi > 30) + 2 * diabetes + 1 * hypertension
            + 4 * abnormal_bleeding + 2 * family_history + 3 * (ca125 > 35)
            + 3 * np.where(meno == 1, endo > 5, endo > 12)   # menopause-aware (V1.1)
            + 1 * (pregnancy_count == 0)                     # weak factor: nulliparity (V1.1)
            + 2 * meno)
    prob = 1.0 / (1.0 + np.exp(-(risk - 10)))
    tumor = rng.binomial(1, prob)

    df = pd.DataFrame({
        "patient_id": [f"PAT_{i:06d}" for i in range(1, n + 1)],
        "image_id": [f"IMG_{i:06d}" for i in range(1, n + 1)],
        "age": age, "bmi": bmi, "diabetes": diabetes, "hypertension": hypertension,
        "abnormal_bleeding": abnormal_bleeding, "family_history": family_history,
        "ca125": ca125, "endometrial_thickness": endo, "hormone_therapy": hormone_therapy,
        "smoking": smoking, "physical_activity": physical_activity,
        "pregnancy_count": pregnancy_count, "menopausal_status": meno, "tumor": tumor,
    })
    audit = pd.DataFrame({"patient_id": df.patient_id, "risk_score": risk,
                          "true_probability": prob})
    return df, audit


def validate(df: pd.DataFrame, audit: pd.DataFrame) -> dict:
    rep = {}
    # 1. Class balance
    vc = df.tumor.value_counts().sort_index()
    rep["class_balance"] = {"normal": int(vc[0]), "tumor": int(vc[1]),
                            "tumor_rate": round(float(df.tumor.mean()), 4)}
    # 2. Missing values / integrity
    rep["missing_total"] = int(df.isna().sum().sum())
    rep["duplicate_patient_ids"] = int(df.patient_id.duplicated().sum())
    rep["range_violations"] = {
        "age": int((~df.age.between(20, 85)).sum()),
        "bmi": int((~df.bmi.between(18, 45)).sum()),
        "ca125": int((~df.ca125.between(5, 200)).sum()),
        "endometrial_thickness": int((~df.endometrial_thickness.between(2, 30)).sum()),
        "pregnancy_count": int((~df.pregnancy_count.between(0, 8)).sum()),
    }
    # Marginals vs. spec
    rep["age_brackets"] = pd.cut(df.age, [19, 40, 50, 65, 85]).value_counts(normalize=True).sort_index().round(3).astype(float).rename(str).to_dict()
    rep["bmi_groups"] = pd.cut(df.bmi, [0, 24.95, 29.95, 100], labels=["normal", "overweight", "obese"]).value_counts(normalize=True).round(3).astype(float).rename(str).to_dict()
    rep["prevalence"] = {c: round(float(df[c].mean()), 3) for c in
                         ["diabetes", "hypertension", "abnormal_bleeding", "family_history",
                          "hormone_therapy", "smoking", "menopausal_status"]}
    rep["ca125_elevated_rate"] = round(float((df.ca125 > 35).mean()), 3)
    rep["thickness_groups"] = pd.cut(df.endometrial_thickness, [0, 4.95, 12, 100], labels=["<5", "5-12", ">12"]).value_counts(normalize=True).round(3).astype(float).rename(str).to_dict()
    th_bins = pd.cut(df.endometrial_thickness, [0, 5, 12, 30])
    rep["tumor_rate_by_thickness_bin"] = df.groupby(th_bins, observed=True).tumor.mean().round(3).astype(float).rename(str).to_dict()
    rep["tumor_rate_by_meno_x_thickness"] = {f"meno={m}|{k}": round(float(v), 3) for (m, k), v in
        df.groupby(["menopausal_status", th_bins], observed=True).tumor.mean().items()}
    rep["nulliparity_rate"] = round(float((df.pregnancy_count == 0).mean()), 3)
    sub = df[(df.age > 50) & (df.bmi > 30)]
    rep["diabetes_rate_age>50_bmi>30"] = round(float(sub.diabetes.mean()), 3)
    rep["hypertension_rate_age>55"] = round(float(df[df.age > 55].hypertension.mean()), 3)
    # Fake-pattern guards
    feats = [c for c in df.columns if c not in ("patient_id", "image_id", "tumor")]
    rep["univariate_auc"] = {f: round(float(roc_auc_score(df.tumor, df[f])), 3) for f in feats}
    rep["oracle_auc_ceiling"] = round(float(roc_auc_score(df.tumor, audit.true_probability)), 4)
    rep["oracle_in_target_band_0.94_0.97"] = bool(0.94 <= rep["oracle_auc_ceiling"] <= 0.97)
    rep["tumor_rate_by_risk_score"] = (audit.assign(t=df.tumor).groupby("risk_score").t
                                       .agg(["mean", "count"]).round(3).to_dict("index"))
    return rep


def make_plots(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")
    # Distributions
    fig, ax = plt.subplots(3, 5, figsize=(22, 11))
    ax = ax.ravel()
    for i, c in enumerate(["age", "bmi", "ca125", "endometrial_thickness", "pregnancy_count"]):
        sns.histplot(data=df, x=c, hue="tumor", bins=40, stat="density", common_norm=False,
                     element="step", ax=ax[i])
        ax[i].set_title(c)
    cats = ["diabetes", "hypertension", "abnormal_bleeding", "family_history", "hormone_therapy",
            "smoking", "physical_activity", "menopausal_status", "tumor"]
    for j, c in enumerate(cats):
        sns.countplot(data=df, x=c, ax=ax[5 + j], color="#4C78A8")
        ax[5 + j].set_title(c)
    ax[14].axis("off")
    plt.tight_layout(); plt.savefig(REP / "feature_distributions.png", dpi=110); plt.close()
    # Correlation
    num = df.drop(columns=["patient_id", "image_id"])
    plt.figure(figsize=(12, 10))
    sns.heatmap(num.corr(method="spearman"), annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                vmin=-1, vmax=1, square=True, cbar_kws={"shrink": .7})
    plt.title("Spearman correlation"); plt.tight_layout()
    plt.savefig(REP / "correlation_heatmap.png", dpi=110); plt.close()
    # Tumor rate by feature
    fig, ax = plt.subplots(2, 3, figsize=(17, 9)); ax = ax.ravel()
    df.groupby(pd.cut(df.age, [19, 40, 50, 65, 85]), observed=True).tumor.mean().plot.bar(ax=ax[0], title="Tumor rate by age")
    df.groupby(pd.cut(df.bmi, [17, 25, 30, 45]), observed=True).tumor.mean().plot.bar(ax=ax[1], title="Tumor rate by BMI")
    df.groupby(pd.cut(df.ca125, [0, 35, 70, 200]), observed=True).tumor.mean().plot.bar(ax=ax[2], title="Tumor rate by CA125")
    df.groupby(pd.cut(df.endometrial_thickness, [0, 5, 12, 30]), observed=True).tumor.mean().plot.bar(ax=ax[3], title="Tumor rate by thickness (mm)")
    df.groupby("abnormal_bleeding").tumor.mean().plot.bar(ax=ax[4], title="Tumor rate by bleeding")
    df.groupby("family_history").tumor.mean().plot.bar(ax=ax[5], title="Tumor rate by family history")
    for a in ax: a.set_ylabel("P(tumor)"); a.tick_params(axis="x", rotation=0)
    plt.tight_layout(); plt.savefig(REP / "tumor_rate_by_feature.png", dpi=110); plt.close()
    # Thickness stratified by menopausal status (V1.1 check)
    th = pd.cut(df.endometrial_thickness, [0, 5, 12, 30])
    piv = df.groupby([th, "menopausal_status"], observed=True).tumor.mean().unstack()
    piv.columns = ["pre-menopausal", "post-menopausal"]
    ax2 = piv.plot.bar(figsize=(8, 5), title="Tumor rate by thickness, stratified by menopausal status")
    ax2.set_ylabel("P(tumor)"); ax2.set_xlabel("endometrial thickness (mm)"); plt.xticks(rotation=0)
    plt.tight_layout(); plt.savefig(REP / "thickness_by_menopause.png", dpi=110); plt.close()


def split(df: pd.DataFrame) -> dict:
    train, temp = train_test_split(df, test_size=0.30, stratify=df.tumor, random_state=SEED)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp.tumor, random_state=SEED)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(OUT / f"{name}.csv", index=False)
    return {k: {"rows": len(v), "tumor_rate": round(float(v.tumor.mean()), 4)}
            for k, v in [("train", train), ("val", val), ("test", test)]}


if __name__ == "__main__":
    df, audit = generate()
    df.to_csv(OUT / "patients.csv", index=False)
    audit.to_csv(OUT / "audit_hidden_risk.csv", index=False)  # NEVER use as model input
    rep = validate(df, audit)
    make_plots(df)
    rep["split"] = split(df)
    meta = {
        "version": "V1.1", "seed": SEED, "n_patients": N, "columns": list(df.columns),
        "target": "tumor", "id_columns": ["patient_id", "image_id"],
        "changelog": "V1.1: menopause-aware thickness (>5mm post-meno, >12mm pre-meno); +1 risk for nulliparity; "
                     "post-meno baseline thickness thinned (3.6+-0.9 mm). Smoking/activity/hormone/pregnancy otherwise noise.",
        "notes": "Synthetic data. Labels from a hidden additive risk engine -> sigmoid(risk-10) -> Bernoulli. "
                 "audit_hidden_risk.csv holds the true score/probability for audit only.",
        "validation": rep,
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))
