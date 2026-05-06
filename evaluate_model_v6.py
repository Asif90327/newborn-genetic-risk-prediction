"""
Evaluate v6 Stacking Ensemble
==============================
Evaluates the enhanced models saved by train_hybrid_v6_ablation.py
and generates a combined ROC curve for all Base + Meta models.
"""

import pandas as pd
import numpy as np
import joblib
import warnings
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")

# ── Load v6 models ──────────────────────────────────────────────────
xgb_m   = joblib.load("saved_models/v6_xgb.joblib")
lgbm_m  = joblib.load("saved_models/v6_lgbm.joblib")
cat_m   = joblib.load("saved_models/v6_catboost.joblib")
meta    = joblib.load("saved_models/v6_meta.joblib")
thresh  = joblib.load("saved_models/optimal_threshold.joblib")


# ── Engineer features (Must mirror v6) ─────────────────────────────

df = pd.read_csv("genetic_datasets/clinvar_encoded.csv")

BIO_COLS = [
    "CADD_score", "PhyloP", "PhastCons",
    "is_intronic", "is_exonic", "is_coding", "is_regulatory",
    "has_known_disease"
]
BASELINE_COLS = [
    "chrom", "pos_norm", "ref_enc", "alt_enc",
    "is_transition", "variant_type", "ref_alt_interaction",
    "chrom_norm", "pos_bin",
    "is_cpg_context", "mutation_spectrum", "base_complexity",
    "chrom_group", "pos_chrom_interact",
    "is_purine_to_purine", "is_pyrimidine_to_pyrimidine",
    "variant_density", "chrom_pathogenic_rate",
    "gc_content_proxy", "ref_purine_flag", "alt_purine_flag", "chrom_pos_ratio"
]
ENHANCED_COLS = BASELINE_COLS + BIO_COLS

def engineer_features(df):
    df = df.copy()
    ref = df["ref_enc"].astype(int)
    alt = df["alt_enc"].astype(int)

    tp = {(0, 2), (2, 0), (1, 3), (3, 1)}
    df["is_transition"] = [1 if (r, a) in tp else 0 for r, a in zip(ref, alt)]
    df["variant_type"]  = np.where(ref == alt, 0,
                          np.where(df["is_transition"] == 1, 1, 2))
    df["ref_alt_interaction"] = ref * 4 + alt
    df["chrom_norm"]    = df["chrom"] / 22.0
    df["pos_bin"]       = pd.qcut(df["pos_norm"], q=20,
                                  labels=False, duplicates="drop")

    df["is_cpg_context"] = (
        ((ref == 1) & (alt == 3)) | ((ref == 2) & (alt == 0))
    ).astype(int)

    _mp = {(1,0):0,(1,2):1,(1,3):2,(3,0):3,(3,1):4,(3,2):5,
           (2,3):0,(2,1):1,(2,0):2,(0,3):3,(0,2):4,(0,1):5}
    df["mutation_spectrum"] = [_mp.get((r,a), -1) for r,a in zip(ref, alt)]
    df["base_complexity"]   = np.abs(ref - alt).astype(float)
    df["chrom_group"]       = pd.cut(df["chrom"], bins=[0,7,14,22],
                                     labels=[0,1,2]).astype(int)
    df["pos_chrom_interact"]        = df["pos_norm"] * df["chrom_norm"]
    df["is_purine_to_purine"]       = (((ref==0)&(alt==2)) | ((ref==2)&(alt==0))).astype(int)
    df["is_pyrimidine_to_pyrimidine"] = (((ref==1)&(alt==3)) | ((ref==3)&(alt==1))).astype(int)

    density = df.groupby(["chrom","pos_bin"]).transform("count")["pos_norm"]
    df["variant_density"] = density / density.max()

    chrom_rates = df.groupby("chrom")["label"].mean().to_dict()
    df["chrom_pathogenic_rate"] = df["chrom"].map(chrom_rates).fillna(0.2)

    df["gc_content_proxy"] = (ref.isin([1,2])).astype(int) + (alt.isin([1,2])).astype(int)
    df["ref_purine_flag"]  = ref.isin([0,2]).astype(int)
    df["alt_purine_flag"]  = alt.isin([0,2]).astype(int)
    chrom_max = df.groupby("chrom")["pos_norm"].transform("max")
    df["chrom_pos_ratio"]  = df["pos_norm"] / (chrom_max + 1e-9)

    return df

df = engineer_features(df)
df.fillna(0, inplace=True)
drop_cols = ["is_nonsense", "is_missense", "is_synonymous"]
df = df.drop(columns=[c for c in drop_cols if c in df.columns])

X = df[ENHANCED_COLS].values.astype(np.float32)
y = df["label"].values.astype(int)
# ── Predictions ───────────────────────────────────────────────────
p_x = xgb_m.predict_proba(X)
p_l = lgbm_m.predict_proba(X)
p_c = cat_m.predict_proba(X)
X_stack = np.hstack([p_x, p_l, p_c])

y_proba = meta.predict_proba(X_stack)[:, 1]



# ── Final Metrics ─────────────────────────────────────────────────
y_pred = (y_proba >= thresh).astype(int)

print("\n" + "="*70)
print("  v6 STACKING ENSEMBLE METRICS")
print("="*70)
print(f"  Features:  {X.shape[1]}")
print(f"  Accuracy:  {accuracy_score(y, y_pred):.4f}")
print(f"  Precision: {precision_score(y, y_pred):.4f}")
print(f"  Recall:    {recall_score(y, y_pred):.4f}")
print(f"  F1-Score:  {f1_score(y, y_pred):.4f}")
print(f"  ROC-AUC:   {roc_auc_score(y, y_proba):.4f}")
print("="*70)
