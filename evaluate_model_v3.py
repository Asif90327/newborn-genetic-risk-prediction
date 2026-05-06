"""
Evaluate v3 Stacking Ensemble (XGBoost + LightGBM + CatBoost → Logistic Regression)
=====================================================================================
Run AFTER train_hybrid_v3.py has completed.

Reports:
  - All metrics: Accuracy, Balanced Acc, F1-weighted, F1-macro,
                 ROC-AUC, PR-AUC, Precision, Recall
  - Per-class metrics with classification report
  - Confusion matrix with recall per class
  - Threshold sweep: shows full precision/recall trade-off
  - Baseline vs v3 comparison table
"""

import pandas as pd
import numpy as np
import joblib
import warnings
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    precision_score, recall_score, precision_recall_curve
)
warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────
# Baseline for comparison
# ──────────────────────────────────────────────────────────────
BASELINE = {
    "Accuracy":           0.757,
    "F1 (weighted)":      0.760,
    "ROC-AUC":            0.750,
    "Pathogenic Recall":  0.500,
}

# ──────────────────────────────────────────────────────────────
# 1. Load Models
# ──────────────────────────────────────────────────────────────
print("=" * 70)
print("  v3 Stacking Ensemble — Full Evaluation")
print("=" * 70)
print("\n  Loading v3 models...")

xgb_model  = joblib.load("saved_models/v3_xgb.joblib")
lgbm_model = joblib.load("saved_models/v3_lgbm.joblib")
cat_model  = joblib.load("saved_models/v3_catboost.joblib")
meta_lr    = joblib.load("saved_models/v3_meta_lr.joblib")
scaler     = joblib.load("saved_models/v3_scaler.joblib")
threshold  = joblib.load("saved_models/v3_optimal_threshold.joblib")
feature_cols      = joblib.load("saved_models/v3_feature_cols.joblib")
chrom_rates       = joblib.load("saved_models/v3_chrom_pathogenic_rates.joblib")

print(f"  ✅ All models loaded. Threshold = {threshold:.2f}")

# ──────────────────────────────────────────────────────────────
# 2. Load & Engineer Features (mirrors train_hybrid_v3.py)
# ──────────────────────────────────────────────────────────────
print("\n  Loading dataset and engineering features...")
data = pd.read_csv("genetic_datasets/clinvar_encoded.csv")
ref = data["ref_enc"].astype(int)
alt = data["alt_enc"].astype(int)

# Transition / Transversion
tp = {(0, 2), (2, 0), (1, 3), (3, 1)}
data["is_transition"] = [1 if (r, a) in tp else 0 for r, a in zip(ref, alt)]
data["variant_type"] = np.where(ref == alt, 0,
                       np.where(data["is_transition"] == 1, 1, 2))

# Base-pair features
data["ref_alt_interaction"] = ref * 4 + alt
data["chrom_norm"] = data["chrom"] / 22.0
data["pos_bin"] = pd.qcut(data["pos_norm"], q=20, labels=False, duplicates="drop")
data["is_cpg_context"] = (
    ((ref == 1) & (alt == 3)) | ((ref == 2) & (alt == 0))
).astype(int)

mp = {(1,0):0,(1,2):1,(1,3):2,(3,0):3,(3,1):4,(3,2):5,
      (2,3):0,(2,1):1,(2,0):2,(0,3):3,(0,2):4,(0,1):5}
data["mutation_spectrum"] = [mp.get((r, a), -1) for r, a in zip(ref, alt)]
data["base_complexity"] = np.abs(ref - alt).astype(float)
data["chrom_group"] = pd.cut(data["chrom"], bins=[0, 7, 14, 22],
                              labels=[0, 1, 2]).astype(int)
data["pos_chrom_interact"] = data["pos_norm"] * data["chrom_norm"]
data["is_purine_to_purine"] = (
    ((ref == 0) & (alt == 2)) | ((ref == 2) & (alt == 0))
).astype(int)
data["is_pyrimidine_to_pyrimidine"] = (
    ((ref == 1) & (alt == 3)) | ((ref == 3) & (alt == 1))
).astype(int)

density = data.groupby(["chrom", "pos_bin"]).transform("count")["pos_norm"]
data["variant_density"] = density / density.max()

global_rate = chrom_rates.get("_global", 0.2)
data["chrom_pathogenic_rate"] = data["chrom"].map(chrom_rates).fillna(global_rate)

# New v3 features
data["gc_content_proxy"] = (ref.isin([1, 2])).astype(int) + (alt.isin([1, 2])).astype(int)
data["ref_purine_flag"]  = ref.isin([0, 2]).astype(int)
data["alt_purine_flag"]  = alt.isin([0, 2]).astype(int)
chrom_max_pos = data.groupby("chrom")["pos_norm"].transform("max")
data["chrom_pos_ratio"] = data["pos_norm"] / (chrom_max_pos + 1e-9)

X = data[feature_cols].values.astype(np.float32)
y = data["label"].values.astype(int)
print(f"  Dataset: {X.shape[0]:,} samples × {X.shape[1]} features")

# ──────────────────────────────────────────────────────────────
# 3. Generate Predictions
# ──────────────────────────────────────────────────────────────
print("\n  Generating stacked predictions (3 models)...")
xgb_p  = xgb_model.predict_proba(X)
lgbm_p = lgbm_model.predict_proba(X)
cat_p  = cat_model.predict_proba(X)

X_stack = np.hstack([xgb_p, lgbm_p, cat_p])
X_stack_scaled = scaler.transform(X_stack)
y_proba = meta_lr.predict_proba(X_stack_scaled)[:, 1]

print(f"  ✅ Predictions done for {len(y):,} samples")

# ──────────────────────────────────────────────────────────────
# 4. Evaluate at Optimal Threshold
# ──────────────────────────────────────────────────────────────
y_pred = (y_proba >= threshold).astype(int)
cm = confusion_matrix(y, y_pred)
rec0 = cm[0, 0] / cm[0].sum()
rec1 = cm[1, 1] / cm[1].sum()

print("\n" + "=" * 70)
print(f"  EVALUATION RESULTS (threshold = {threshold:.2f})")
print("=" * 70)
print(f"  Dataset size:       {len(y):,} samples")
print(f"  Benign:             {int(np.sum(y==0)):,}")
print(f"  Pathogenic:         {int(np.sum(y==1)):,}")
print()
print(f"  Accuracy:           {accuracy_score(y, y_pred):.4f}")
print(f"  Balanced Accuracy:  {balanced_accuracy_score(y, y_pred):.4f}")
print(f"  F1 (weighted):      {f1_score(y, y_pred, average='weighted'):.4f}")
print(f"  F1 (macro):         {f1_score(y, y_pred, average='macro'):.4f}")
print(f"  ROC-AUC:            {roc_auc_score(y, y_proba):.4f}")
print(f"  PR-AUC:             {average_precision_score(y, y_proba):.4f}")
print(f"  Precision (wt):     {precision_score(y, y_pred, average='weighted'):.4f}")
print(f"  Recall (wt):        {recall_score(y, y_pred, average='weighted'):.4f}")

print(f"\n  ── Confusion Matrix ──")
print(f"  {'':20s}  Predicted 0      Predicted 1")
print(f"  {'Actual 0 (Benign)':20s}  {cm[0,0]:>12,}   {cm[0,1]:>12,}")
print(f"  {'Actual 1 (Pathog)':20s}  {cm[1,0]:>12,}   {cm[1,1]:>12,}")

print(f"\n  Benign Recall:      {rec0:.4f}  ({cm[0,0]:,}/{cm[0].sum():,} correct)")
print(f"  Pathogenic Recall:  {rec1:.4f}  ({cm[1,1]:,}/{cm[1].sum():,} correct)")

print(f"\n  Classification Report:")
print(classification_report(y, y_pred, target_names=["Benign", "Pathogenic"]))

# ──────────────────────────────────────────────────────────────
# 5. Threshold Sweep Summary
# ──────────────────────────────────────────────────────────────
print("=" * 70)
print("  Threshold Sweep (0.20 → 0.80)")
print("=" * 70)
print(f"\n  {'Thresh':>8s}  {'Acc':>8s}  {'F1-wt':>8s}  {'F1-mac':>8s}  "
      f"{'RecP':>8s}  {'PrecP':>8s}")
print(f"  {'-' * 60}")

for t in np.round(np.arange(0.20, 0.81, 0.05), 2):
    p_t   = (y_proba >= t).astype(int)
    acc_t = accuracy_score(y, p_t)
    f1w_t = f1_score(y, p_t, average="weighted")
    f1m_t = f1_score(y, p_t, average="macro")
    cm_t  = confusion_matrix(y, p_t)
    rec1t = cm_t[1, 1] / cm_t[1].sum() if cm_t[1].sum() > 0 else 0
    pre1t = cm_t[1, 1] / cm_t[:, 1].sum() if cm_t[:, 1].sum() > 0 else 0
    marker = " ← SELECTED" if abs(t - threshold) < 0.005 else ""
    print(f"  {t:8.2f}  {acc_t:8.4f}  {f1w_t:8.4f}  {f1m_t:8.4f}  "
          f"{rec1t:8.4f}  {pre1t:8.4f}{marker}")

# ──────────────────────────────────────────────────────────────
# 6. Baseline vs v3 Comparison Table
# ──────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("  BASELINE vs v3 COMPARISON")
print("=" * 70)
print(f"\n  {'Metric':<26s} {'Baseline':>10s} {'v3':>10s} {'Change':>10s}")
print(f"  {'─'*58}")

v3_results = {
    "Accuracy":           accuracy_score(y, y_pred),
    "F1 (weighted)":      f1_score(y, y_pred, average="weighted"),
    "ROC-AUC":            roc_auc_score(y, y_proba),
    "Pathogenic Recall":  rec1,
}

for metric, base_val in BASELINE.items():
    v3_val = v3_results[metric]
    change = (v3_val - base_val) * 100
    arrow  = "▲" if change > 0 else "▼"
    target_hit = " ✅" if v3_val >= 0.85 and metric == "Accuracy" else \
                 " ✅" if v3_val >= 0.70 and metric == "Pathogenic Recall" else ""
    print(f"  {metric:<26s} {base_val:>9.4f}  {v3_val:>9.4f}  "
          f"{arrow}{abs(change):>+.2f}%{target_hit}")

print(f"  {'─'*58}")
print()

if v3_results["Accuracy"] >= 0.85:
    print("  🎯 TARGET REACHED: Accuracy ≥ 85%!")
else:
    gap = 0.85 - v3_results["Accuracy"]
    print(f"  ⚠️  Accuracy gap to 85% target: {gap:.2%}")

if v3_results["Pathogenic Recall"] >= 0.70:
    print("  🎯 TARGET REACHED: Pathogenic Recall ≥ 70%!")
else:
    gap = 0.70 - v3_results["Pathogenic Recall"]
    print(f"  ⚠️  Pathogenic Recall gap to 70%: {gap:.2%}")

print("\n" + "=" * 70)
print("  Evaluation complete!")
print("=" * 70)
