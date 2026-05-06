"""
Evaluate v5 Stacking Ensemble
==============================
Run AFTER train_hybrid_v5.py completes.
Prints: Accuracy, Precision, Recall, F1, ROC-AUC,
        Confusion Matrix with FP/FN highlight,
        Full threshold sweep table.
"""

import pandas as pd
import numpy as np
import joblib
import warnings
import os
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    precision_score, recall_score
)
warnings.filterwarnings("ignore")

BASELINE = {"Accuracy": 0.757, "F1 (weighted)": 0.760,
            "ROC-AUC": 0.750, "Pathogenic Recall": 0.500}
V3_RESULT = {"Accuracy": 0.642, "F1 (weighted)": 0.676,
             "ROC-AUC": 0.730, "Pathogenic Recall": 0.700}

print("=" * 70)
print("  v5 Stacking Ensemble — Full Evaluation")
print("=" * 70)

# ── Load models ───────────────────────────────────────────────────
print("\n  Loading v5 models...")
xgb_m   = joblib.load("saved_models/v5_xgb.joblib")
lgbm_m  = joblib.load("saved_models/v5_lgbm.joblib")
cat_m   = joblib.load("saved_models/v5_catboost.joblib")
meta    = joblib.load("saved_models/v5_meta_lr.joblib")
thresh  = joblib.load("saved_models/v5_optimal_threshold.joblib")
fcols   = joblib.load("saved_models/v5_feature_cols.joblib")
crates  = joblib.load("saved_models/v5_chrom_pathogenic_rates.joblib")
print(f"  ✅ Models loaded. Threshold = {thresh:.2f}")

# ── Engineer features (must mirror train_hybrid_v5.py) ───────────
print("\n  Loading & engineering features...")
data = pd.read_csv("genetic_datasets/clinvar_encoded.csv")
ref  = data["ref_enc"].astype(int)
alt  = data["alt_enc"].astype(int)

tp = {(0,2),(2,0),(1,3),(3,1)}
data["is_transition"] = [1 if (r,a) in tp else 0 for r,a in zip(ref,alt)]
data["variant_type"]  = np.where(ref==alt,0,np.where(data["is_transition"]==1,1,2))
data["ref_alt_interaction"] = ref*4+alt
data["chrom_norm"] = data["chrom"]/22.0
data["pos_bin"] = pd.qcut(data["pos_norm"],q=20,labels=False,duplicates="drop")
data["is_cpg_context"] = (((ref==1)&(alt==3))|((ref==2)&(alt==0))).astype(int)
mp = {(1,0):0,(1,2):1,(1,3):2,(3,0):3,(3,1):4,(3,2):5,
      (2,3):0,(2,1):1,(2,0):2,(0,3):3,(0,2):4,(0,1):5}
data["mutation_spectrum"] = [mp.get((r,a),-1) for r,a in zip(ref,alt)]
data["base_complexity"] = np.abs(ref-alt).astype(float)
data["chrom_group"] = pd.cut(data["chrom"],bins=[0,7,14,22],labels=[0,1,2]).astype(int)
data["pos_chrom_interact"] = data["pos_norm"]*data["chrom_norm"]
data["is_purine_to_purine"] = (((ref==0)&(alt==2))|((ref==2)&(alt==0))).astype(int)
data["is_pyrimidine_to_pyrimidine"] = (((ref==1)&(alt==3))|((ref==3)&(alt==1))).astype(int)
density = data.groupby(["chrom","pos_bin"]).transform("count")["pos_norm"]
data["variant_density"] = density/density.max()
gr = crates.get("_global",0.2)
data["chrom_pathogenic_rate"] = data["chrom"].map(crates).fillna(gr)
data["gc_content_proxy"] = (ref.isin([1,2])).astype(int)+(alt.isin([1,2])).astype(int)
data["ref_purine_flag"] = ref.isin([0,2]).astype(int)
data["alt_purine_flag"] = alt.isin([0,2]).astype(int)
cm_max = data.groupby("chrom")["pos_norm"].transform("max")
data["chrom_pos_ratio"] = data["pos_norm"]/(cm_max+1e-9)

X = data[fcols].values.astype(np.float32)
y = data["label"].values.astype(int)
print(f"  Dataset: {X.shape[0]:,} × {X.shape[1]} features")

# ── Predictions ───────────────────────────────────────────────────
print("\n  Generating stacked predictions...")
p_x = xgb_m.predict_proba(X)
p_l = lgbm_m.predict_proba(X)
p_c = cat_m.predict_proba(X)
X_stack = np.hstack([p_x, p_l, p_c])
y_proba = meta.predict_proba(X_stack)[:,1]
print(f"  ✅ Done for {len(y):,} samples")

# ── Metrics at optimal threshold ──────────────────────────────────
y_pred = (y_proba >= thresh).astype(int)
cm_opt = confusion_matrix(y, y_pred)
tn, fp, fn, tp_v = cm_opt.ravel()

print("\n" + "="*70)
print(f"  RESULTS AT THRESHOLD = {thresh:.2f}")
print("="*70)
print(f"  Samples:             {len(y):,}  (Benign:{int(np.sum(y==0)):,} / Pathogenic:{int(np.sum(y==1)):,})")
print()
print(f"  Accuracy:            {accuracy_score(y,y_pred):.4f}")
print(f"  Balanced Accuracy:   {balanced_accuracy_score(y,y_pred):.4f}")
print(f"  F1 (weighted):       {f1_score(y,y_pred,average='weighted'):.4f}")
print(f"  F1 (macro):          {f1_score(y,y_pred,average='macro'):.4f}")
print(f"  ROC-AUC:             {roc_auc_score(y,y_proba):.4f}")
print(f"  PR-AUC:              {average_precision_score(y,y_proba):.4f}")
print(f"  Precision (wt):      {precision_score(y,y_pred,average='weighted'):.4f}")
print(f"  Recall (wt):         {recall_score(y,y_pred,average='weighted'):.4f}")
print(f"  Benign    Recall:    {tn/(tn+fp):.4f}")
print(f"  Pathogenic Recall:   {tp_v/(tp_v+fn):.4f}")

print(f"""
  Confusion Matrix:
  {'':22s}  Pred=Benign    Pred=Pathog
  {'True Benign':22s}  {tn:>12,}   {fp:>10,}   ← False Positives
  {'True Pathogenic':22s}  {fn:>12,}   {tp_v:>10,}   ← True Positives

  ⚠️  False Positives (benign→pathogenic): {fp:,}
  ⚠️  False Negatives (pathogenic→benign): {fn:,}
  ✅  True Positives (pathogenic correct):  {tp_v:,}
  ✅  True Negatives (benign correct):      {tn:,}
""")

print("  Classification Report:")
print(classification_report(y, y_pred, target_names=["Benign","Pathogenic"]))

# ── Threshold sweep ───────────────────────────────────────────────
print("="*70)
print("  THRESHOLD SWEEP (0.50 → 0.95, scored by Accuracy)")
print("="*70)
print(f"\n  {'Thresh':>8s}  {'Accuracy':>10s}  {'F1-wt':>8s}  "
      f"{'PathRec':>8s}  {'FP':>10s}  {'FN':>10s}")
print(f"  {'-'*65}")

for t in np.round(np.arange(0.50, 0.96, 0.05), 2):
    pt   = (y_proba >= t).astype(int)
    acc  = accuracy_score(y, pt)
    f1w  = f1_score(y, pt, average="weighted", zero_division=0)
    cmt  = confusion_matrix(y, pt)
    rec1 = cmt[1,1]/cmt[1].sum() if cmt[1].sum()>0 else 0
    fp_t = int(cmt[0,1])
    fn_t = int(cmt[1,0])
    sel  = " ← SELECTED" if abs(t - thresh) < 0.005 else ""
    print(f"  {t:8.2f}  {acc:10.4f}  {f1w:8.4f}  "
          f"{rec1:8.4f}  {fp_t:>10,}  {fn_t:>10,}{sel}")

# ── Comparison table ──────────────────────────────────────────────
print("\n" + "="*70)
print("  COMPARISON: Baseline → v4 → v5")
print("="*70)
v5r = {
    "Accuracy":          accuracy_score(y, y_pred),
    "F1 (weighted)":     f1_score(y, y_pred, average="weighted"),
    "ROC-AUC":           roc_auc_score(y, y_proba),
    "Pathogenic Recall": tp_v/(tp_v+fn),
}
print(f"\n  {'Metric':<26s} {'Baseline':>10s} {'v4':>10s} {'v5':>10s} {'v5 vs Base':>12s}")
print(f"  {'─'*72}")
for m in ["Accuracy","F1 (weighted)","ROC-AUC","Pathogenic Recall"]:
    b, v4, v5 = BASELINE[m], V3_RESULT[m], v5r[m]
    ch = (v5-b)*100; arr = "▲" if ch>0 else "▼"
    hit = " ✅" if (m=="Accuracy" and v5>=0.85) else ""
    print(f"  {m:<26s} {b:>9.4f}  {v4:>9.4f}  {v5:>9.4f}  "
          f"{arr}{abs(ch):>+.2f}%{hit}")
print(f"  {'─'*72}")
print(f"  False Positives        {'N/A':>10s}   433,220  {fp:>10,}")

acc_v5 = v5r["Accuracy"]
print()
if acc_v5 >= 0.85:
    print("  🎯 TARGET REACHED: Accuracy ≥ 85%!")
else:
    print(f"  ⚠️  Accuracy = {acc_v5:.4f}  (gap to 85%: {0.85-acc_v5:.4f})")

# ── ROC Plotting ──────────────────────────────────────────────────
print("\n" + "="*70)
print("  GENERATING ROC CURVES")
print("="*70)

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

plt.figure(figsize=(8, 6))

def plot_and_print_roc(y_true, y_prob, label, color):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    plt.plot(fpr, tpr, color=color, lw=2, label=f"{label} (AUC = {roc_auc:.4f})")
    print(f"  {label:<18s} AUC = {roc_auc:.4f}")

plot_and_print_roc(y, p_x[:,1], "XGBoost", "blue")
plot_and_print_roc(y, p_l[:,1], "LightGBM", "green")
plot_and_print_roc(y, p_c[:,1], "CatBoost", "orange")
plot_and_print_roc(y, y_proba, "Stacking Ensemble", "red")

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label="Random Chance")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC Curves – Hybrid Genomic Variant Classification", fontsize=14)
plt.legend(loc="lower right", fontsize=11)
plt.grid(True, linestyle=":", linewidth=0.5)

plt.tight_layout()
os.makedirs("graphs", exist_ok=True)
plt.savefig("graphs/roc_all_models.png", dpi=300)
print("  ✅ ROC curves saved as graphs/roc_all_models.png\n")

print("\n" + "="*70)
print("  Evaluation complete!")
print("="*70)
