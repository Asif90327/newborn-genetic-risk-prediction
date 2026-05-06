"""Quick evaluation of the trained v2 stacking ensemble on the full dataset."""
import pandas as pd
import numpy as np
import joblib
from pytorch_tabnet.tab_model import TabNetClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score
)
import warnings
warnings.filterwarnings('ignore')

# Load all models
tabnet = TabNetClassifier()
tabnet.load_model("saved_models/tabnet_model.zip")
xgb_base = joblib.load("saved_models/xgb_base_model.joblib")
lgbm = joblib.load("saved_models/lgbm_model.joblib")
catb = joblib.load("saved_models/catboost_model.joblib")
meta_xgb = joblib.load("saved_models/xgb_model.joblib")
threshold = joblib.load("saved_models/optimal_threshold.joblib")
chrom_rates = joblib.load("saved_models/chrom_pathogenic_rates.joblib")

# Load & engineer features
data = pd.read_csv("genetic_datasets/clinvar_encoded.csv")
ref = data['ref_enc'].astype(int)
alt = data['alt_enc'].astype(int)
tp = {(0, 2), (2, 0), (1, 3), (3, 1)}
mp = {(1,0):0,(1,2):1,(1,3):2,(3,0):3,(3,1):4,(3,2):5,
      (2,3):0,(2,1):1,(2,0):2,(0,3):3,(0,2):4,(0,1):5}

data['is_transition'] = [1 if (r, a) in tp else 0 for r, a in zip(ref, alt)]
data['variant_type'] = np.where(ref == alt, 0, np.where(data['is_transition'] == 1, 1, 2))
data['ref_alt_interaction'] = ref * 4 + alt
data['chrom_norm'] = data['chrom'] / 22.0
data['pos_bin'] = pd.qcut(data['pos_norm'], q=20, labels=False, duplicates='drop')
data['is_cpg_context'] = (((ref == 1) & (alt == 3)) | ((ref == 2) & (alt == 0))).astype(int)
data['mutation_spectrum'] = [mp.get((r, a), -1) for r, a in zip(ref, alt)]
data['base_complexity'] = np.abs(ref - alt).astype(float)
data['chrom_group'] = pd.cut(data['chrom'], bins=[0, 7, 14, 22], labels=[0, 1, 2]).astype(int)
data['pos_chrom_interact'] = data['pos_norm'] * data['chrom_norm']
data['is_purine_to_purine'] = (((ref == 0) & (alt == 2)) | ((ref == 2) & (alt == 0))).astype(int)
data['is_pyrimidine_to_pyrimidine'] = (((ref == 1) & (alt == 3)) | ((ref == 3) & (alt == 1))).astype(int)
density = data.groupby(['chrom', 'pos_bin']).transform('count')['pos_norm']
data['variant_density'] = density / density.max()
global_rate = chrom_rates.get('_global', 0.2)
data['chrom_pathogenic_rate'] = data['chrom'].map(chrom_rates).fillna(global_rate)

fcols = ['chrom', 'pos_norm', 'ref_enc', 'alt_enc', 'is_transition',
         'variant_type', 'ref_alt_interaction', 'chrom_norm', 'pos_bin',
         'is_cpg_context', 'mutation_spectrum', 'base_complexity',
         'chrom_group', 'pos_chrom_interact',
         'is_purine_to_purine', 'is_pyrimidine_to_pyrimidine',
         'variant_density', 'chrom_pathogenic_rate']
X = data[fcols].values.astype(np.float32)
y = data['label'].values

# 4-model stacking prediction
print("Predicting on full dataset (4-model stacking)...")
tn_proba   = tabnet.predict_proba(X)
xgb_proba  = xgb_base.predict_proba(X)
lgbm_proba = lgbm.predict_proba(X)
cat_proba  = catb.predict_proba(X)

X_stack = np.hstack([X, tn_proba, xgb_proba, lgbm_proba, cat_proba])
proba = meta_xgb.predict_proba(X_stack)[:, 1]
preds = (proba >= threshold).astype(int)

# Metrics
print("\n" + "=" * 60)
print("  FULL DATASET EVALUATION ({:,} samples)".format(len(y)))
print("=" * 60)
print("  Threshold:         {:.2f}".format(threshold))
print("  Accuracy:          {:.4f}".format(accuracy_score(y, preds)))
print("  Balanced Accuracy: {:.4f}".format(balanced_accuracy_score(y, preds)))
print("  F1 Score:          {:.4f}".format(f1_score(y, preds, average='weighted')))
print("  ROC-AUC:           {:.4f}".format(roc_auc_score(y, proba)))
print("  Precision:         {:.4f}".format(precision_score(y, preds, average='weighted')))
print("  Recall:            {:.4f}".format(recall_score(y, preds, average='weighted')))

cm = confusion_matrix(y, preds)
print("\n  Confusion Matrix:")
print("                     Predicted 0    Predicted 1")
print("  Benign (0)         {:>10,}    {:>10,}".format(cm[0, 0], cm[0, 1]))
print("  Pathogenic (1)     {:>10,}    {:>10,}".format(cm[1, 0], cm[1, 1]))

print("\n  Benign Recall:     {:.4f}".format(cm[0, 0] / cm[0].sum()))
print("  Pathogenic Recall: {:.4f}".format(cm[1, 1] / cm[1].sum()))

print("\n  Classification Report:")
print(classification_report(y, preds, target_names=['Benign', 'Pathogenic']))
