"""
Inference Script for Improved Stacking Ensemble v2
====================================================
TabNet + XGBoost + LightGBM + CatBoost → Meta-XGBoost

Matches the training pipeline (train_hybrid_v2.py):
  - Same 18-feature engineering
  - 4-model stacking: features + 4×predict_proba → Meta-XGBoost
  - Optimal F1-based probability threshold
"""

import pandas as pd
import numpy as np
import joblib
import os
from pytorch_tabnet.tab_model import TabNetClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import warnings

warnings.filterwarnings('ignore')

print("=" * 60)
print("  Stacking Ensemble v2 — Prediction")
print("=" * 60)

# ============================================================
# Load Saved Models & Config
# ============================================================
print("\n  Loading saved models...")

tabnet_model = TabNetClassifier()
tabnet_model.load_model("saved_models/tabnet_model.zip")
print("  ✅ TabNet model loaded")

xgb_base = joblib.load("saved_models/xgb_base_model.joblib")
print("  ✅ XGBoost base model loaded")

lgbm_model = joblib.load("saved_models/lgbm_model.joblib")
print("  ✅ LightGBM model loaded")

catboost_model = joblib.load("saved_models/catboost_model.joblib")
print("  ✅ CatBoost model loaded")

meta_xgb = joblib.load("saved_models/xgb_model.joblib")
print("  ✅ Meta-XGBoost (meta-learner) loaded")

label_mapping = joblib.load("saved_models/label_mapping.joblib")
reverse_mapping = {idx: label for label, idx in label_mapping.items()}
print("  ✅ Label mapping loaded")

if os.path.exists("saved_models/optimal_threshold.joblib"):
    optimal_threshold = joblib.load("saved_models/optimal_threshold.joblib")
    print(f"  ✅ Optimal threshold: {optimal_threshold:.2f}")
else:
    optimal_threshold = 0.5
    print("  ⚠️  No saved threshold, using 0.5")

if os.path.exists("saved_models/feature_cols.joblib"):
    feature_cols = joblib.load("saved_models/feature_cols.joblib")
    print(f"  ✅ Feature columns ({len(feature_cols)}): loaded")
else:
    feature_cols = [
        'chrom', 'pos_norm', 'ref_enc', 'alt_enc',
        'is_transition', 'variant_type', 'ref_alt_interaction',
        'chrom_norm', 'pos_bin',
        'is_cpg_context', 'mutation_spectrum', 'base_complexity',
        'chrom_group', 'pos_chrom_interact',
        'is_purine_to_purine', 'is_pyrimidine_to_pyrimidine',
        'variant_density', 'chrom_pathogenic_rate'
    ]
    print(f"  ⚠️  Using default feature columns")

if os.path.exists("saved_models/chrom_pathogenic_rates.joblib"):
    chrom_rates = joblib.load("saved_models/chrom_pathogenic_rates.joblib")
    print("  ✅ Chromosome pathogenic rates loaded")
else:
    chrom_rates = {'_global': 0.2}
    print("  ⚠️  Using default chromosome rates")


# ============================================================
# Feature Engineering (must match training exactly)
# ============================================================
TRANSITION_PAIRS = {(0, 2), (2, 0), (1, 3), (3, 1)}

MUTATION_PAIRS = {
    (1, 0): 0, (1, 2): 1, (1, 3): 2,
    (3, 0): 3, (3, 1): 4, (3, 2): 5,
    (2, 3): 0, (2, 1): 1, (2, 0): 2,
    (0, 3): 3, (0, 2): 4, (0, 1): 5,
}


def engineer_features_row(chrom, pos_norm, ref_enc, alt_enc):
    """
    Engineer 18 features for raw input(s). Accepts scalars or arrays.
    Returns np.float32 array of shape (n_samples, 18).
    """
    chrom    = np.atleast_1d(np.asarray(chrom, dtype=np.float32))
    pos_norm = np.atleast_1d(np.asarray(pos_norm, dtype=np.float32))
    ref_enc  = np.atleast_1d(np.asarray(ref_enc, dtype=np.float32))
    alt_enc  = np.atleast_1d(np.asarray(alt_enc, dtype=np.float32))

    # Feature 5: is_transition
    is_transition = np.array([
        1.0 if (int(r), int(a)) in TRANSITION_PAIRS else 0.0
        for r, a in zip(ref_enc, alt_enc)
    ], dtype=np.float32)

    # Feature 6: variant_type
    variant_type = np.where(
        ref_enc == alt_enc, 0.0,
        np.where(is_transition == 1.0, 1.0, 2.0)
    ).astype(np.float32)

    # Feature 7: ref_alt_interaction
    ref_alt_interaction = (ref_enc * 4 + alt_enc).astype(np.float32)

    # Feature 8: chrom_norm
    chrom_norm = (chrom / 22.0).astype(np.float32)

    # Feature 9: pos_bin (default mid-bin for single predictions)
    pos_bin = np.full_like(chrom, 10.0, dtype=np.float32)

    # Feature 10: is_cpg_context
    is_cpg = (
        ((ref_enc == 1) & (alt_enc == 3)) |
        ((ref_enc == 2) & (alt_enc == 0))
    ).astype(np.float32)

    # Feature 11: mutation_spectrum
    mutation_spectrum = np.array([
        float(MUTATION_PAIRS.get((int(r), int(a)), -1))
        for r, a in zip(ref_enc, alt_enc)
    ], dtype=np.float32)

    # Feature 12: base_complexity
    base_complexity = np.abs(ref_enc - alt_enc).astype(np.float32)

    # Feature 13: chrom_group
    chrom_group = np.where(chrom <= 7, 0, np.where(chrom <= 14, 1, 2)).astype(np.float32)

    # Feature 14: pos_chrom_interact
    pos_chrom_interact = (pos_norm * chrom_norm).astype(np.float32)

    # Feature 15: is_purine_to_purine
    is_purine = (
        ((ref_enc == 0) & (alt_enc == 2)) |
        ((ref_enc == 2) & (alt_enc == 0))
    ).astype(np.float32)

    # Feature 16: is_pyrimidine_to_pyrimidine
    is_pyrimidine = (
        ((ref_enc == 1) & (alt_enc == 3)) |
        ((ref_enc == 3) & (alt_enc == 1))
    ).astype(np.float32)

    # Feature 17: variant_density (default for single predictions)
    variant_density = np.full_like(chrom, 0.5, dtype=np.float32)

    # Feature 18: chrom_pathogenic_rate
    global_rate = chrom_rates.get('_global', 0.2)
    chrom_path_rate = np.array([
        chrom_rates.get(int(c), global_rate) for c in chrom
    ], dtype=np.float32)

    return np.column_stack([
        chrom, pos_norm, ref_enc, alt_enc,
        is_transition, variant_type, ref_alt_interaction,
        chrom_norm, pos_bin,
        is_cpg, mutation_spectrum, base_complexity,
        chrom_group, pos_chrom_interact,
        is_purine, is_pyrimidine,
        variant_density, chrom_path_rate
    ])


def engineer_features_df(df):
    """Engineer features from a DataFrame (matches training)."""
    df = df.copy()
    ref = df['ref_enc'].astype(int)
    alt = df['alt_enc'].astype(int)

    df['is_transition'] = [1 if (r, a) in TRANSITION_PAIRS else 0
                           for r, a in zip(ref, alt)]
    df['variant_type'] = np.where(
        ref == alt, 0, np.where(df['is_transition'] == 1, 1, 2))
    df['ref_alt_interaction'] = ref * 4 + alt
    df['chrom_norm'] = df['chrom'] / 22.0
    df['pos_bin'] = pd.qcut(df['pos_norm'], q=20, labels=False, duplicates='drop')

    df['is_cpg_context'] = (((ref == 1) & (alt == 3)) | ((ref == 2) & (alt == 0))).astype(int)
    df['mutation_spectrum'] = [MUTATION_PAIRS.get((r, a), -1) for r, a in zip(ref, alt)]
    df['base_complexity'] = np.abs(ref - alt).astype(float)
    df['chrom_group'] = pd.cut(df['chrom'], bins=[0, 7, 14, 22], labels=[0, 1, 2]).astype(int)
    df['pos_chrom_interact'] = df['pos_norm'] * df['chrom_norm']
    df['is_purine_to_purine'] = (((ref == 0) & (alt == 2)) | ((ref == 2) & (alt == 0))).astype(int)
    df['is_pyrimidine_to_pyrimidine'] = (((ref == 1) & (alt == 3)) | ((ref == 3) & (alt == 1))).astype(int)

    density = df.groupby(['chrom', 'pos_bin']).transform('count')['pos_norm']
    df['variant_density'] = density / density.max()

    global_rate = chrom_rates.get('_global', 0.2)
    df['chrom_pathogenic_rate'] = df['chrom'].map(chrom_rates).fillna(global_rate)

    return df


# ============================================================
# Prediction Functions
# ============================================================
def predict(X_raw):
    """
    Predict using 4-model stacking ensemble.

    Args:
        X_raw: numpy array
               - shape (n, 4): raw [chrom, pos_norm, ref_enc, alt_enc]
               - shape (n, 18): already-engineered features

    Returns:
        predictions: array of original class labels
    """
    if X_raw.shape[1] == 4:
        X = engineer_features_row(
            X_raw[:, 0], X_raw[:, 1], X_raw[:, 2], X_raw[:, 3])
    else:
        X = X_raw.astype(np.float32)

    # 4-model stacking
    tn_proba   = tabnet_model.predict_proba(X)
    xgb_proba  = xgb_base.predict_proba(X)
    lgbm_proba = lgbm_model.predict_proba(X)
    cat_proba  = catboost_model.predict_proba(X)

    X_stack = np.hstack([X, tn_proba, xgb_proba, lgbm_proba, cat_proba])

    # Threshold-based prediction
    proba = meta_xgb.predict_proba(X_stack)[:, 1]
    preds = (proba >= optimal_threshold).astype(int)

    return np.array([reverse_mapping[p] for p in preds])


def predict_proba(X_raw):
    """
    Get class probabilities from the stacking ensemble.

    Args:
        X_raw: numpy array (n, 4) or (n, 18)

    Returns:
        probabilities: array of shape (n, 2) — [P(benign), P(pathogenic)]
    """
    if X_raw.shape[1] == 4:
        X = engineer_features_row(
            X_raw[:, 0], X_raw[:, 1], X_raw[:, 2], X_raw[:, 3])
    else:
        X = X_raw.astype(np.float32)

    tn_proba   = tabnet_model.predict_proba(X)
    xgb_proba  = xgb_base.predict_proba(X)
    lgbm_proba = lgbm_model.predict_proba(X)
    cat_proba  = catboost_model.predict_proba(X)

    X_stack = np.hstack([X, tn_proba, xgb_proba, lgbm_proba, cat_proba])
    return meta_xgb.predict_proba(X_stack)


# ============================================================
# Demo
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Demo: Predicting on Sample Data")
    print("=" * 60)

    data = pd.read_csv("genetic_datasets/clinvar_encoded.csv")
    data = engineer_features_df(data)

    sample = data.sample(n=10, random_state=42)
    X_sample = sample[feature_cols].values.astype(np.float32)
    y_actual = sample['label'].values

    print(f"  Threshold: {optimal_threshold:.2f}")
    print(f"  Features:  {len(feature_cols)}")

    predictions   = predict(X_sample)
    probabilities = predict_proba(X_sample)

    print(f"\n  {'#':<4} {'Actual':<8} {'Pred':<8} "
          f"{'P(Path)':<10} {'Conf':<8}")
    print(f"  {'-' * 42}")

    for i in range(len(X_sample)):
        a = y_actual[i]
        p = predictions[i]
        pp = probabilities[i][1] * 100
        c  = max(probabilities[i]) * 100
        m  = "✅" if a == p else "❌"
        print(f"  {i:<4} {a:<8} {p:<8} {pp:<10.1f} {c:<8.1f} {m}")

    print(f"\n  Accuracy: {np.mean(predictions == y_actual):.2%}")
    print("=" * 60)
