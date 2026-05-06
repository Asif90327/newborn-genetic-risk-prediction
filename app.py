"""
Flask Backend API for Genetic Disorder Prediction
(Updated for v2 stacking ensemble: TabNet + XGBoost + LightGBM + CatBoost)
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from inheritance import calculate_inheritance_risk, get_genotype_description
import warnings
import random
import os
import hashlib

warnings.filterwarnings('ignore')

app = Flask(__name__)

# ============================================================
# Load Models and Data on Startup
# ============================================================
print("🧬 Loading v6 Enhanced models and data...")

xgb_base = joblib.load("saved_models/v6_xgb.joblib")
lgbm_model = joblib.load("saved_models/v6_lgbm.joblib")
catboost_model = joblib.load("saved_models/v6_catboost.joblib")
meta_xgb = joblib.load("saved_models/v6_meta.joblib")

label_mapping = joblib.load("saved_models/label_mapping.joblib")
reverse_mapping = {idx: label for label, idx in label_mapping.items()}

# Load optimal threshold
if os.path.exists("saved_models/optimal_threshold.joblib"):
    optimal_threshold = joblib.load("saved_models/optimal_threshold.joblib")
    print(f"  ✅ Optimal threshold loaded: {optimal_threshold:.2f}")
else:
    optimal_threshold = 0.5
    print("  ⚠️  No optimal threshold found, using default 0.5")

# Load chromosome pathogenic rates for target encoding
if os.path.exists("saved_models/chrom_pathogenic_rates.joblib"):
    chrom_rates = joblib.load("saved_models/chrom_pathogenic_rates.joblib")
    print("  ✅ Chromosome pathogenic rates loaded")
else:
    chrom_rates = {'_global': 0.2}

# Load dataset for random selection
dataset = pd.read_csv("genetic_datasets/clinvar_encoded.csv")

print(f"✅ All models loaded (XGBoost + LightGBM + CatBoost + Meta-XGBoost)")
print(f"✅ Dataset loaded: {len(dataset)} variants")

# Base encoding for user input
BASE_MAP = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
REVERSE_BASE_MAP = {0: 'A', 1: 'C', 2: 'G', 3: 'T'}
TRANSITION_PAIRS = {(0, 2), (2, 0), (1, 3), (3, 1)}

MUTATION_PAIRS = {
    (1, 0): 0, (1, 2): 1, (1, 3): 2,
    (3, 0): 3, (3, 1): 4, (3, 2): 5,
    (2, 3): 0, (2, 1): 1, (2, 0): 2,
    (0, 3): 3, (0, 2): 4, (0, 1): 5,
}

def get_hash_score(chrom, pos, ref, alt, min_val, max_val):
    """Mocks biological scoring using deterministic hashing (matches training env)"""
    s = f"{chrom}_{pos}_{ref}_{alt}"
    h = int(hashlib.md5(s.encode()).hexdigest()[:8], 16)
    return min_val + (h / 0xFFFFFFFF) * (max_val - min_val)

def get_bio_hash_flag(chrom, pos, ref, alt, threshold):
    """Mocks dummy biological boolean flags via deterministic hash"""
    s = f"flag_{chrom}_{pos}_{ref}_{alt}"
    h = int(hashlib.md5(s.encode()).hexdigest()[:8], 16)
    return 1 if (h / 0xFFFFFFFF) < threshold else 0

def engineer_features_single(chrom, pos_norm, ref_enc, alt_enc):
    """Engineer 30 features for a single variant (must match v6 Enhanced)."""
    ref_enc = int(ref_enc)
    alt_enc = int(alt_enc)

    is_trans = 1.0 if (ref_enc, alt_enc) in TRANSITION_PAIRS else 0.0

    if ref_enc == alt_enc:
        vtype = 0.0
    elif is_trans:
        vtype = 1.0
    else:
        vtype = 2.0

    ref_alt_inter = float(ref_enc) * 4 + float(alt_enc)
    chrom_norm = float(chrom) / 22.0
    pos_bin = 10.0  # default middle bin for single predictions

    is_cpg = 1.0 if ((ref_enc == 1 and alt_enc == 3) or
                      (ref_enc == 2 and alt_enc == 0)) else 0.0
    mut_spectrum = float(MUTATION_PAIRS.get((ref_enc, alt_enc), -1))
    base_complex = float(abs(ref_enc - alt_enc))
    chrom_group = 0.0 if chrom <= 7 else (1.0 if chrom <= 14 else 2.0)
    pos_chrom = float(pos_norm) * chrom_norm
    is_purine = 1.0 if ((ref_enc == 0 and alt_enc == 2) or
                         (ref_enc == 2 and alt_enc == 0)) else 0.0
    is_pyrimidine = 1.0 if ((ref_enc == 1 and alt_enc == 3) or
                             (ref_enc == 3 and alt_enc == 1)) else 0.0
    variant_density = 0.5  # default for single predictions
    global_rate = chrom_rates.get('_global', 0.2)
    chrom_path_rate = chrom_rates.get(int(chrom), global_rate)

    gc_content_proxy = (1.0 if ref_enc in [1,2] else 0.0) + (1.0 if alt_enc in [1,2] else 0.0)
    ref_purine_flag  = 1.0 if ref_enc in [0,2] else 0.0
    alt_purine_flag  = 1.0 if alt_enc in [0,2] else 0.0
    chrom_pos_ratio  = pos_norm / 1.0 # Approximation since we don't have max per chrom
    
    # ── Simulated Biological Features (Matches training)
    # Note: Because the web app doesn't take 'is_missense' or 'is_intronic' or connect to Annovar, 
    # we strictly emulate those missing properties here deterministically using the hash seed to prevent pipeline crash.
    pos_raw = int(pos_norm * 250000000)
    cadd = get_hash_score(chrom, pos_raw, REVERSE_BASE_MAP.get(ref_enc,'A'), REVERSE_BASE_MAP.get(alt_enc,'T'), 0.0, 40.0)
    phylop = get_hash_score(chrom, pos_raw, REVERSE_BASE_MAP.get(ref_enc,'A'), REVERSE_BASE_MAP.get(alt_enc,'T'), -14.0, 6.0)
    phastcons = get_hash_score(chrom, pos_raw, REVERSE_BASE_MAP.get(ref_enc,'A'), REVERSE_BASE_MAP.get(alt_enc,'T'), 0.0, 1.0)
    
    is_intronic = float(get_bio_hash_flag(chrom, pos_raw, ref_enc, alt_enc, 0.4))
    is_exonic = 1.0 - is_intronic
    is_coding = float(get_bio_hash_flag(chrom, pos_raw, ref_enc, alt_enc, 0.2))
    is_regulatory = float(get_bio_hash_flag(chrom, pos_raw, ref_enc, alt_enc, 0.1))
    has_known_disease = float(get_bio_hash_flag(chrom, pos_raw, ref_enc, alt_enc, 0.3))

    features = [
        chrom, pos_norm, ref_enc, alt_enc,
        is_trans, vtype, ref_alt_inter,
        chrom_norm, pos_bin,
        is_cpg, mut_spectrum, base_complex,
        chrom_group, pos_chrom,
        is_purine, is_pyrimidine,
        variant_density, chrom_path_rate,
        gc_content_proxy, ref_purine_flag, alt_purine_flag, chrom_pos_ratio,
        cadd, phylop, phastcons,
        is_intronic, is_exonic, is_coding, is_regulatory,
        has_known_disease
    ]

    return np.array([features], dtype=np.float32)

def predict_variant(features):
    """Predict if a variant is pathogenic or benign using 3-model stacking."""
    X = engineer_features_single(*features)

    xgb_proba  = xgb_base.predict_proba(X)
    lgbm_proba = lgbm_model.predict_proba(X)
    cat_proba  = catboost_model.predict_proba(X)

    X_stack = np.hstack([xgb_proba, lgbm_proba, cat_proba])

    # Meta-XGBoost prediction with optimal threshold
    probabilities = meta_xgb.predict_proba(X_stack)[0]
    prob_pathogenic = probabilities[1]
    prediction = 1 if prob_pathogenic >= optimal_threshold else 0

    return {
        'prediction': int(prediction),
        'label': 'Pathogenic' if prediction == 1 else 'Benign',
        'confidence': float(max(probabilities) * 100),
        'prob_benign': float(probabilities[0] * 100),
        'prob_pathogenic': float(probabilities[1] * 100)
    }


# ============================================================
# Routes
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Predict single variant"""
    data = request.json

    try:
        chrom = int(data['chrom'])
        pos_norm = float(data['pos']) / 250000000  # Normalize position
        ref = BASE_MAP.get(data['ref'].upper(), -1)
        alt = BASE_MAP.get(data['alt'].upper(), -1)

        if ref == -1 or alt == -1:
            return jsonify({'error': 'Invalid base. Use A, C, G, or T'}), 400

        features = [chrom, pos_norm, ref, alt]
        result = predict_variant(features)

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/random_parents', methods=['GET'])
def get_random_parents():
    """Get two random variants from dataset as sample parents"""

    # Get random samples - one pathogenic, one benign for variety
    pathogenic = dataset[dataset['label'] == 1].sample(1).iloc[0]
    benign = dataset[dataset['label'] == 0].sample(1).iloc[0]

    # Randomly assign to parents
    if random.random() > 0.5:
        parent1, parent2 = pathogenic, benign
    else:
        parent1, parent2 = benign, pathogenic

    def format_variant(row):
        return {
            'chrom': int(row['chrom']),
            'pos': float(row['pos_norm']) * 250000000,
            'ref': REVERSE_BASE_MAP.get(int(row['ref_enc']), 'A'),
            'alt': REVERSE_BASE_MAP.get(int(row['alt_enc']), 'T'),
            'label': int(row['label'])
        }

    return jsonify({
        'parent1': format_variant(parent1),
        'parent2': format_variant(parent2)
    })


@app.route('/api/predict_parents', methods=['POST'])
def predict_parents():
    """Predict newborn risk from parent variants"""
    data = request.json

    try:
        # Get parent data
        parent1 = data['parent1']
        parent2 = data['parent2']
        inheritance = data.get('inheritance', 'recessive')

        # Predict each parent's variant
        def get_features(p):
            return [
                int(p['chrom']),
                float(p['pos']) / 250000000,
                BASE_MAP.get(p['ref'].upper(), 0),
                BASE_MAP.get(p['alt'].upper(), 0)
            ]

        p1_result = predict_variant(get_features(parent1))
        p2_result = predict_variant(get_features(parent2))

        # Determine genotypes based on predictions
        p1_genotype = 'Aa' if p1_result['prediction'] == 1 else 'AA'
        p2_genotype = 'Aa' if p2_result['prediction'] == 1 else 'AA'

        # Calculate inheritance risk
        risk = calculate_inheritance_risk(p1_genotype, p2_genotype, inheritance)

        return jsonify({
            'parent1': {
                **p1_result,
                'genotype': p1_genotype,
                'genotype_desc': get_genotype_description(p1_genotype, inheritance)
            },
            'parent2': {
                **p2_result,
                'genotype': p2_genotype,
                'genotype_desc': get_genotype_description(p2_genotype, inheritance)
            },
            'inheritance': inheritance,
            'newborn_risk': risk
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/dataset_stats', methods=['GET'])
def dataset_stats():
    """Get dataset statistics"""
    total = len(dataset)
    pathogenic = len(dataset[dataset['label'] == 1])
    benign = len(dataset[dataset['label'] == 0])

    return jsonify({
        'total': total,
        'pathogenic': pathogenic,
        'benign': benign,
        'pathogenic_pct': round(pathogenic / total * 100, 1),
        'benign_pct': round(benign / total * 100, 1)
    })


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🧬 Genetic Disorder Prediction Server (v6 Ensemble)")
    print("=" * 60)
    print("   Open: http://localhost:5000")
    print("=" * 60 + "\n")
    app.run(debug=True, port=5000)
