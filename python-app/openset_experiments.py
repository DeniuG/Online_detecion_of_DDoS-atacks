import os
import argparse
import json
import logging
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from xgboost import XGBClassifier

from conformal.icp import InductiveConformalPredictor

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("openset_exp")

# Config
OUTPUT_DIR = "/data_py"
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SPLIT_PKL = os.path.join(OUTPUT_DIR, "train_test_split.pkl")
MODEL_PATH = os.path.join(OUTPUT_DIR, "xgb_final.pkl")
CALIB_PATH = os.path.join(OUTPUT_DIR, "calib.json")

ALPHAS = np.linspace(0.01, 0.30, 30)
PLOT_UDR = os.path.join(OUTPUT_DIR, "openset_udr_vs_alpha.png")
PLOT_CM = os.path.join(OUTPUT_DIR, "openset_confusion_matrix.png")

RNG = 42
np.random.seed(RNG)

# ---------------- Helpers ----------------

def load_pickle(path):
    with open(path, "rb") as f:
        return pd.compat.pickle.loads(f.read()) if False else __import__('pickle').load(f)


def safe_inverse_labels(label_encoder, y_encoded):
    try:
        return label_encoder.inverse_transform(y_encoded)
    except Exception:
        return np.array([str(int(v)) for v in y_encoded])


# ---------------- Core experiment ----------------

def run_openset_experiment(exclude_label: str, use_calibrator: bool = True, retrain_params: dict = None):
    """Run open-set experiment excluding `exclude_label` from training and calibration."""
    # 1. Load split
    if not os.path.exists(SPLIT_PKL):
        raise FileNotFoundError(f"Split pickle not found: {SPLIT_PKL}")
    X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler, feature_names = load_pickle(SPLIT_PKL)
    logger.info("Loaded train/test split: train=%d test=%d", X_train_scaled.shape[0], X_test_scaled.shape[0])

    # Convert encoded labels to string names
    y_train_labels = safe_inverse_labels(label_encoder, y_train)
    y_test_labels = safe_inverse_labels(label_encoder, y_test)

    unique_labels = list(label_encoder.classes_)
    logger.info("Label classes available: %s", unique_labels)

    if exclude_label not in unique_labels:
        logger.warning("Exclude label '%s' not in label set. Available labels: %s", exclude_label, unique_labels)

    # 2. Prepare training data without excluded class
    mask_train_keep = np.array([lab != exclude_label for lab in y_train_labels])
    X_train_red = X_train_scaled[mask_train_keep]
    y_train_red_labels = np.array(y_train_labels)[mask_train_keep]

    logger.info("Filtered train: kept %d out of %d (excluded '%s')", X_train_red.shape[0], X_train_scaled.shape[0], exclude_label)

    if X_train_red.shape[0] < 10:
        logger.warning("Very few training examples after exclusion; results may be unstable")

    # 3. Retrain multiclass model on filtered train
    params = retrain_params or {
        'n_estimators': 500,
        'learning_rate': 0.03,
        'max_depth': 6,
        'subsample': 0.9,
        'colsample_bytree': 0.8,
        'random_state': RNG,
        'n_jobs': -1,
        'objective': 'multi:softprob'
    }
    logger.info("Training XGB on reduced train set (params=%s)", {k: params[k] for k in ['n_estimators','learning_rate','max_depth'] if k in params})

    # label encode reduced labels to integers for XGBoost
    from sklearn.preprocessing import LabelEncoder
    le_local = LabelEncoder()
    le_local.fit(y_train_red_labels)
    y_train_red_enc = le_local.transform(y_train_red_labels)

    xgb = XGBClassifier(**params, eval_metric='mlogloss')
    xgb.fit(X_train_red, y_train_red_enc)

    # wrap model to present classes as string names according to le_local
    class ModelWrap:
        def __init__(self, inner, classes):
            self.inner = inner
            self.classes_ = np.array(classes)

        def predict_proba(self, X):
            return self.inner.predict_proba(X)

    model_label_names = list(le_local.inverse_transform(np.arange(len(le_local.classes_))))
    wrapped_model = ModelWrap(xgb, model_label_names)

    # 4. Build calibration set from reduced training (must not include excluded class)
    # We'll take a stratified sample from X_train_red
    X_cal, X_unused, y_cal_labels, _ = train_test_split(X_train_red, y_train_red_labels, test_size=0.8, stratify=y_train_red_labels, random_state=RNG)
    logger.info("Calibration set created: %d samples", len(y_cal_labels))

    # 5. Create ICP and fit calibration
    icp = InductiveConformalPredictor(wrapped_model, classes=wrapped_model.classes_, mondrian=False, missing_class_strategy='global')
    icp.fit(X_cal, y_cal_labels, overwrite=True)
    # save calibration to file
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    icp.save_calibration(CALIB_PATH)
    logger.info("Saved calibration to %s", CALIB_PATH)

    # 6. Prepare test set: include all test samples (including excluded)
    X_test = X_test_scaled
    y_test_labels_all = y_test_labels

    # 7. For convenience, build a mapping for true binary labels (benign vs attack)
    def to_binary_label(lbl):
        return 'benign' if str(lbl).lower() == 'benign' else 'attack'

    true_binary = np.array([to_binary_label(l) for l in y_test_labels_all])

    # 8. Iterate alphas and compute UDR/FUR and binary accuracy (two variants)
    results = []
    for alpha in ALPHAS:
        df_preds = icp.predict(X_test, mondrian_vals=None, alpha=float(alpha), return_type='df', return_probs=True)
        # final_label may be 'Unknown' or a predicted class
        final_labels = df_preds['final_label'].astype(str).values
        predicted = df_preds['predicted'].astype(str).values

        # UDR: among true==exclude_label, fraction final_label=='Unknown'
        mask_excl = np.array([str(t) == exclude_label for t in y_test_labels_all])
        if mask_excl.sum() > 0:
            udr = float((final_labels[mask_excl] == 'Unknown').mean())
        else:
            udr = float('nan')

        # False Unknown Rate: among true != exclude_label, fraction final_label=='Unknown'
        mask_known = ~mask_excl
        if mask_known.sum() > 0:
            fur = float((final_labels[mask_known] == 'Unknown').mean())
        else:
            fur = float('nan')

        # Binary accuracy variants
        # Variant A: ignore Unknown (compute accuracy only where final_label != 'Unknown') with predicted mapped to benign/attack
        mask_not_unknown = final_labels != 'Unknown'
        if mask_not_unknown.sum() > 0:
            pred_binary = np.array([to_binary_label(lbl) for lbl in final_labels[mask_not_unknown]])
            true_binary_sub = true_binary[mask_not_unknown]
            acc_ignore_unknown = float((pred_binary == true_binary_sub).mean())
        else:
            acc_ignore_unknown = float('nan')

        # Variant B: count Unknown as incorrect prediction
        pred_binary_all = np.array([to_binary_label(lbl) if lbl != 'Unknown' else 'unknown' for lbl in final_labels])
        # consider 'unknown' as incorrect for both classes -> compute accuracy as matches only where predicted equals true
        acc_count_unknown_incorrect = float((pred_binary_all == true_binary).mean())

        results.append({'alpha': float(alpha), 'UDR': udr, 'FUR': fur, 'ACC_ignore_unknown': acc_ignore_unknown, 'ACC_unknown_incorrect': acc_count_unknown_incorrect})

    df_res = pd.DataFrame(results)
    # choose recommended alpha: maximize UDR - lambda * FUR (tradeoff). We'll pick alpha with highest UDR and FUR <= 0.1
    # if none satisfy, pick alpha with max (UDR - FUR)
    df_valid = df_res.copy()
    df_valid['score'] = df_valid['UDR'].fillna(0) - df_valid['FUR'].fillna(0)
    best_row = df_valid.loc[df_valid['score'].idxmax()]
    best_alpha = float(best_row['alpha'])
    logger.info("Best alpha selected=%.3f (UDR=%.3f, FUR=%.3f)", best_alpha, best_row['UDR'], best_row['FUR'])

    # Recompute predictions at best alpha for confusion matrix
    df_best = icp.predict(X_test, mondrian_vals=None, alpha=best_alpha, return_type='df', return_probs=True)
    final_labels_best = df_best['final_label'].astype(str).values
    # confusion matrix: rows=true labels (use a limited set: include excluded_label and up to top N others + benign) and columns= predicted classes including 'Unknown'
    # For clarity, we'll map true labels to themselves (strings) and predicted to final_labels_best
    tr_labels = np.array(y_test_labels_all)

    # Build list of classes for CM: unique true labels union unique predicted labels
    cm_true_names = list(pd.Series(tr_labels).unique())
    cm_pred_names = list(pd.Series(final_labels_best).unique())
    # ensure 'Unknown' present
    if 'Unknown' not in cm_pred_names:
        cm_pred_names.append('Unknown')

    # Compute confusion matrix where rows are truths, cols are predictions
    labels_for_cm = sorted(list(set(list(cm_true_names) + list(cm_pred_names))))
    cm = confusion_matrix(tr_labels, final_labels_best, labels=labels_for_cm)

    # Save confusion matrix plot
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels_for_cm, yticklabels=labels_for_cm, cmap='Blues')
    plt.xlabel('Predicted (final_label)')
    plt.ylabel('True label')
    plt.title(f'Confusion matrix with Unknown (alpha={best_alpha:.3f})')
    plt.tight_layout()
    plt.savefig(PLOT_CM)
    logger.info("Saved confusion matrix to %s", PLOT_CM)

    # Plot UDR vs alpha
    plt.figure(figsize=(8,5))
    plt.plot(df_res['alpha'], df_res['UDR'], label='UDR')
    plt.plot(df_res['alpha'], df_res['FUR'], label='FUR')
    plt.axvline(best_alpha, color='gray', linestyle='--', label=f'best alpha={best_alpha:.3f}')
    plt.xlabel('alpha')
    plt.ylabel('rate')
    plt.title('Open-set metrics vs alpha')
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_UDR)
    logger.info("Saved UDR vs alpha to %s", PLOT_UDR)

    # Save metrics JSON
    metrics_out = {
        'exclude_label': exclude_label,
        'best_alpha': best_alpha,
        'best_metrics': best_row.to_dict(),
        'per_alpha': df_res.to_dict(orient='records'),
        'timestamp': datetime.utcnow().isoformat()
    }
    fn = os.path.join(RESULTS_DIR, 'openset_metrics.json')
    with open(fn, 'w', encoding='utf-8') as f:
        json.dump(metrics_out, f, ensure_ascii=False, indent=2)
    logger.info("Saved openset metrics to %s", fn)

    return metrics_out, df_res, df_best, cm, labels_for_cm


# ---------------- CLI ----------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Open-set experiments for ICP')
    parser.add_argument('--exclude_label', type=str, required=True, help='Label to exclude from training and calibration')
    parser.add_argument('--no_calib_save', action='store_true', help='Do not save calibration to file')
    args = parser.parse_args()

    metrics_out, df_res, df_best, cm, labels = run_openset_experiment(args.exclude_label)
    print('Done. Metrics saved to', os.path.join(RESULTS_DIR, 'openset_metrics.json'))
