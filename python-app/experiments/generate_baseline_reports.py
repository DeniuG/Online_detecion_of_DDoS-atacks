#!/usr/bin/env python3
"""
generate_baseline_reports.py -- upgraded and robust version.

- Aligns model input features using saved metadata (*.meta.json or models_metadata_index.json)
- If ModelMetrics table is incompatible, writes metrics into ModelVersions as JSON
- Outputs CSV and plots into /app/experiments/week10/baseline
"""

import os
import sys
sys.path.append('/app')
import json
import pickle
import logging
from datetime import datetime
from glob import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import cycle

from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    precision_recall_curve, average_precision_score,
    roc_auc_score, confusion_matrix
)
from sklearn.preprocessing import label_binarize

# db helpers (must be in PATH /app)
try:
    from db_client import execute, read_query
except Exception as e:
    print("ERROR: cannot import db_client.py:", e)
    raise

# CONFIG
DATA_DIR = "/data_py"
OUT_DIR = "/experiments/baseline"
META_INDEX_PATH = os.path.join(DATA_DIR, "models_metadata_index.json")
os.makedirs(OUT_DIR, exist_ok=True)
TIMESTAMP = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("baseline_report")

# ------------------ Helpers ------------------

def safe_read_query(sql, params=None):
    """
    Wrapper around db_client.read_query which handles two cases:
    - read_query(sql, params) is supported (preferred)
    - read_query(sql) only (fallback): attempt to inline params into sql safely for simple cases
    """
    try:
        if params is None:
            return read_query(sql)
        # try calling with params (some db_client implementations accept this)
        try:
            return read_query(sql, params)
        except TypeError:
            # fallback: inline params into SQL string (escape single quotes)
            if not isinstance(params, (list, tuple)):
                params = (params,)
            s = sql
            # replace each "?" with the corresponding value (simple sequential replacement)
            for pv in params:
                if pv is None:
                    repl = "NULL"
                elif isinstance(pv, str):
                    repl = "'" + pv.replace("'", "''") + "'"
                elif isinstance(pv, bool):
                    repl = "1" if pv else "0"
                else:
                    repl = str(pv)
                s = s.replace("?", repl, 1)
            logger.debug("safe_read_query: using inlined SQL: %s", s)
            return read_query(s)
    except Exception:
        # re-raise to let caller deal with it
        raise

def load_split():
    p = os.path.join(DATA_DIR, "train_test_split.pkl")
    if not os.path.exists(p):
        raise FileNotFoundError(f"train_test_split.pkl not found at {p}")
    with open(p, "rb") as f:
        obj = pickle.load(f)
    if len(obj) < 6:
        raise RuntimeError("train_test_split.pkl doesn't contain expected objects (need at least 6).")
    X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler = obj[:6]
    feature_names = obj[6] if len(obj) > 6 else None
    return X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler, feature_names

def load_meta_index(path=META_INDEX_PATH):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                md = json.load(f)
            logger.info("Loaded models metadata index: %s (entries=%d)", path, len(md))
            return md
        except Exception as e:
            logger.warning("Failed to load metadata index %s: %s", path, e)
    # fallback: scan for individual meta files
    md = {}
    try:
        for fn in os.listdir(DATA_DIR):
            if fn.endswith(".meta.json"):
                try:
                    with open(os.path.join(DATA_DIR, fn), "r", encoding="utf-8") as f:
                        md[fn[:-len(".meta.json")]] = json.load(f)
                except Exception as e:
                    logger.warning("Failed to read %s: %s", fn, e)
    except Exception:
        pass
    if md:
        logger.info("Loaded %d per-file metadata entries.", len(md))
    return md

def load_pickle_model(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        logger.exception("Failed to load pickle model %s: %s", path, e)
        return None

def load_keras_model_with_dummy_loss(path):
    # safe loader with dummy 'loss' to resolve missing custom loss functions during load
    try:
        from tensorflow.keras.models import load_model
    except Exception as e:
        logger.exception("TensorFlow import failed: %s", e)
        return None
    # create dummy loss
    try:
        import tensorflow as tf
        def _dummy_loss(y_true, y_pred):
            return tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
        custom_objects = {"loss": _dummy_loss, "dummy_loss": _dummy_loss}
        model = load_model(path, custom_objects=custom_objects)
        return model
    except Exception as e:
        logger.exception("Failed to load keras model %s with dummy loss: %s", path, e)
        return None

def align_proba(p_raw, model_classes, target_n):
    p_raw = np.asarray(p_raw)
    n = p_raw.shape[0]
    out = np.zeros((n, target_n), dtype=float)
    if model_classes is None:
        # pad/truncate
        if p_raw.shape[1] == target_n:
            return p_raw
        if p_raw.shape[1] < target_n:
            out[:, :p_raw.shape[1]] = p_raw
            return out
        return p_raw[:, :target_n]
    try:
        mc = np.asarray(model_classes)
        for i, c in enumerate(mc):
            try:
                idx = int(c)
                if 0 <= idx < target_n:
                    out[:, idx] = p_raw[:, i]
            except Exception:
                # skip unmappable classes
                pass
        s = out.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        return out / s
    except Exception as e:
        logger.warning("align_proba fallback: %s", e)
        if p_raw.shape[1] == target_n:
            return p_raw
        out[:, :min(p_raw.shape[1], target_n)] = p_raw[:, :min(p_raw.shape[1], target_n)]
        return out

def compute_metrics(y_true, preds, proba, label_encoder):
    metrics = {}
    metrics['precision_macro'] = float(precision_score(y_true, preds, average='macro', zero_division=0))
    metrics['recall_macro'] = float(recall_score(y_true, preds, average='macro', zero_division=0))
    metrics['f1_macro'] = float(f1_score(y_true, preds, average='macro', zero_division=0))
    try:
        n = len(label_encoder.classes_)
        if proba is not None and proba.shape[1] == n:
            yb = label_binarize(y_true, classes=np.arange(n))
            metrics['auc_pr_macro'] = float(average_precision_score(yb, proba, average='macro'))
            try:
                metrics['auc_roc_macro'] = float(roc_auc_score(yb, proba, average='macro'))
            except Exception:
                metrics['auc_roc_macro'] = None
        else:
            metrics['auc_pr_macro'] = None
            metrics['auc_roc_macro'] = None
    except Exception:
        metrics['auc_pr_macro'] = None
        metrics['auc_roc_macro'] = None
    return metrics

# DB helpers (flexible insert to ModelMetrics or fallback to ModelVersions)
def get_table_columns(table_name):
    try:
        rows = safe_read_query(f"SELECT COLUMN_NAME, IS_NULLABLE FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME = '{table_name}'")
        return {r['COLUMN_NAME']: r for r in rows}
    except Exception as e:
        logger.warning("Cannot read INFORMATION_SCHEMA for %s: %s", table_name, e)
        return {}

def ensure_modelversions_table():
    try:
        execute("""
        IF OBJECT_ID('dbo.ModelVersions','U') IS NULL
        BEGIN
            CREATE TABLE ModelVersions (
                ModelVersion NVARCHAR(200) PRIMARY KEY,
                CreatedAt DATETIME NOT NULL,
                Description NVARCHAR(4000),
                ConfigJson NVARCHAR(MAX)
            );
        END;
        """)
    except Exception as e:
        logger.warning("ensure_modelversions_table: %s", e)

def create_dummy_prediction_if_needed_and_get_id():
    cols = get_table_columns('Predictions')
    if not cols:
        logger.info("Predictions table not present; skipping dummy Predictions creation.")
        return None
    try:
        nxt = safe_read_query("SELECT ISNULL(MAX(PredictionsID),0)+1 AS nextid FROM Predictions")[0]['nextid']
        try:
            execute("""INSERT INTO Predictions (PredictionsID, WindowFeaturesID, Ts, PredictionLabel, PredictionProb, ConformalPvalue, FinalLabel, Latency_ms)
                       VALUES (?, 1, GETDATE(), ?, ?, ?, ?, ?)""",
                    (int(nxt), 'meta', 0.0, 0.0, 'meta', 0.0))
            return int(nxt)
        except Exception:
            try:
                execute("INSERT INTO Predictions (PredictionsID, Ts) VALUES (?, GETDATE())", (int(nxt),))
                return int(nxt)
            except Exception as e:
                logger.warning("Failed to insert dummy prediction: %s", e)
                return None
    except Exception as e:
        logger.warning("create_dummy_prediction error: %s", e)
        return None


def insert_metrics_flexible(model_version, scenario, metrics, notes=""):
    cols = get_table_columns('ModelMetrics')
    if not cols:
        raise RuntimeError("ModelMetrics table not available")
    lc_map = {c.lower(): c for c in cols.keys()}
    insert_cols = []
    insert_vals = []

    # ModelMetricsID handling - check if it's required and generate value
    if 'modelmetricsid' in lc_map:
        model_metrics_id_col = lc_map['modelmetricsid']
        meta = cols[model_metrics_id_col]
        if meta.get('IS_NULLABLE', 'YES') == 'NO':
            try:
                # Try to get next ID
                result = safe_read_query("SELECT ISNULL(MAX(ModelMetricsID),0)+1 AS nextid FROM ModelMetrics")
                next_id = result[0]['nextid'] if result else 1
                insert_cols.append(model_metrics_id_col)
                insert_vals.append(int(next_id))
            except Exception as e:
                logger.warning("Failed to get next ModelMetricsID: %s", e)
                # If we can't get next ID, try using a timestamp-based ID as fallback
                timestamp_id = int(datetime.utcnow().timestamp())
                insert_cols.append(model_metrics_id_col)
                insert_vals.append(timestamp_id)

    # Ts (timestamp) column handling
    ts_col = lc_map.get('ts') or lc_map.get('timestamp') or lc_map.get('createdat') or lc_map.get('created_at')
    if ts_col:
        meta = cols[ts_col]
        if meta.get('IS_NULLABLE', 'YES') == 'NO':
            # Insert current timestamp for required Ts column
            insert_cols.append(ts_col)
            insert_vals.append(datetime.utcnow())

    # modelversion column detection - ensure ModelVersion exists in ModelVersions table first
    mv_col = lc_map.get('modelversion') or lc_map.get('model_version')
    if mv_col:
        # Check if ModelVersion exists in ModelVersions table, if not create it
        model_version_str = f"v1_baseline_{TIMESTAMP}"
        try:
            # Try to insert or update ModelVersions table first
            ensure_modelversions_table()
            # Check if model version already exists
            # use safe_read_query because some db_client.read_query don't accept params
            existing = safe_read_query("SELECT ModelVersion FROM ModelVersions WHERE ModelVersion = ?", (model_version_str,))
            if not existing:
                # Insert new model version
                execute("INSERT INTO ModelVersions (ModelVersion, CreatedAt, Description) VALUES (?, GETDATE(), ?)",
                        (model_version_str, f"Baseline model v1 - {TIMESTAMP}"))
                logger.info("Created new ModelVersion: %s", model_version_str)
        except Exception as e:
            logger.warning("Failed to ensure ModelVersion exists: %s", e)

        insert_cols.append(mv_col)
        insert_vals.append(model_version_str)

    # scenario
    sc_col = lc_map.get('scenario')
    if sc_col:
        insert_cols.append(sc_col);
        insert_vals.append(str(scenario))

    # numeric metrics
    for key, val in [('precision', metrics.get('precision_macro')), ('recall', metrics.get('recall_macro')),
                     ('f1', metrics.get('f1_macro')), ('auc_pr', metrics.get('auc_pr_macro')),
                     ('auc_roc', metrics.get('auc_roc_macro'))]:
        for cand in (key, key.upper(), key.replace('_', ''), key + 'value', key + '_macro'):
            col = lc_map.get(cand)
            if col and col not in insert_cols:
                insert_cols.append(col);
                insert_vals.append(val)
                break

    # notes
    note_col = lc_map.get('notes') or lc_map.get('note') or lc_map.get('description')
    if note_col:
        insert_cols.append(note_col);
        insert_vals.append(notes)

    # PredictionsID handling (FK)
    if 'predictionsid' in lc_map:
        pid_col = lc_map['predictionsid']
        meta = cols[pid_col]
        if meta.get('IS_NULLABLE', 'YES') == 'NO':
            pid = create_dummy_prediction_if_needed_and_get_id()
            if pid is None:
                raise RuntimeError("PredictionsID required and dummy creation failed")
            insert_cols.append(pid_col);
            insert_vals.append(int(pid))

    if not insert_cols:
        raise RuntimeError("No matching columns for ModelMetrics insert")

    placeholders = ", ".join(["?"] * len(insert_cols))
    cols_sql = ", ".join([f"[{c}]" for c in insert_cols])
    sql = f"INSERT INTO dbo.ModelMetrics ({cols_sql}) VALUES ({placeholders})"
    execute(sql, tuple(insert_vals))
    logger.info("Inserted metrics into ModelMetrics: cols=%s", insert_cols)

def persist_metrics(model_version, scenario, metrics, notes=""):
    try:
        insert_metrics_flexible(model_version, scenario, metrics, notes)
    except Exception as e:
        logger.warning("ModelMetrics insert failed: %s — falling back to ModelVersions", e)
        try:
            ensure_modelversions_table()
            payload = {"scenario": scenario, "metrics": metrics, "notes": notes, "ts": datetime.utcnow().isoformat()+"Z"}
            cfg = json.dumps(payload, ensure_ascii=False)
            mv = str(model_version)
            try:
                execute("INSERT INTO ModelVersions (ModelVersion, CreatedAt, Description, ConfigJson) VALUES (?, GETDATE(), ?, ?)", (mv, f"auto metrics {scenario}", cfg))
            except Exception:
                # fallback to unique MV key if mv already exists or other failure
                execute("INSERT INTO ModelVersions (ModelVersion, CreatedAt, Description, ConfigJson) VALUES (?, GETDATE(), ?, ?)", (f"{mv}_{int(datetime.utcnow().timestamp())}", f"auto metrics {scenario}", cfg))
            logger.info("Saved metrics to ModelVersions as fallback")
        except Exception as ee:
            logger.exception("Fallback write to ModelVersions failed: %s", ee)
            raise

# Plot helpers
def plot_pr_and_confusion(all_results, y_test, label_encoder, out_dir):
    n_classes = len(label_encoder.classes_)
    class_names = list(label_encoder.classes_)
    # PR (benign vs attack if benign exists)
    plt.figure(figsize=(8,6))
    plotted = False
    for r in all_results:
        if r['proba'] is None:
            continue
        proba = r['proba']
        if 'benign' in class_names:
            bidx = class_names.index('benign')
            yb = (y_test != bidx).astype(int)
            scores = 1.0 - proba[:, bidx]
            try:
                p, re, _ = precision_recall_curve(yb, scores)
                ap = average_precision_score(yb, scores)
                plt.plot(re, p, label=f"{r['name']} (AP={ap:.3f})")
                plotted = True
            except Exception as e:
                logger.warning("PR plot fail for %s: %s", r['name'], e)
    if not plotted:
        plt.text(0.5, 0.5, "No PR data", ha='center')
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR curves (benign vs attack)")
    plt.legend(loc='lower left', fontsize='small')
    pr_path = os.path.join(out_dir, f"pr_curve_{TIMESTAMP}.png")
    plt.tight_layout(); plt.savefig(pr_path); plt.close()
    logger.info("Saved PR %s", pr_path)

    # confusion for best model by f1
    best = sorted(all_results, key=lambda x: x.get('metrics',{}).get('f1_macro') or 0.0, reverse=True)
    cm_path = None
    if best:
        b = best[0]
        preds = b['preds']
        cm = confusion_matrix(y_test, preds)
        fig, ax = plt.subplots(figsize=(8,6))
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)
        ax.set(xticks=np.arange(n_classes), yticks=np.arange(n_classes),
               xticklabels=class_names, yticklabels=class_names,
               title=f"Confusion matrix (best: {b['name']})",
               ylabel='True label', xlabel='Predicted label')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        thresh = cm.max()/2. if cm.max()>0 else 1
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j,i, int(cm[i,j]), ha='center', va='center', color='white' if cm[i,j]>thresh else 'black')
        cm_path = os.path.join(out_dir, f"confusion_matrix_{b['name']}_{TIMESTAMP}.png")
        fig.tight_layout(); fig.savefig(cm_path); plt.close()
        logger.info("Saved CM %s", cm_path)
    return pr_path, cm_path

# ---------------- main ----------------

def main():
    logger.info("Loading train/test split...")
    X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler, feature_names = load_split()
    n_classes = len(label_encoder.classes_)
    logger.info("X_test shape=%s, y_test=%s, n_classes=%d", getattr(X_test_scaled,'shape',None), getattr(y_test,'shape',None), n_classes)

    meta_index = load_meta_index()

    # Exactly three models
    models_to_eval = [
        ("rf", os.path.join(DATA_DIR, "rf.pkl")),
        ("xgb_final", os.path.join(DATA_DIR, "xgb_final.pkl")),
        ("mlp_model", os.path.join(DATA_DIR, "mlp_model.keras"))
    ]

    results = []
    csv_rows = []

    for name, path in models_to_eval:
        if not os.path.exists(path):
            logger.warning("Model file %s not found for %s — skipping", path, name)
            if name == "mlp_model":
                for alt in ["mlp.pkl", "mlp_model.pkl", "mlp_model.h5"]:
                    altp = os.path.join(DATA_DIR, alt)
                    if os.path.exists(altp):
                        logger.info("Found fallback %s for mlp_model; will try loading it", altp)
                        path = altp
                        break
                else:
                    continue
            else:
                continue

        model_obj = None
        model_type = None
        # load model with appropriate loader
        if path.endswith(".pkl"):
            model_obj = load_pickle_model(path)
            model_type = "pickle" if model_obj is not None else None
        elif path.endswith(".keras") or path.endswith(".h5"):
            # try load with dummy loss
            model_obj = load_keras_model_with_dummy_loss(path)
            if model_obj is not None:
                model_type = "keras"
            else:
                alt_pkl = os.path.join(DATA_DIR, name + ".pkl")
                if os.path.exists(alt_pkl):
                    model_obj = load_pickle_model(alt_pkl)
                    model_type = "pickle" if model_obj is not None else None
        else:
            model_obj = load_pickle_model(path)
            model_type = "pickle" if model_obj is not None else None

        if model_obj is None:
            logger.warning("Failed to load model for %s (path=%s). Skipping.", name, path)
            continue

        logger.info("Loaded model %s (type=%s) from %s", name, model_type, path)

        # determine feature slice using meta_index if present
        kept_indices = None
        meta = meta_index.get(name) or {}
        if meta.get('kept_feature_indices'):
            try:
                kept_indices = [int(x) for x in meta['kept_feature_indices']]
                logger.info("Using kept_feature_indices for %s (len=%d)", name, len(kept_indices))
            except Exception as e:
                logger.warning("Invalid kept_feature_indices for %s: %s", name, e)
                kept_indices = None
        elif meta.get('expected_n_features') and meta.get('feature_names') and feature_names:
            expected = int(meta.get('expected_n_features'))
            meta_fns = [str(x) for x in meta.get('feature_names', [])]
            idx_map = {fn: i for i, fn in enumerate(feature_names)}
            idxs = []
            missed = []
            for fn in meta_fns:
                if fn in idx_map:
                    idxs.append(idx_map[fn])
                else:
                    missed.append(fn)

            if len(idxs) == expected:
                kept_indices = idxs
                logger.info("Resolved feature mapping for %s by meta order, got %d indices", name, len(kept_indices))
            else:
                logger.warning("Feature mapping for %s incomplete: expected=%d got=%d missed=%d. Falling back.", name,
                               expected, len(idxs), len(missed))
                # fallback: keep first `expected` columns (as you did), but log it
                kept_indices = list(range(min(expected, X_test_scaled.shape[1])))

        X_input = X_test_scaled
        if kept_indices is not None:
            try:
                X_input = X_test_scaled[:, kept_indices]
            except Exception as e:
                logger.warning("Slicing X_test for %s failed: %s. Using full X_test.", name, e)
                X_input = X_test_scaled

        preds = None; proba = None
        try:
            if model_type == "pickle":
                if hasattr(model_obj, "predict_proba"):
                    try:
                        proba_raw = model_obj.predict_proba(X_input)
                    except Exception as e:
                        logger.warning("predict_proba failed on sliced X for %s: %s. Trying full X_test.", name, e)
                        proba_raw = model_obj.predict_proba(X_test_scaled)
                    model_classes = getattr(model_obj, "classes_", None)
                    proba = align_proba(proba_raw, model_classes, n_classes)
                if hasattr(model_obj, "predict"):
                    try:
                        preds = model_obj.predict(X_input)
                    except Exception as e:
                        logger.warning("predict failed on sliced X for %s: %s. Trying full X_test.", name, e)
                        preds = model_obj.predict(X_test_scaled)
                else:
                    if proba is not None:
                        preds = np.argmax(proba, axis=1)
            elif model_type == "keras":
                proba_raw = model_obj.predict(X_input, verbose=0)
                proba_raw = np.asarray(proba_raw)
                if proba_raw.ndim == 1:
                    proba_raw = proba_raw.reshape(-1,1)
                if proba_raw.shape[1] == 1 and n_classes == 2:
                    proba = np.hstack([1.0 - proba_raw, proba_raw])
                else:
                    proba = align_proba(proba_raw, None, n_classes)
                preds = np.argmax(proba, axis=1)
            else:
                logger.warning("Unknown model type for %s; skipping", name)
                continue
        except Exception as e:
            logger.exception("Prediction failed for %s: %s", name, e)
            continue

        metrics = compute_metrics(y_test, preds, proba, label_encoder)
        logger.info("Metrics for %s: %s", name, metrics)

        # save per-model JSON
        try:
            pjson = os.path.join(OUT_DIR, f"metrics_{name}_{TIMESTAMP}.json")
            with open(pjson, "w", encoding="utf-8") as jf:
                json.dump({"model": name, "metrics": metrics, "ts": TIMESTAMP}, jf, indent=2, ensure_ascii=False)
            logger.info("Saved %s", pjson)
        except Exception as e:
            logger.warning("Failed to save per-model JSON for %s: %s", name, e)

        # attempt DB write
        try:
            mv = f"v1_baseline_{TIMESTAMP}"
            persist_metrics(mv, "offline_baseline", metrics, notes=f"auto from {TIMESTAMP}")
        except Exception as e:
            logger.exception("DB write failed for %s: %s", name, e)

        results.append({"name": name, "preds": preds, "proba": proba, "metrics": metrics})
        csv_rows.append({
            "model": name,
            "precision": metrics.get('precision_macro'),
            "recall": metrics.get('recall_macro'),
            "f1": metrics.get('f1_macro'),
            "auc_pr": metrics.get('auc_pr_macro'),
            "auc_roc": metrics.get('auc_roc_macro'),
            "timestamp": TIMESTAMP
        })

    # aggregated CSV
    try:
        df = pd.DataFrame(csv_rows)
        csv_path = os.path.join(OUT_DIR, "exp_results.csv")
        df.to_csv(csv_path, index=False)
        logger.info("Saved CSV %s", csv_path)
    except Exception as e:
        logger.exception("Failed to save CSV: %s", e)

    # plots
    try:
        pr_path, cm_path = plot_pr_and_confusion(results, y_test, label_encoder, OUT_DIR)
        logger.info("Saved plots: PR=%s CM=%s", pr_path, cm_path)
    except Exception as e:
        logger.exception("Plotting failed: %s", e)

    logger.info("Done. Outputs in %s", OUT_DIR)


if __name__ == "__main__":
    main()
