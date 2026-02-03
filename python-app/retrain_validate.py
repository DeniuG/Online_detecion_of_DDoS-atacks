#!/usr/bin/env python3
# coding: utf-8
"""
retrain_validate_fixed.py
Усиленная версия — см. комментарии в коде. Улучшена обработка вставки в ModelMetrics: проверка IDENTITY заранее, чтобы избежать исключений.
Исправления: устранены предупреждения sklearn путем сохранения DataFrame после scaling; исправлены params для LightGBM; улучшена preprocessing.
"""
import os
import sys
import json
import pickle
from pathlib import Path
from datetime import datetime
import logging
import random
import traceback
import numpy as np
import pandas as pd
# ML libs
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
from sklearn.preprocessing import label_binarize
# db client (project-specific)
from db_client import read_query, execute, connect
# optional: for more specific exception handling (driver-specific)
try:
    import pyodbc
except Exception:
    pyodbc = None

# config
RNG = int(os.getenv("RETRAIN_RNG", "42"))
np.random.seed(RNG)
random.seed(RNG)
ENSEMBLE_MODELS_DIR = os.getenv("ENSEMBLE_MODELS_DIR", "/models")
os.makedirs(ENSEMBLE_MODELS_DIR, exist_ok=True)
OUTPUT_DIR = os.getenv("RETRAIN_OUTPUT_DIR", os.path.join(os.getcwd(), "data_retrain"))
os.makedirs(OUTPUT_DIR, exist_ok=True)
LOG_LEVEL = os.getenv("RETRAIN_LOG_LEVEL", "INFO")
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("retrain_validate")

# training params
LGBM_NUM_ROUNDS = int(os.getenv("LGBM_NUM_ROUNDS", "200"))  # corrected from XGB
LGBM_PARAMS = {
    "objective": "multiclass",
    "metric": "multi_logloss",
    "verbosity": -1,
    "random_state": RNG,  # corrected from "seed"
    "class_weight": "balanced"
}

# SQL table names (adjust if necessary)
MODEL_REGISTRY_TABLE = "ModelRegistry"
MODEL_METRICS_TABLE = "ModelMetrics"
PREDICTIONS_TABLE = "Predictions"
MODEL_VERSIONS_TABLE = "ModelVersions"


# ---------------- helpers -----------------
def safe_read_df(sql: str, params: tuple = ()):
    """
    Выполняет read_query (проектный helper) и возвращает pandas.DataFrame.
    Корректно обрабатывает list[dict], list[tuple] и None.
    При неудаче — возвращает пустой DataFrame.
    """
    try:
        rows = read_query(sql, params) if params else read_query(sql)
    except Exception as e:
        logger.exception("read_query failed: %s", e)
        return pd.DataFrame()

    if not rows:
        return pd.DataFrame()

    # rows may be list of dicts or tuples
    try:
        # if rows are dict-like
        first = rows[0]
        if isinstance(first, dict):
            df = pd.DataFrame.from_records(rows)
            return df
        # if rows are tuples: try to discover column names via top-0 query
        conn = None
        try:
            conn = connect()
            cur = conn.cursor()
            cur.execute("SELECT TOP 0 * FROM WindowFeaturesExtended")
            cols = [c[0] for c in cur.description] if cur.description else None
            cur.close()
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass
        if cols and isinstance(rows[0], (list, tuple)) and len(cols) == len(rows[0]):
            return pd.DataFrame(rows, columns=cols)
        # fallback: just build DataFrame from tuples
        return pd.DataFrame(rows)
    except Exception as e:
        logger.exception("safe_read_df: failed to construct DataFrame: %s", e)
        try:
            return pd.DataFrame(rows)
        except Exception:
            return pd.DataFrame()


def register_model_candidate(version: str, artifact_path: str, notes: str = None):
    ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    try:
        sql_ins = f"""
        IF NOT EXISTS (SELECT 1 FROM {MODEL_REGISTRY_TABLE} WHERE Version = ?)
            INSERT INTO {MODEL_REGISTRY_TABLE} (Version, ArtifactPath, Status, CreatedTs, Notes) VALUES (?, ?, ?, ?, ?);
        ELSE
            UPDATE {MODEL_REGISTRY_TABLE} SET ArtifactPath = ?, Status = ?, CreatedTs = ?, Notes = ? WHERE Version = ?;
        """
        params = (
            version, version, artifact_path, 'candidate', ts, notes or '',
            artifact_path, 'candidate', ts, notes or '', version
        )
        execute(sql_ins, params)
        logger.info("Registered candidate version %s into %s", version, MODEL_REGISTRY_TABLE)
    except Exception as e:
        errstr = str(e)
        logger.exception("Failed to register model candidate: %s", e)
        try:
            fallback_fname = os.path.join(OUTPUT_DIR, f"failed_model_registry_{datetime.utcnow().strftime('%Y%m%d')}.json")
            entry = {"version": version, "artifact_path": artifact_path, "notes": notes, "ts": ts, "error": errstr}
            existing = []
            if os.path.exists(fallback_fname):
                with open(fallback_fname, "r", encoding="utf-8") as f:
                    existing = json.load(f) or []
            if not any(d['version'] == version for d in existing):
                existing.append(entry)
            with open(fallback_fname, "w", encoding="utf-8") as f:
                json.dump(existing, f, ensure_ascii=False, indent=2)
            logger.warning("Wrote fallback registry entry to %s", fallback_fname)
        except Exception:
            logger.exception("Failed to write fallback registry entry")
        # registration failure is non-fatal here


def column_is_identity(conn, table_name: str, column_name: str, schema: str = 'dbo') -> bool:
    try:
        cur = conn.cursor()
        q = f"SELECT COLUMNPROPERTY(OBJECT_ID('{schema}.{table_name}'), '{column_name}', 'IsIdentity')"
        cur.execute(q)
        row = cur.fetchone()
        cur.close()
        if row and row[0] is not None:
            return int(row[0]) == 1
    except Exception:
        logger.debug("Failed to detect identity property for %s.%s", table_name, column_name)
    return False


def find_sequence_for_table(conn, table_name: str) -> tuple:
    try:
        cur = conn.cursor()
        like_pattern = f"%{table_name}%"
        cur.execute("SELECT SCHEMA_NAME(schema_id) AS seq_schema, name FROM sys.sequences WHERE name LIKE ?", (like_pattern,))
        row = cur.fetchone()
        cur.close()
        if row and row[0] and row[1]:
            return row[0], row[1]
    except Exception:
        logger.debug("Failed to query sys.sequences for %s", table_name)
    return None, None


def generate_next_id_for_modelmetrics(conn) -> int:
    cur = conn.cursor()
    try:
        seq_schema, seq_name = find_sequence_for_table(conn, MODEL_METRICS_TABLE)
        if seq_name:
            try:
                fq = f"{seq_schema}.{seq_name}"
                cur.execute(f"SELECT NEXT VALUE FOR {fq}")
                row = cur.fetchone()
                if row and row[0] is not None:
                    return int(row[0])
            except Exception as e_seq:
                logger.debug("Sequence %s.%s exists but NEXT VALUE FOR failed: %s", seq_schema, seq_name, e_seq)

        # fallback: MAX + 1 with table lock
        cur.execute(f"SELECT ISNULL(MAX(ModelMetricsID), 0) + 1 FROM dbo.{MODEL_METRICS_TABLE} WITH (TABLOCKX)")
        row = cur.fetchone()
        if row and row[0] is not None:
            return int(row[0])
        raise RuntimeError("Failed to compute next id via MAX()")
    finally:
        try:
            cur.close()
        except Exception:
            pass


def ensure_model_version_exists(conn, version: str, ts: str) -> bool:
    cur = None
    try:
        cur = conn.cursor()
        cur.execute(f"SELECT 1 FROM dbo.{MODEL_VERSIONS_TABLE} WHERE ModelVersion = ?", (version,))
        if cur.fetchone():
            cur.close()
            return True
    except Exception:
        pass

    logger.info("ModelVersion %s not found in %s — attempting to create a minimal row.", version, MODEL_VERSIONS_TABLE)
    try:
        if cur:
            try:
                cur.close()
            except Exception:
                pass
        cur = conn.cursor()
        schema = 'dbo'
        cur.execute("""
            SELECT c.COLUMN_NAME, c.DATA_TYPE
            FROM INFORMATION_SCHEMA.COLUMNS c
            WHERE c.TABLE_SCHEMA = ? AND c.TABLE_NAME = ?
            ORDER BY c.ORDINAL_POSITION
        """, (schema, MODEL_VERSIONS_TABLE))
        cols = cur.fetchall()
        if not cols:
            logger.warning("No columns discovered for %s — aborting create", MODEL_VERSIONS_TABLE)
            cur.close()
            return False
        insert_cols = []
        params = []
        for cname, dtype in cols:
            if column_is_identity(conn, MODEL_VERSIONS_TABLE, cname, schema=schema):
                continue
            if cname.lower() == 'modelversion':
                insert_cols.append(cname)
                params.append(version)
                continue
            if cname.lower() in ('createdts', 'created_at', 'created', 'ts'):
                insert_cols.append(cname)
                params.append(ts)
                continue
            if cname.lower() in ('status', 'state'):
                insert_cols.append(cname)
                params.append('candidate')
                continue
            if dtype in ('int', 'bigint', 'smallint', 'tinyint'):
                insert_cols.append(cname)
                params.append(0)
            elif dtype in ('decimal', 'numeric', 'float', 'real', 'money'):
                insert_cols.append(cname)
                params.append(0.0)
            elif dtype in ('datetime', 'datetime2', 'smalldatetime', 'date', 'timestamp'):
                insert_cols.append(cname)
                params.append(ts)
            else:
                insert_cols.append(cname)
                params.append('')
        if not insert_cols:
            logger.warning("No writable columns found for %s — aborting create", MODEL_VERSIONS_TABLE)
            cur.close()
            return False
        sql_ins = f"INSERT INTO dbo.{MODEL_VERSIONS_TABLE} ({', '.join(insert_cols)}) VALUES ({', '.join(['?'] * len(insert_cols))})"
        cur.execute(sql_ins, tuple(params))
        conn.commit()
        cur.close()
        logger.info("Created minimal ModelVersions row for %s", version)
        return True
    except Exception as e:
        logger.exception("Failed to create minimal ModelVersions row for %s: %s", version, e)
        try:
            fallback_fname = os.path.join(OUTPUT_DIR, "failed_model_versions.json")
            entry = {"version": version, "ts": ts, "status": "candidate", "error": str(e)}
            existing = []
            if os.path.exists(fallback_fname):
                with open(fallback_fname, "r", encoding="utf-8") as f:
                    existing = json.load(f) or []
            if not any(d['version'] == version for d in existing):
                existing.append(entry)
            with open(fallback_fname, "w", encoding="utf-8") as f:
                json.dump(existing, f, ensure_ascii=False, indent=2)
            logger.warning("Wrote fallback ModelVersions entry to %s", fallback_fname)
        except Exception:
            logger.exception("Failed to write fallback ModelVersions entry")
        try:
            conn.rollback()
        except Exception:
            pass
        try:
            if cur:
                cur.close()
        except Exception:
            pass
        return False


def persist_metrics_to_modelmetrics_via_predictions(version: str, precision: float, recall: float, f1: float, auc: float, notes: str = None):
    """
    Insert metrics via a helper Predictions row to satisfy FK constraints.
    Returns (True, None) on success, (False, error_message) on failure.
    Улучшено: проверка IDENTITY для ModelMetricsID заранее, чтобы избежать исключения.
    """
    conn = None
    cur = None
    pred_id = None
    try:
        conn = connect()
        try:
            conn.autocommit = False
        except Exception:
            pass
        cur = conn.cursor()

        # 0) find a helper WindowFeaturesID
        helper_wf_id = None
        try:
            cur.execute("SELECT TOP (1) WindowFeaturesID FROM WindowFeatures ORDER BY WindowFeaturesID DESC")
            row = cur.fetchone()
            if row and row[0] is not None:
                helper_wf_id = int(row[0])
        except Exception as e:
            logger.debug("Failed to query WindowFeatures for helper id: %s", e)
            helper_wf_id = None

        if helper_wf_id is None:
            return False, "No existing WindowFeaturesID available for helper Predictions row; fallback required."

        ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        try:
            sql_pred = f"""
            INSERT INTO {PREDICTIONS_TABLE} (
                WindowFeaturesID,
                Ts,
                PredictionLabel,
                PredictionProbPredicted,
                PredictionProbAttack,
                PredictionProbaJson,
                ConformalPvalue,
                FinalLabel,
                Latency_ms
            ) OUTPUT INSERTED.PredictionsID VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """
            params_pred = (helper_wf_id, ts, 'validation_candidate', None, None, None, 0.0, 'validation_candidate', 0.0)
            cur.execute(sql_pred, params_pred)
            row = cur.fetchone()
            conn.commit()
            if row and row[0] is not None:
                pred_id = int(row[0])
        except Exception as e_pred:
            errstr = str(e_pred)
            logger.exception("Failed to insert helper Predictions row using helper_wf_id=%s: %s", helper_wf_id, e_pred)
            try:
                conn.rollback()
            except Exception:
                pass
            if '1101' in errstr or 'Could not allocate a new page' in errstr or 'insufficient disk space' in errstr.lower():
                return False, f"DB insufficient space (1101 or related): {errstr}"
            return False, f"Predictions insert failed using helper_wf_id={helper_wf_id}: {e_pred}"

        if pred_id is None:
            try:
                cur2 = conn.cursor()
                cur2.execute(f"SELECT TOP (1) PredictionsID FROM {PREDICTIONS_TABLE} WHERE WindowFeaturesID = ? AND Ts = ? ORDER BY PredictionsID DESC", (helper_wf_id, ts))
                row2 = cur2.fetchone()
                cur2.close()
                if row2 and row2[0] is not None:
                    pred_id = int(row2[0])
            except Exception as e_q:
                logger.debug("Fallback query for PredictionsID failed: %s", e_q)

        if pred_id is None:
            logger.error("Predictions insert returned no id (pred_id is None).")
            try:
                conn.close()
            except Exception:
                pass
            return False, "Predictions insert returned no id"

        # Ensure ModelVersion exists
        ok_mv = ensure_model_version_exists(conn, version, ts)
        if not ok_mv:
            try:
                conn.close()
            except Exception:
                pass
            logger.error("ModelVersions does not contain version %s and create attempt failed. Aborting.", version)
            return False, f"ModelVersions missing version {version} and create attempt failed"

        # Проверка IDENTITY для ModelMetricsID заранее
        is_identity = column_is_identity(conn, MODEL_METRICS_TABLE, 'ModelMetricsID')
        logger.debug("ModelMetricsID is IDENTITY: %s", is_identity)

        # Подготовка вставки в ModelMetrics
        scenario = "validation"
        notes_small = (notes[:250] if notes and len(notes) > 250 else (notes or ''))
        if is_identity:
            sql_mm = f"""
            INSERT INTO {MODEL_METRICS_TABLE}
            (PredictionsID, ModelVersion, Ts, Scenario, Precision, Recall, F1, AucPR, Notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            params_mm = (pred_id, version, ts, scenario, precision, recall, f1, auc, notes_small)
        else:
            next_id = generate_next_id_for_modelmetrics(conn)
            sql_mm = f"""
            INSERT INTO {MODEL_METRICS_TABLE}
            (ModelMetricsID, PredictionsID, ModelVersion, Ts, Scenario, Precision, Recall, F1, AucPR, Notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
            params_mm = (next_id, pred_id, version, ts, scenario, precision, recall, f1, auc, notes_small)

        # Выполнение вставки
        try:
            cur.execute(sql_mm, params_mm)
            conn.commit()
            mm_id_str = f"ModelMetricsID={next_id} " if not is_identity else ""
            logger.info("Inserted validation metrics into %s (%sPredictionsID=%s)", MODEL_METRICS_TABLE, mm_id_str, pred_id)
            return True, None
        except Exception as e_mm:
            errstr = str(e_mm)
            logger.exception("Failed to insert into ModelMetrics: %s", e_mm)
            if '1101' in errstr or 'Could not allocate a new page' in errstr or 'insufficient disk space' in errstr.lower():
                return False, f"DB insufficient space while inserting ModelMetrics: {errstr}"
            try:
                cur.execute(f"DELETE FROM {PREDICTIONS_TABLE} WHERE PredictionsID = ?", (pred_id,))
                conn.commit()
            except Exception:
                logger.debug("Failed to cleanup helper Predictions row (non-critical).")
            return False, f"ModelMetrics insert failed: {e_mm}"

    except Exception as e:
        logger.exception("persist_metrics_to_modelmetrics_via_predictions failed (outer): %s", e)
        return False, str(e)
    finally:
        try:
            if cur:
                cur.close()
        except Exception:
            pass
        try:
            if conn:
                conn.close()
        except Exception:
            pass


def fallback_persist_local(version: str, precision: float, recall: float, f1: float, auc: float, notes: str = None):
    out = {
        "version": version,
        "ts": datetime.utcnow().isoformat(),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "notes": notes
    }
    fname = os.path.join(OUTPUT_DIR, f"failed_model_metrics_{datetime.utcnow().strftime('%Y%m%d')}.json")
    try:
        if os.path.exists(fname):
            with open(fname, "r", encoding="utf-8") as f:
                existing = json.load(f)
        else:
            existing = []
    except Exception:
        existing = []
    if not any(d['version'] == version for d in existing):
        existing.append(out)
    try:
        with open(fname, "w", encoding="utf-8") as f:
            json.dump(existing, f, ensure_ascii=False, indent=2)
        logger.warning("Saved fallback validation metrics to %s", fname)
    except Exception as e:
        logger.exception("Failed to save fallback metrics locally: %s", e)


# ---------------- main pipeline -----------------
def main(window_days: int = 30, min_f1_promote: float = None):
    logger.info("Retrain+Validate pipeline started")
    # 1. load raw data
    try:
        df = safe_read_df("SELECT * FROM WindowFeaturesExtended")
        if df.empty:
            logger.error("No rows returned from WindowFeaturesExtended - abort")
            return 2
        logger.info("Loaded %d rows, %d cols from WindowFeaturesExtended", len(df), len(df.columns))
    except Exception as e:
        logger.exception("Failed to read WindowFeaturesExtended: %s", e)
        return 3

    # 2. preprocessing
    try:
        df = df.drop_duplicates().copy()
        if 'WindowStart' in df.columns:
            df['WindowStart'] = pd.to_datetime(df['WindowStart'], errors='coerce')
        if 'Label' not in df.columns:
            logger.error("Column 'Label' not present in WindowFeaturesExtended - abort")
            return 4
        df = df.dropna(subset=['Label'])
        df['Label'] = df['Label'].astype(str).str.strip().str.lower()
        df['Label'] = df['Label'].replace({'udp-lag': 'udp_lag', 'udplag': 'udp_lag', 'webddos': 'webddos'})
        if ('Bps' in df.columns) and ('Pps' in df.columns):
            df['bytes_per_pkt'] = pd.to_numeric(df['Bps'], errors='coerce') / pd.to_numeric(df['Pps'], errors='coerce').replace(0, np.nan)
            df['bytes_per_pkt'] = df['bytes_per_pkt'].fillna(0.0).replace([np.inf, -np.inf], 0.0)  # added inf handling
        if 'WindowStart' in df.columns:
            df = df.sort_values('WindowStart').reset_index(drop=True)
            for col in ['Bps', 'Pps', 'FlowCount']:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
                    for w in [3, 5]:
                        df[f'{col}_roll_mean_{w}'] = df[col].rolling(window=w, min_periods=1).mean().fillna(0.0)
                        df[f'{col}_roll_std_{w}'] = df[col].rolling(window=w, min_periods=1).std().fillna(0.0)
                        df[f'{col}_roll_mean_{w}'] = df[f'{col}_roll_mean_{w}'].replace([np.inf, -np.inf], 0.0)  # added
                        df[f'{col}_roll_std_{w}'] = df[f'{col}_roll_std_{w}'].replace([np.inf, -np.inf], 0.0)
            if 'Bps' in df.columns:
                for p in (10, 50, 90):
                    df[f'Bps_roll_pct_{p}'] = df['Bps'].rolling(window=5, min_periods=1).apply(lambda x: np.percentile(x, p) if len(x) > 0 else 0.0).fillna(0.0)
        if {'DistinctDstIPs', 'DistinctSrcIPs'}.issubset(df.columns):
            df['DistinctDstPerSrc_guess'] = df['DistinctDstIPs'] / df['DistinctSrcIPs'].replace(0, 1)
            df['DistinctDstPerSrc_guess'] = df['DistinctDstPerSrc_guess'].fillna(0.0).replace([np.inf, -np.inf], 0.0)
        if {'TopDstPortCount', 'TotalDstPortFlows'}.issubset(df.columns):
            df['TopDstPortRatio'] = df['TopDstPortCount'] / df['TotalDstPortFlows'].replace(0, 1)
            df['TopDstPortRatio'] = df['TopDstPortRatio'].fillna(0.0).replace([np.inf, -np.inf], 0.0)
        for c in df.columns:
            if c in ['Label', 'WindowStart']:
                continue
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.fillna(0.0)
        logger.info("Preprocessing complete, final shape: %s", df.shape)
    except Exception as e:
        logger.exception("Preprocessing failed: %s", e)
        return 5

    # 3. split
    try:
        y = df['Label']
        X = df.drop(columns=['Label'])
        if 'WindowFeaturesID' in df.columns:
            wf_ids_all = df['WindowFeaturesID'].astype(int).values
        else:
            wf_ids_all = df.index.astype(int).values
        for tcol in ["WindowEnd", "WindowStart", "WindowFeaturesID"]:
            if tcol in X.columns:
                X = X.drop(columns=[tcol])
        const_cols = [c for c in X.columns if X[c].nunique() <= 1]
        if const_cols:
            X = X.drop(columns=const_cols)
            logger.info("Dropped constant columns: %s", const_cols)
        labels = y.values
        unique_labels = pd.Series(labels).unique()
        train_idx = []
        test_idx = []
        rng = np.random.RandomState(RNG)
        for lab in unique_labels:
            inds = np.where(labels == lab)[0]
            n = len(inds)
            if n <= 1:
                train_idx.extend(inds.tolist())
                continue
            test_count = max(1, int(np.floor(0.2 * n)))
            perm = rng.permutation(inds)
            test_inds = perm[:test_count]
            train_inds = perm[test_count:]
            if len(train_inds) == 0 and len(test_inds) > 0:
                train_inds = test_inds[:1]
                test_inds = test_inds[1:]
            train_idx.extend(train_inds.tolist())
            test_idx.extend(test_inds.tolist())
        train_idx = np.array(sorted(train_idx))
        test_idx = np.array(sorted(test_idx))
        X_train = X.iloc[train_idx].copy()
        X_test = X.iloc[test_idx].copy()
        wf_ids_test = wf_ids_all[test_idx].astype(int)
        wf_ids_train = wf_ids_all[train_idx].astype(int)
        y_train_raw = y.iloc[train_idx].copy()
        y_test_raw = y.iloc[test_idx].copy()
        logger.info("Split completed: train=%d test=%d", len(X_train), len(X_test))
    except Exception as e:
        logger.exception("Split failed: %s", e)
        return 6

    # 4. encoding & numeric selection
    try:
        label_encoder = LabelEncoder()
        label_encoder.fit(y)
        y_train_enc = label_encoder.transform(y_train_raw)
        y_test_enc = label_encoder.transform(y_test_raw)
        n_classes = len(label_encoder.classes_)
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        X_train = X_train[numeric_cols].astype(float)
        X_test = X_test[numeric_cols].astype(float)
        feature_names = numeric_cols
        logger.info("Using %d numeric features, %d classes", len(feature_names), n_classes)
    except Exception as e:
        logger.exception("Label encoding / numeric selection failed: %s", e)
        return 7

    # 5. scaling (keep as DataFrame to avoid sklearn warnings)
    try:
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_names, index=X_train.index)
        X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_names, index=X_test.index)
    except Exception as e:
        logger.exception("Scaling failed: %s", e)
        return 9

    # 6. train
    try:
        bst = lgb.LGBMClassifier(**LGBM_PARAMS, num_class=n_classes, n_estimators=LGBM_NUM_ROUNDS)
        bst.fit(X_train_scaled, y_train_enc, eval_set=[(X_test_scaled, y_test_enc)])
        proba_test = bst.predict_proba(X_test_scaled)
        preds_test = bst.predict(X_test_scaled)
        precision = float(precision_score(y_test_enc, preds_test, average='macro', zero_division=0))
        recall = float(recall_score(y_test_enc, preds_test, average='macro', zero_division=0))
        f1 = float(f1_score(y_test_enc, preds_test, average='macro', zero_division=0))
        y_test_bin = label_binarize(y_test_enc, classes=np.arange(n_classes))
        auc_pr = float(average_precision_score(y_test_bin, proba_test, average='macro')) if y_test_bin.size > 0 else float('nan')
        auc_roc = float(roc_auc_score(y_test_enc, proba_test, multi_class='ovr')) if proba_test.shape[1] > 1 else float('nan')
        auc = auc_pr
        logger.info("Validation metrics: precision=%.4f recall=%.4f f1=%.4f auc_pr=%.4f auc_roc=%.4f", precision, recall, f1, auc_pr, auc_roc)
    except Exception as e:
        logger.exception("Training failed: %s", e)
        return 10

    # 7. save artifacts
    try:
        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        version = f"lgb_cand_{timestamp}"
        art_model_path = os.path.join(ENSEMBLE_MODELS_DIR, f"{version}.lgb")
        # save model
        try:
            bst.booster_.save_model(art_model_path)
        except Exception:
            # fallback for scikit-learn wrapper
            with open(os.path.join(ENSEMBLE_MODELS_DIR, f"{version}_skl.pkl"), "wb") as f:
                pickle.dump(bst, f)
            art_model_path = os.path.join(ENSEMBLE_MODELS_DIR, f"{version}_skl.pkl")
        meta_path = os.path.join(ENSEMBLE_MODELS_DIR, f"{version}_meta.pkl")
        with open(meta_path, "wb") as f:
            pickle.dump({
                "scaler": scaler,
                "label_encoder": label_encoder,
                "feature_names": feature_names,
                "wf_ids_train": wf_ids_train.tolist(),
                "wf_ids_test": wf_ids_test.tolist()
            }, f)
        logger.info("Saved model to %s and meta to %s", art_model_path, meta_path)
    except Exception as e:
        logger.exception("Failed to save artifacts: %s", e)
        return 11

    # 8. register candidate
    try:
        notes = json.dumps({"precision": precision, "recall": recall, "f1": f1, "auc_pr": auc_pr, "auc_roc": auc_roc})
        register_model_candidate(version, os.path.abspath(art_model_path), notes=notes)
    except Exception as e:
        logger.exception("Failed to register model candidate: %s", e)

    # 9. persist metrics
    try:
        ok, err = persist_metrics_to_modelmetrics_via_predictions(version, precision, recall, f1, auc, notes=notes)
        if not ok:
            logger.warning("Persist to ModelMetrics failed -> fallback local persist: %s", err)
            fallback_persist_local(version, precision, recall, f1, auc, notes=notes)
    except Exception as e:
        logger.exception("Unexpected error while persisting metrics to ModelMetrics: %s", e)
        fallback_persist_local(version, precision, recall, f1, auc, notes=notes)

    logger.info("Retrain+Validate finished for version=%s", version)
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception as e:
        logger.exception("Unhandled exception in main: %s\n%s", e, traceback.format_exc())
        exit_code = 255
    sys.exit(exit_code)