# inference_conformal.py (updated)
import os
import json
import pickle
import logging
from datetime import datetime
from typing import Optional, List, Tuple, Any, Dict
import warnings
import numpy as np
import pandas as pd
import ast

from conformal.icp import InductiveConformalPredictor
import db_client

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("inference_conformal")

# Config
OUTPUT_DIR = "/data_py"
SPLIT_PKL = os.path.join(OUTPUT_DIR, "train_test_split.pkl")
MODEL_PATH = os.path.join(OUTPUT_DIR, "xgb_final.pkl")
CALIB_PATH = os.path.join(OUTPUT_DIR, "calib.json")
MODEL_VERSION = "xgb_final_v1"
ALPHA = 0.10

TABLE_CONFORMAL = "ConformalResults"
TABLE_PREDICTIONS = "Predictions"
TABLE_ALERTS = "Alerts"
TABLE_MODELV = "ModelVersions"
TABLE_WINDOW = "WindowFeatures"

# ---------------- Utilities ----------------
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def safe_inverse_labels(label_encoder, y_encoded):
    try:
        return label_encoder.inverse_transform(y_encoded)
    except Exception:
        try:
            return np.array([str(int(v)) for v in y_encoded])
        except Exception:
            return np.array([str(v) for v in y_encoded])

def _parse_pvals_field(pvals):
    if pvals is None:
        return {}
    if isinstance(pvals, dict):
        return pvals
    if isinstance(pvals, str):
        try:
            return json.loads(pvals)
        except Exception:
            try:
                return ast.literal_eval(pvals)
            except Exception:
                return {}
    try:
        return dict(pvals)
    except Exception:
        return {}

# ---------------- Metadata / features file helpers ----------------
def find_window_features_file(dir_path: str) -> Optional[str]:
    try:
        candidates = [
            "window_features.pkl", "window_features.parquet", "window_features.csv",
            "window_features.jsonl", "window_features.json",
            "window_features_dump.pkl", "window_features_all.pkl"
        ]
        for fn in os.listdir(dir_path):
            if fn.lower() in candidates:
                return os.path.join(dir_path, fn)
        for fn in os.listdir(dir_path):
            if 'window' in fn.lower() and 'feature' in fn.lower():
                return os.path.join(dir_path, fn)
    except Exception:
        pass
    return None

def load_window_features_file(path: str) -> Optional[pd.DataFrame]:
    if path is None or not os.path.exists(path):
        return None
    try:
        if path.endswith(".pkl") or path.endswith(".pkl.gz"):
            return pd.read_pickle(path)
        if path.endswith(".parquet"):
            return pd.read_parquet(path)
        if path.endswith(".csv") or path.endswith(".csv.gz"):
            return pd.read_csv(path)
        if path.endswith(".jsonl"):
            return pd.read_json(path, lines=True)
        if path.endswith(".json"):
            return pd.read_json(path)
    except Exception as e:
        logger.warning("Failed to load window features file '%s': %s", path, e)
    return None

# ---------------- DB schema helpers ----------------
def get_table_columns(table_name: str) -> List[str]:
    """Return list of column names for table (using INFORMATION_SCHEMA)."""
    try:
        q = f"SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME = '{table_name}' ORDER BY ORDINAL_POSITION"
        rows = db_client.read_query(q)
        cols = []
        if rows:
            for r in rows:
                if isinstance(r, dict):
                    cols.append(list(r.values())[0])
                else:
                    cols.append(r[0])
        return cols
    except Exception as e:
        logger.warning("Could not fetch columns for table %s: %s", table_name, e)
        return []

# ---------------- WindowFeatures insertion helpers ----------------
def insert_rows_into_windowfeatures(rows: List[Tuple], col_names: List[str]) -> List[int]:
    """
    Insert rows into WindowFeatures table. rows: list of tuples matching col_names order.
    Returns list of inserted WindowFeaturesID when first column is WindowFeaturesID, otherwise empty list.
    """
    if not rows:
        return []
    # safety: ensure columns string
    cols = ", ".join(col_names)
    placeholders = ", ".join(["?"] * len(col_names))
    sql = f"INSERT INTO {TABLE_WINDOW} ({cols}) VALUES ({placeholders})"
    inserted = []
    try:
        db_client.execute(sql, rows)
        # if first column is WindowFeaturesID, collect values
        try:
            if col_names and col_names[0].lower().startswith("windowfeatures"):
                inserted = [int(r[0]) for r in rows]
        except Exception:
            pass
        return inserted
    except Exception as e:
        logger.warning("Batch insert into WindowFeatures failed: %s. Falling back to per-row.", e)
        for r in rows:
            try:
                db_client.execute(sql, [r])
                try:
                    if col_names and col_names[0].lower().startswith("windowfeatures"):
                        inserted.append(int(r[0]))
                except Exception:
                    pass
            except Exception as e2:
                logger.warning("Failed insert WF row %s: %s", r, e2)
                continue
        return inserted

def insert_missing_windowfeatures_from_df(missing_ids: List[int], features_df: pd.DataFrame) -> List[int]:
    """
    Try to insert missing WindowFeatures rows using data from features_df.
    Returns list of successfully inserted WF ids.
    """
    if features_df is None or len(missing_ids) == 0:
        return []
    # detect id column
    candidates = ["WindowFeaturesID", "wf_id", "wf", "id", "windowfeaturesid", "WindowFeatures_Id"]
    id_col = None
    for c in candidates:
        if c in features_df.columns:
            id_col = c
            break
    if id_col is None:
        numeric_cols = [c for c in features_df.columns if np.issubdtype(features_df[c].dtype, np.integer)]
        if numeric_cols:
            id_col = numeric_cols[0]
    inserted_ids = []
    if id_col is None:
        logger.warning("No id column found in features_df; cannot insert detailed WF rows.")
        return inserted_ids

    table_cols = get_table_columns(TABLE_WINDOW)
    if not table_cols:
        logger.warning("Cannot determine WindowFeatures table columns; aborting detailed inserts.")
        return inserted_ids

    # prepare mapping: we'll use WindowFeaturesID plus optionally FeaturesJson or other columns if present
    use_json_col = None
    for candidate in ("FeaturesJson", "Features", "features_json", "features"):
        if candidate in table_cols:
            use_json_col = candidate
            break

    rows_to_insert = []
    for wf in missing_ids:
        try:
            matches = features_df.loc[features_df[id_col] == wf]
            if matches is None or matches.shape[0] == 0:
                continue
            rec = matches.iloc[0].to_dict()
            rec.pop(id_col, None)
            features_json = None
            try:
                features_json = json.dumps(rec, default=str, ensure_ascii=False)
            except Exception:
                features_json = json.dumps({k: str(v) for k, v in rec.items()}, ensure_ascii=False)
            # build row according to table columns
            row_vals = []
            for col in table_cols:
                if col == id_col or col.lower() == "windowfeaturesid":
                    row_vals.append(int(wf))
                elif use_json_col is not None and col == use_json_col:
                    row_vals.append(features_json)
                elif col.lower() in ("createdat", "created_at", "ts", "timestamp"):
                    # prefer current ts if column exists
                    row_vals.append(datetime.utcnow())
                else:
                    # unknown columns - set NULL
                    row_vals.append(None)
            rows_to_insert.append(tuple(row_vals))
        except Exception as e:
            logger.warning("Exception while preparing WF insert for %s: %s", wf, e)
            continue

    if not rows_to_insert:
        return []

    inserted = insert_rows_into_windowfeatures(rows_to_insert, table_cols)
    return inserted

def insert_missing_windowfeatures_minimal(missing_ids: List[int]) -> List[int]:
    """
    Try to insert minimal WindowFeatures rows: only available columns that are safe.
    Returns list of inserted ids (if WindowFeaturesID is insertable).
    """
    if not missing_ids:
        return []
    table_cols = get_table_columns(TABLE_WINDOW)
    if not table_cols:
        logger.warning("Cannot determine WindowFeatures table columns; minimal inserts aborted.")
        return []
    # prefer single-column insert if WindowFeaturesID exists as column
    id_col = None
    for c in table_cols:
        if c.lower() == "windowfeaturesid":
            id_col = c
            break
    rows = []
    col_names = []
    if id_col:
        col_names = [id_col]
        for wf in missing_ids:
            rows.append((int(wf),))
    else:
        # fallback: try to insert CreatedAt only if present
        if "CreatedAt" in table_cols or "createdat" in [c.lower() for c in table_cols]:
            # find actual case-sensitive name
            created_col = next((c for c in table_cols if c.lower() == "createdat"), None)
            col_names = [created_col]
            for wf in missing_ids:
                rows.append((datetime.utcnow(),))
        else:
            logger.warning("Table WindowFeatures lacks WindowFeaturesID and CreatedAt; cannot minimal-insert.")
            return []
    inserted = insert_rows_into_windowfeatures(rows, col_names)
    return inserted

# ---------------- mapping positional wf ids helper ----------------
def map_wf_ids_if_positional(wf_ids_test, wf_ids_all, X_train_scaled, X_test_scaled):
    """
    Detect if wf_ids_test are local positions (0..n-1) and map them to real WindowFeaturesIDs:
    - if wf_ids_all available & train_n known: return slice(wf_ids_all, train_n, train_n+test_n)
    - else try train_n + arr and train_n + arr + 1, test which has better DB match (probe)
    Otherwise return original arr.
    """
    if wf_ids_test is None:
        return None
    try:
        arr = np.asarray(wf_ids_test).astype(int)
    except Exception:
        return wf_ids_test
    test_n = X_test_scaled.shape[0] if hasattr(X_test_scaled, "shape") else (len(X_test_scaled) if X_test_scaled is not None else None)
    train_n = X_train_scaled.shape[0] if X_train_scaled is not None and hasattr(X_train_scaled, "shape") else None

    if test_n is None:
        return arr

    # Heuristic: if max < test_n -> likely positional indices within test
    if arr.size > 0 and int(arr.max()) < int(test_n) and int(arr.min()) >= 0:
        logger.info("wf_ids_test values look positional (max < %d). Attempting to map to real WF ids.", test_n)
        # if wf_ids_all provided and long enough - slice
        if wf_ids_all is not None and train_n is not None:
            try:
                wf_all_arr = np.asarray(wf_ids_all).astype(int)
                if len(wf_all_arr) >= train_n + test_n:
                    mapped = wf_all_arr[train_n:train_n + test_n].astype(int)
                    logger.info("Mapped wf_ids_test using wf_ids_all slice with train_n=%d.", train_n)
                    return mapped
            except Exception:
                pass

        # attempt cand1 = train_n + arr, cand2 = train_n + arr + 1
        if train_n is not None:
            cand1 = train_n + arr
            cand2 = train_n + arr + 1

            def existence_count(sample_ids):
                if len(sample_ids) == 0:
                    return 0
                sample = list(map(int, sample_ids[:min(100, len(sample_ids))]))
                q = "SELECT COUNT(1) as c FROM WindowFeatures WHERE WindowFeaturesID IN ({})".format(",".join(map(str, sample)))
                try:
                    r = db_client.read_query(q)
                    if not r:
                        return 0
                    first = r[0]
                    if isinstance(first, dict):
                        return int(list(first.values())[0])
                    else:
                        return int(first[0])
                except Exception:
                    return 0

            try:
                e1 = existence_count(cand1)
                e2 = existence_count(cand2)
                logger.info("Existence probe cand1=%d, cand2=%d (sample counts)", e1, e2)
                if e1 >= e2 and e1 > 0:
                    logger.info("Choosing cand1 mapping (train_n + idx).")
                    return cand1
                elif e2 > 0:
                    logger.info("Choosing cand2 mapping (train_n + idx + 1).")
                    return cand2
                else:
                    # none matched; fallback to leaving arr as-is
                    logger.info("Neither candidate mapping appears present in DB; leaving wf_ids_test unchanged.")
                    return arr
            except Exception as e:
                logger.warning("Error probing existence for candidate mappings: %s", e)
                return cand1
    return arr

# ---------------- existing helpers (DB inserts / preds / conformal / alerts) ----------------
def ensure_model_version_exists(model_version: str):
    """Ensure ModelVersions contains a row with ModelVersion; insert if missing."""
    found = False

    if hasattr(db_client, "connect"):
        conn = None
        try:
            conn = db_client.connect()
            cur = conn.cursor()
            try:
                cur.execute(f"SELECT ModelVersion FROM {TABLE_MODELV} WHERE ModelVersion = ?", (model_version,))
                r = cur.fetchone()
            except Exception:
                escaped = model_version.replace("'", "''")
                cur.execute(f"SELECT ModelVersion FROM {TABLE_MODELV} WHERE ModelVersion = '{escaped}'")
                r = cur.fetchone()
            if r:
                found = True
            else:
                ins = f"INSERT INTO {TABLE_MODELV} (ModelVersion, CreatedAt) VALUES (?, ?)"
                now = datetime.utcnow()
                try:
                    cur.execute(ins, (model_version, now))
                except Exception:
                    escaped = model_version.replace("'", "''")
                    cur.execute(f"INSERT INTO {TABLE_MODELV} (ModelVersion, CreatedAt) VALUES ('{escaped}', '{now.strftime('%Y-%m-%d %H:%M:%S')}')")
                try:
                    conn.commit()
                except Exception:
                    pass
                logger.info("Inserted ModelVersion '%s' into %s (via direct connection)", model_version, TABLE_MODELV)
                found = True
        except Exception as e:
            logger.warning("DB connect/read/insert via direct connection failed: %s", e)
        finally:
            try:
                if conn is not None:
                    conn.close()
            except Exception:
                pass

    if found:
        return

    if hasattr(db_client, "read_query"):
        try:
            escaped = model_version.replace("'", "''")
            q = f"SELECT ModelVersion FROM {TABLE_MODELV} WHERE ModelVersion = '{escaped}'"
            rows = db_client.read_query(q)
            if isinstance(rows, list) and len(rows) > 0:
                found = True
            if not found:
                now = datetime.utcnow()
                if hasattr(db_client, "execute"):
                    try:
                        db_client.execute(f"INSERT INTO {TABLE_MODELV} (ModelVersion, CreatedAt) VALUES (?, ?)", [(model_version, now)])
                        logger.info("Inserted ModelVersion '%s' into %s (via db_client.execute)", model_version, TABLE_MODELV)
                        found = True
                    except Exception:
                        ins_sql = f"INSERT INTO {TABLE_MODELV} (ModelVersion, CreatedAt) VALUES ('{escaped}', '{now.strftime('%Y-%m-%d %H:%M:%S')}')"
                        try:
                            db_client.read_query(ins_sql)
                            logger.info("Inserted ModelVersion '%s' into %s (via read_query fallback)", model_version, TABLE_MODELV)
                            found = True
                        except Exception as e:
                            logger.exception("Failed to insert ModelVersion via read_query fallback: %s", e)
                            raise
        except Exception as e:
            logger.exception("Could not query/insert ModelVersions using db_client.read_query fallback: %s", e)
            raise

    if not found:
        raise RuntimeError(f"Failed to ensure ModelVersion '{model_version}' exists and all DB methods failed.")

# NEW: helper to delete existing rows by WindowFeaturesID to avoid duplicates
def delete_rows_by_wfids(table_name: str, wf_ids: List[int], id_col: str = "WindowFeaturesID") -> int:
    """Delete rows in table_name for given wf_ids. Returns number of ids attempted."""
    if not wf_ids:
        return 0
    try:
        ids = ",".join(map(str, sorted(set(int(x) for x in wf_ids))))
    except Exception:
        ids = ",".join(map(str, wf_ids))
    sql = f"DELETE FROM {table_name} WHERE {id_col} IN ({ids})"
    try:
        if hasattr(db_client, "execute"):
            # some db_client implementations expect params list for execute; pass empty params
            db_client.execute(sql, [])
        else:
            db_client.read_query(sql)
        logger.info("Deleted rows from %s for %d WindowFeaturesID(s).", table_name, len(ids.split(",")))
        return len(ids.split(","))
    except Exception as e:
        logger.warning("Failed to delete rows from %s for WF ids: %s (error: %s). Continuing without deletion.", table_name, ids, e)
        return 0


def prepare_predictions_rows(df_results: pd.DataFrame) -> Tuple[List[Tuple[Any,...]], List[int]]:
    rows = []
    indices = []
    for idx, row in df_results.iterrows():
        wf = None
        for candidate in ("WindowFeaturesID", "wf_id", "wf", "WindowFeatures_Id", "wfIdx"):
            if candidate in df_results.columns and pd.notnull(row.get(candidate)):
                try:
                    wf = int(row.get(candidate))
                    break
                except Exception:
                    wf = None
        if wf is None:
            try:
                maybe_idx = df_results.index[idx]
                if isinstance(maybe_idx, (int, np.integer)) and not pd.isna(maybe_idx):
                    wf = int(maybe_idx)
            except Exception:
                pass

        if wf is None:
            continue

        ts = datetime.utcnow()
        pred_label = str(row.get("predicted")) if pd.notnull(row.get("predicted")) else None
        pred_prob = float(row.get("pred_prob")) if pd.notnull(row.get("pred_prob")) else None
        pvals = row.get("p_values")
        pvals_obj = _parse_pvals_field(pvals)
        conformal_pv = None
        if isinstance(pvals_obj, dict) and len(pvals_obj) > 0:
            try:
                conformal_pv = float(max([float(v) for v in pvals_obj.values()]))
            except Exception:
                conformal_pv = None

        final_label = str(row.get("final_label")) if pd.notnull(row.get("final_label")) else None
        latency_ms = float(row.get("latency_ms")) if 'latency_ms' in row.index and pd.notnull(row.get("latency_ms")) else None

        rows.append((wf, ts, pred_label, pred_prob, conformal_pv, final_label, latency_ms))
        indices.append(idx)
    return rows, indices

def get_next_ids(table: str, id_col: str, count: int) -> List[int]:
    q = f"SELECT ISNULL(MAX({id_col}), 0) AS m FROM {table}"
    maxid = 0
    try:
        res = db_client.read_query(q)
        if isinstance(res, list) and len(res) > 0:
            first = res[0]
            if isinstance(first, dict):
                maxid = int(first.get('m') or list(first.values())[0] or 0)
            else:
                maxid = int(first[0] or 0)
        else:
            if hasattr(db_client, "connect"):
                conn = None
                try:
                    conn = db_client.connect()
                    cur = conn.cursor()
                    cur.execute(q)
                    r = cur.fetchone()
                    if r:
                        maxid = int(r[0] or 0)
                finally:
                    try:
                        if conn:
                            conn.close()
                    except Exception:
                        pass
    except Exception as e:
        logger.warning("get_next_ids read_query failed: %s", e)
        try:
            conn = db_client.connect()
            cur = conn.cursor()
            cur.execute(q)
            r = cur.fetchone()
            conn.close()
            if r:
                maxid = int(r[0] or 0)
        except Exception as e2:
            logger.warning("get_next_ids direct DB fallback failed: %s", e2)
            maxid = 0

    return [maxid + i for i in range(1, count + 1)]


def insert_predictions_bulk(pred_rows: List[Tuple], assigned_ids: List[int]):
    if len(pred_rows) == 0:
        logger.info("No Predictions to insert.")
        return []

    insert_sql = f"""
    INSERT INTO {TABLE_PREDICTIONS}
      (PredictionsID, WindowFeaturesID, Ts, PredictionLabel, PredictionProb, ConformalPvalue, FinalLabel, Latency_ms)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    params = []
    for pid, row in zip(assigned_ids, pred_rows):
        wf, ts, pred_label, pred_prob, conformal_pv, final_label, latency_ms = row
        params.append((int(pid), int(wf), ts, pred_label, pred_prob, conformal_pv, final_label, latency_ms))

    try:
        logger.info("Inserting %d Prediction rows into %s (batch)", len(params), TABLE_PREDICTIONS)
        db_client.execute(insert_sql, params)
        logger.info("Inserted predictions (batch).")
        return assigned_ids
    except Exception as e:
        logger.warning("Batch insert failed: %s. Falling back to per-row insert to skip problematic rows.", e)
        inserted_ids = []
        for p in params:
            try:
                db_client.execute(insert_sql, [p])
                inserted_ids.append(int(p[0]))
            except Exception as e2:
                logger.warning("Skipping single Prediction insert for PredictionsID=%s, WindowFeaturesID=%s due to error: %s", p[0], p[1], e2)
                continue
        logger.info("Inserted %d/%d predictions after per-row fallback.", len(inserted_ids), len(params))
        return inserted_ids


def prepare_conformal_rows(df_results: pd.DataFrame, model_version: str, alpha: float) -> List[Tuple]:
    rows = []
    for idx, row in df_results.iterrows():
        wf = None
        for candidate in ("WindowFeaturesID", "wf_id", "wf"):
            if candidate in df_results.columns and pd.notnull(row.get(candidate)):
                try:
                    wf = int(row.get(candidate))
                    break
                except Exception:
                    wf = None
        if wf is None:
            continue

        true_label = row.get("true_label", None)
        predicted_label = row.get("predicted", None)
        final_label = row.get("final_label", None)
        pred_prob = float(row.get("pred_prob")) if pd.notnull(row.get("pred_prob")) else None
        pvals = row.get("p_values")
        pvals_obj = _parse_pvals_field(pvals)
        try:
            pvals_json = json.dumps(pvals_obj, ensure_ascii=False) if pvals_obj is not None else None
        except Exception:
            pvals_json = None
        notes = None
        rows.append((wf, model_version, true_label, predicted_label, final_label, pred_prob, pvals_json, float(alpha), notes))
    return rows


def insert_conformal_bulk(rows: List[Tuple]):
    if len(rows) == 0:
        logger.info("No ConformalResults rows to insert.")
        return
    insert_sql = f"""
    INSERT INTO {TABLE_CONFORMAL}
      (WindowFeaturesID, ModelVersion, TrueLabel, PredictedLabel, FinalLabel, PredictionProbability, PValues, Alpha, Notes)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    logger.info("Inserting %d rows into %s (attempting batch)", len(rows), TABLE_CONFORMAL)
    try:
        db_client.execute(insert_sql, rows)
        logger.info("Inserted ConformalResults rows (batch).")
        return
    except Exception as e:
        logger.warning("Batch insert ConformalResults failed: %s. Falling back to per-row insertion.", e)

    inserted = 0
    for r in rows:
        try:
            db_client.execute(insert_sql, [r])
            inserted += 1
        except Exception as e:
            msg = str(e)
            if 'FOREIGN KEY' in msg or '547' in msg or 'FK_ConformalResults_WindowFeatures' in msg:
                logger.warning("Skipping ConformalResults insert for WindowFeaturesID=%s due to FK error: %s", r[0], e)
                continue
            logger.warning("Skipping ConformalResults insert for WindowFeaturesID=%s due to error: %s", r[0], e)
            continue
    logger.info("Inserted %d/%d ConformalResults rows after per-row fallback.", inserted, len(rows))


def prepare_alert_rows(df_results: pd.DataFrame, idx_to_predictionid: dict) -> Tuple[List[Tuple], int]:
    alert_rows = []
    skipped = 0
    alert_ids = get_next_ids(TABLE_ALERTS, "AlertID", 1)
    start_alert_id = alert_ids[0] if alert_ids else 1
    next_alert_id = start_alert_id

    for idx, row in df_results.iterrows():
        final_label = str(row.get("final_label") or "").strip().lower()
        if final_label == "" or final_label == "benign":
            continue
        wf = None
        for candidate in ("WindowFeaturesID", "wf_id", "wf"):
            if candidate in df_results.columns and pd.notnull(row.get(candidate)):
                try:
                    wf = int(row.get(candidate))
                    break
                except Exception:
                    wf = None

        pred_id = idx_to_predictionid.get(idx, None)
        if wf is None or pred_id is None:
            logger.warning("Skipping alert for idx=%s: missing WindowFeaturesID or PredictionsID (wf=%s, pred_id=%s)", idx, wf, pred_id)
            skipped += 1
            continue

        ts = datetime.utcnow()
        severity = "high"
        message = f"Conformal alert (final={row.get('final_label')}, pred={row.get('predicted')}, prob={row.get('pred_prob')})"
        handled = 0
        alert_rows.append((int(next_alert_id), int(wf), int(pred_id), ts, severity, str(message)[:255], handled))
        next_alert_id += 1

    return alert_rows, skipped


def get_existing_windowfeatures(wf_ids: List[int]) -> set:
    if not wf_ids:
        return set()
    ids = list(map(int, wf_ids))
    existing = set()
    chunk_size = 1000
    for i in range(0, len(ids), chunk_size):
        chunk = ids[i:i+chunk_size]
        q = f"SELECT WindowFeaturesID FROM {TABLE_WINDOW} WHERE WindowFeaturesID IN ({','.join(str(x) for x in chunk)})"
        try:
            rows = db_client.read_query(q)
            if not rows:
                continue
            for r in rows:
                if isinstance(r, dict):
                    val = list(r.values())[0]
                else:
                    val = r[0]
                try:
                    existing.add(int(val))
                except Exception:
                    pass
        except Exception as e:
            logger.warning("Could not query WindowFeatures existence for chunk (len=%d): %s. Falling back to optimistic insert.", len(chunk), e)
            return set()
    return existing

def safe_align_and_check(X, feature_names, model):
    """
    Try to align X to model feature order and validate shape.
    Returns numpy array ready for model.predict_proba or raises ValueError with an informative message.
    """
    if X is None:
        return X

    # try to extract expected feature names from model
    model_fnames = None
    try:
        booster = getattr(model, "get_booster", lambda: None)()
        if booster is not None:
            model_fnames = getattr(booster, "feature_names", None)
    except Exception:
        model_fnames = None

    if model_fnames is None:
        model_fnames = getattr(model, "feature_names", None)

    n_expected = getattr(model, "n_features_in_", None)
    if n_expected is None and model_fnames is not None:
        n_expected = len(model_fnames)

    # ensure X is numpy 2D array
    X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    # If we have explicit model feature names, prefer align_X_to_model (which will raise if missing names)
    if model_fnames is not None:
        # align_X_to_model expects feature_names param; if None but X is DataFrame, use its columns
        fnames = feature_names
        if fnames is None and isinstance(X, pd.DataFrame):
            fnames = list(X.columns)
        try:
            X_aligned = align_X_to_model(X, fnames, model)
            X_aligned = np.asarray(X_aligned)
        except Exception as e:
            raise ValueError(f"Failed to align X to model feature names: {e}")
        # final check
        if n_expected is not None and X_aligned.ndim == 2 and X_aligned.shape[1] != n_expected:
            raise ValueError(f"After alignment model expects {n_expected} features but aligned X has {X_aligned.shape[1]}")
        return X_aligned

    # No explicit model feature names available. Use n_features_in_ if present.
    if n_expected is not None:
        if X_arr.ndim == 2 and X_arr.shape[1] == n_expected:
            return X_arr
        # if more columns than expected, try to trim (best-effort) with a warning
        if X_arr.ndim == 2 and X_arr.shape[1] > n_expected:
            logger.warning("X has %d columns but model expects %d. Trimming extra columns (best-effort).",
                           X_arr.shape[1], n_expected)
            return X_arr[:, :n_expected]
        # if fewer columns, raise
        if X_arr.ndim == 2 and X_arr.shape[1] < n_expected:
            raise ValueError(f"X has {X_arr.shape[1]} columns but model expects {n_expected}; cannot auto-expand.")
    # fallback: can't determine expected shape
    return X_arr

class ModelWrapper:
    def __init__(self, inner_model, classes_list, feature_names=None):
        self.inner = inner_model
        self.classes_ = np.array([str(c) for c in classes_list])
        self.feature_names = feature_names

    def predict_proba(self, X):
        # Use safe_align_and_check to ensure shape correctness before delegating to underlying model
        try:
            X_arr = safe_align_and_check(X, self.feature_names, self.inner)
        except Exception as e:
            # if alignment fails here, it's critical: log and re-raise so caller can handle.
            logger.exception("ModelWrapper safe alignment failed: %s", e)
            raise
        return self.inner.predict_proba(X_arr)

# ---------------- Main flow ----------------
def main():
    if not os.path.exists(SPLIT_PKL):
        logger.error("Split pickle not found: %s", SPLIT_PKL)
        return
    split_obj = load_pickle(SPLIT_PKL)

    X_train_scaled = X_test_scaled = y_train = y_test = label_encoder = scaler = feature_names = None
    wf_ids_test = None
    wf_ids_all = None
    test_index = None

    logger.info("Inspecting split pickle for candidate WindowFeaturesID and test indices...")
    # discovery logic (same robust logic as before)
    def safe_get(d: dict, *keys):
        for k in keys:
            if k in d:
                v = d[k]
                if v is not None:
                    return v
        return None

        # --- Use safe_get instead of 'or' chains that break on numpy arrays ---

    if isinstance(split_obj, dict):
        logger.info("Split pickle is dict with keys: %s", list(split_obj.keys()))
        X_train_scaled = safe_get(split_obj, "X_train_scaled", "X_train", "X_train_raw")
        X_test_scaled = safe_get(split_obj, "X_test_scaled", "X_test", "X_test_raw")
        y_train = safe_get(split_obj, "y_train", "y")
        y_test = safe_get(split_obj, "y_test")
        label_encoder = safe_get(split_obj, "label_encoder", "le")
        scaler = safe_get(split_obj, "scaler")
        feature_names = safe_get(split_obj, "feature_names", "features")

        # existing candidate discovery logic can continue to use split_obj,
        # but when reading candidate wf arrays use safe_get to avoid truthiness checks
        candidates_keys = [k for k in split_obj.keys() if any(s in k.lower() for s in (
            "wf", "window", "windowfeatures", "window_features", "wf_id", "wfids", "id", "ids", "index", "idx"))]
        for k in candidates_keys:
            val = split_obj.get(k)
            try:
                arr = np.asarray(val)
            except Exception:
                continue
            if arr.size == 0:
                continue
            if arr.dtype.kind in ('i', 'u'):
                if X_test_scaled is not None and arr.shape[0] == (
                X_test_scaled.shape[0] if hasattr(X_test_scaled, "shape") else len(X_test_scaled)):
                    wf_ids_test = arr.astype(int)
                    logger.info("Using key '%s' as wf_ids_test (length matches X_test).", k)
                    break
                if X_train_scaled is not None and X_test_scaled is not None:
                    total = (X_train_scaled.shape[0] if hasattr(X_train_scaled, "shape") else len(X_train_scaled)) + (
                        X_test_scaled.shape[0] if hasattr(X_test_scaled, "shape") else len(X_test_scaled))
                    if arr.shape[0] == total:
                        wf_ids_all = arr.astype(int)
                        logger.info("Using key '%s' as wf_ids_all (matches total rows = %d).", k, total)
                if arr.dtype.kind in ('i', 'u') and arr.min() >= 0:
                    if test_index is None and ("test" in k.lower() or "idx" in k.lower() or "index" in k.lower()):
                        test_index = arr.astype(int)
                        logger.info("Found candidate test index under key '%s' (len=%d).", k, arr.shape[0])

        # also try explicit keys with safe_get for wf ids (avoids using 'or' chain)
        if wf_ids_test is None:
            wf_ids_test = safe_get(split_obj, "wf_ids_test", "WindowFeaturesID_test", "window_ids_test")
        if wf_ids_all is None:
            wf_ids_all = safe_get(split_obj, "wf_ids", "WindowFeaturesID", "window_ids")
        if test_index is None:
            test_index = safe_get(split_obj, "test_index", "test_idx", "test_ids")

        try:
            # 1) Если мы нашли wf_ids_test — проверьте есть ли в нём дубликаты (это часто источник проблемы)
            if wf_ids_test is not None:
                try:
                    arr = np.asarray(wf_ids_test)
                    total_wf_ids = arr.shape[0]
                    unique_wf_ids = len(np.unique(arr))
                    if unique_wf_ids != total_wf_ids:
                        logger.warning(
                            "Discovered wf_ids_test contains duplicates: total=%d unique=%d. This may cause multiple predictions per WindowFeaturesID.",
                            total_wf_ids, unique_wf_ids)
                except Exception:
                    logger.debug("Could not evaluate wf_ids_test duplicate stats.")

            # 2) Если df_results содержит WindowFeaturesID — детерминированно дедуплицируем
            def _choose_representative_row(grp: pd.DataFrame) -> int:
                """
                Return index (from grp.index) of chosen representative row for this WF.
                Priority:
                  1) final_label != 'benign' if any -> prefer those;
                  2) max conformal p-value from p_values (if present and parseable);
                  3) max pred_prob (if present);
                  4) latest Ts (if present) else last index in group.
                """
                # prefer non-benign
                try:
                    if "final_label" in grp.columns:
                        non_ben = grp.loc[grp["final_label"].astype(str).str.lower() != "benign"]
                        if not non_ben.empty:
                            grp = non_ben
                    # compute conformal pval if p_values column exists
                    if "p_values" in grp.columns:
                        best_idx = None
                        best_val = -float("inf")
                        for i, r in grp.iterrows():
                            try:
                                pobj = _parse_pvals_field(r.get("p_values"))
                                if isinstance(pobj, dict) and pobj:
                                    pv = max([float(x) for x in pobj.values()])
                                    if pv > best_val:
                                        best_val = pv
                                        best_idx = i
                            except Exception:
                                continue
                        if best_idx is not None:
                            return best_idx
                    # fallback to pred_prob
                    if "pred_prob" in grp.columns and grp["pred_prob"].notnull().any():
                        try:
                            return grp["pred_prob"].astype(float).idxmax()
                        except Exception:
                            pass
                    # fallback to latest Ts if present
                    if "Ts" in grp.columns:
                        try:
                            # try to coerce to datetime and pick max
                            ts_series = pd.to_datetime(grp["Ts"], errors="coerce")
                            if ts_series.notnull().any():
                                return ts_series.idxmax()
                        except Exception:
                            pass
                except Exception:
                    pass
                # final fallback: last row's index
                return grp.index[-1]

            if "WindowFeaturesID" in df_results.columns:
                wf_col = df_results["WindowFeaturesID"]
                total_rows = len(df_results)
                unique_wfs = wf_col.dropna().astype(int).nunique() if not wf_col.dropna().empty else 0
                dup_rows = total_rows - (wf_col.dropna().astype(int).nunique() if not wf_col.dropna().empty else 0)
                if dup_rows > 0:
                    logger.warning(
                        "df_results has %d rows, %d unique WindowFeaturesID. Deduplicating before DB inserts.",
                        total_rows, unique_wfs)
                    keep_indices = []
                    for wf, grp in df_results.groupby("WindowFeaturesID", sort=False):
                        if grp.shape[0] == 1:
                            keep_indices.append(grp.index[0])
                        else:
                            chosen = _choose_representative_row(grp)
                            keep_indices.append(chosen)
                    # Keep only chosen representative rows (preserve their order by original index)
                    df_results = df_results.loc[keep_indices].reset_index(drop=True)
                    logger.info("After deduplication df_results rows: %d (unique WindowFeaturesID: %d)",
                                len(df_results), df_results["WindowFeaturesID"].nunique())
        except Exception as e:
            logger.exception("Error during deduplication/wf_ids_test checking: %s", e)

    elif isinstance(split_obj, (list, tuple)):
        logger.info("Split pickle is a list/tuple of length %d", len(split_obj))
        if len(split_obj) >= 7:
            try:
                X_train_scaled, X_test_scaled, y_train, y_test, label_encoder, scaler, feature_names = split_obj[:7]
            except Exception:
                pass
        total = None
        if X_train_scaled is not None and X_test_scaled is not None:
            try:
                total = (X_train_scaled.shape[0] if hasattr(X_train_scaled, "shape") else len(X_train_scaled)) + (X_test_scaled.shape[0] if hasattr(X_test_scaled, "shape") else len(X_test_scaled))
            except Exception:
                total = None

        for i, elem in enumerate(split_obj):
            try:
                arr = np.asarray(elem)
            except Exception:
                continue
            if arr.size == 0:
                continue
            if arr.dtype.kind in ('i', 'u'):
                if X_test_scaled is not None and arr.shape[0] == (X_test_scaled.shape[0] if hasattr(X_test_scaled, "shape") else len(X_test_scaled)):
                    wf_ids_test = arr.astype(int)
                    logger.info("Found wf_ids_test in split_obj element %d (len matches X_test).", i)
                    break
                if total is not None and arr.shape[0] == total:
                    wf_ids_all = arr.astype(int)
                    logger.info("Found wf_ids_all in split_obj element %d (len matches total=%d).", i, total)
                if total is not None and arr.max() < total and arr.min() >= 0 and (arr.shape[0] <= (X_test_scaled.shape[0] if X_test_scaled is not None else total)):
                    if test_index is None:
                        test_index = arr.astype(int)
                        logger.info("Found candidate test_index in split_obj element %d.", i)
    else:
        logger.warning("Split pickle type is %s — unexpected.", type(split_obj))

    if wf_ids_test is None and isinstance(X_test_scaled, pd.DataFrame):
        try:
            idx = X_test_scaled.index
            idx_arr = np.asarray(idx)
            if idx_arr.dtype.kind in ('i', 'u') and idx_arr.size == (X_test_scaled.shape[0] if hasattr(X_test_scaled, "shape") else len(X_test_scaled)):
                wf_ids_test = idx_arr.astype(int)
                logger.info("Using X_test_scaled.index as wf_ids_test (len=%d).", wf_ids_test.shape[0])
        except Exception:
            pass

    if wf_ids_test is None and wf_ids_all is not None:
        if test_index is not None:
            try:
                wf_ids_test = np.asarray(wf_ids_all)[test_index].astype(int)
                logger.info("Extracted wf_ids_test by slicing wf_ids_all with test_index (len=%d).", wf_ids_test.shape[0])
            except Exception as e:
                logger.warning("Failed to slice wf_ids_all with test_index: %s", e)
        else:
            if X_train_scaled is not None and X_test_scaled is not None:
                try:
                    train_n = X_train_scaled.shape[0] if hasattr(X_train_scaled, "shape") else len(X_train_scaled)
                    wf_ids_test = np.asarray(wf_ids_all)[train_n: train_n + (X_test_scaled.shape[0] if hasattr(X_test_scaled, "shape") else len(X_test_scaled))].astype(int)
                    logger.info("Heuristically sliced wf_ids_all by train_n=%d to obtain wf_ids_test (len=%d).", train_n, wf_ids_test.shape[0])
                except Exception as e:
                    logger.warning("Heuristic slicing of wf_ids_all failed: %s", e)

    logger.info(
        "Discovery results: wf_ids_test=%s, wf_ids_all=%s, test_index=%s",
        f"found(len={len(wf_ids_test)})" if wf_ids_test is not None else "None",
        f"found(len={len(wf_ids_all)})" if wf_ids_all is not None else "None",
        f"found(len={len(test_index)})" if test_index is not None else "None"
    )

    # Load model
    if not os.path.exists(MODEL_PATH):
        logger.error("Model file not found: %s", MODEL_PATH)
        return
    model_obj = load_pickle(MODEL_PATH)
    model = model_obj["model"] if isinstance(model_obj, dict) and "model" in model_obj else model_obj
    logger.info("Loaded model.")

    # If feature_names missing, try to load from metadata index
    if feature_names is None:
        meta_index_path = os.path.join(OUTPUT_DIR, "models_metadata_index.json")
        if os.path.exists(meta_index_path):
            try:
                with open(meta_index_path, "r", encoding="utf-8") as mf:
                    all_meta = json.load(mf)
                for candidate in ("xgb_final", "xgb_final_v1", "xgb_base", "xgb"):
                    if candidate in all_meta and all_meta[candidate].get("feature_names"):
                        feature_names = all_meta[candidate]["feature_names"]
                        logger.info("Loaded feature_names from metadata index for model '%s' (len=%d).", candidate, len(feature_names))
                        break
                if feature_names is None:
                    for k, md in all_meta.items():
                        if isinstance(md, dict) and md.get("feature_names"):
                            feature_names = md.get("feature_names")
                            logger.info("Loaded feature_names from metadata index for model '%s' (len=%d).", k, len(feature_names))
                            break
            except Exception as e:
                logger.warning("Failed to read models_metadata_index.json: %s", e)

    # determine expected features
    expected_features = None
    try:
        expected_features = getattr(model, "n_features_in_", None)
        if expected_features is None:
            booster = getattr(model, "get_booster", lambda: None)()
            if booster is not None:
                expected_features = getattr(booster, "num_features", None)
                if callable(expected_features):
                    expected_features = expected_features()
    except Exception:
        expected_features = None

    if expected_features is not None:
        logger.info("Model reports expected n_features = %s", expected_features)

    try:
        X_train_scaled = align_X_to_model(X_train_scaled, feature_names, model)
    except Exception as e:
        logger.warning("Could not align X_train_scaled to model: %s. Proceeding but calibrate/predict may fail.", e)

    try:
        X_test_scaled = align_X_to_model(X_test_scaled, feature_names, model)
    except Exception as e:
        logger.warning("Could not align X_test_scaled to model: %s. Predict may fail.", e)

    # wrap model classes -> string labels
    try:
        model_classes = getattr(model, "classes_", None)
        if model_classes is None and label_encoder is not None:
            model_classes = np.arange(len(label_encoder.classes_))
    except Exception:
        model_classes = np.arange(0)

    try:
        if label_encoder is not None:
            model_label_names = label_encoder.inverse_transform(model_classes.astype(int))
            model_label_names = [str(x) for x in model_label_names]
        else:
            model_label_names = [str(x) for x in model_classes]
    except Exception:
        model_label_names = [str(x) for x in model_classes]

    wrapped_model = ModelWrapper(model, model_label_names, feature_names=feature_names)
    logger.info("Wrapped model classes: %s", list(wrapped_model.classes_))

    # ICP init
    icp = InductiveConformalPredictor(wrapped_model, classes=wrapped_model.classes_, mondrian=False, missing_class_strategy='global')

    # Load or create calibration
    if os.path.exists(CALIB_PATH):
        try:
            icp.load_calibration(CALIB_PATH)
            logger.info("Loaded calibration from %s", CALIB_PATH)
        except Exception as e:
            logger.exception("Failed to load calib: %s", e)
    if not getattr(icp, "calib_scores", None) or (icp.calib_scores == {}):
        try:
            from sklearn.model_selection import train_test_split
            if X_train_scaled is None or y_train is None:
                raise RuntimeError("Cannot create calibration: X_train_scaled or y_train is None.")
            X_cal, _, y_cal, _ = train_test_split(X_train_scaled, y_train, test_size=0.8, stratify=y_train, random_state=42)
            y_cal_labels = safe_inverse_labels(label_encoder, y_cal)
            icp.fit(X_cal, y_cal_labels, overwrite=True)
            icp.save_calibration(CALIB_PATH)
            logger.info("Calibration created and saved to %s", CALIB_PATH)
        except Exception as e:
            logger.exception("Failed to create calibration: %s", e)
            return

    # Predict with ICP on test
    try:
        df_results = icp.predict(X_test_scaled, mondrian_vals=None, alpha=ALPHA, return_type='df', return_probs=True)
    except Exception as e:
        logger.exception("ICP predict failed: %s", e)
        return

    # --- NEW: attempt to map positional wf ids to real IDs before attaching ---
    try:
        if wf_ids_test is not None:
            wf_ids_mapped = map_wf_ids_if_positional(wf_ids_test, wf_ids_all, X_train_scaled, X_test_scaled)
            if wf_ids_mapped is not None:
                wf_ids_test = wf_ids_mapped
                logger.info("wf_ids_test mapped/adjusted successfully.")
    except Exception as e:
        logger.warning("Error while attempting to map wf_ids_test: %s", e)

    # Attach WindowFeaturesID to df_results if possible
    try:
        if "WindowFeaturesID" in df_results.columns and df_results["WindowFeaturesID"].notnull().any():
            logger.info("df_results already contains WindowFeaturesID column with %d non-null values.", df_results["WindowFeaturesID"].notnull().sum())
        else:
            attached = False
            if wf_ids_test is not None:
                arr = np.asarray(wf_ids_test)
                if arr.shape[0] == len(df_results):
                    df_results = df_results.reset_index(drop=True)
                    df_results["WindowFeaturesID"] = arr.astype(int)
                    attached = True
                    logger.info("Attached WindowFeaturesID to df_results from discovered wf_ids_test.")
                else:
                    logger.warning("Discovered wf_ids_test length (%d) != df_results length (%d).", arr.shape[0], len(df_results))

            if not attached and wf_ids_all is not None and test_index is not None:
                try:
                    arr = np.asarray(wf_ids_all)[test_index].astype(int)
                    if arr.shape[0] == len(df_results):
                        df_results = df_results.reset_index(drop=True)
                        df_results["WindowFeaturesID"] = arr
                        attached = True
                        logger.info("Attached WindowFeaturesID to df_results by slicing wf_ids_all with test_index.")
                except Exception as e:
                    logger.warning("Failed to slice wf_ids_all with test_index: %s", e)

            if not attached and wf_ids_all is not None and X_train_scaled is not None and X_test_scaled is not None:
                try:
                    train_n = X_train_scaled.shape[0] if hasattr(X_train_scaled, "shape") else len(X_train_scaled)
                    arr = np.asarray(wf_ids_all)[train_n: train_n + (X_test_scaled.shape[0] if hasattr(X_test_scaled, "shape") else len(X_test_scaled))].astype(int)
                    if arr.shape[0] == len(df_results):
                        df_results = df_results.reset_index(drop=True)
                        df_results["WindowFeaturesID"] = arr
                        attached = True
                        logger.info("Attached WindowFeaturesID to df_results by heuristic slicing wf_ids_all after train_n=%d.", train_n)
                except Exception as e:
                    logger.warning("Heuristic slicing of wf_ids_all failed: %s", e)

            if not attached and isinstance(X_test_scaled, pd.DataFrame):
                try:
                    idx_arr = np.asarray(X_test_scaled.index)
                    if idx_arr.dtype.kind in ('i', 'u') and idx_arr.shape[0] == len(df_results):
                        df_results = df_results.reset_index(drop=True)
                        df_results["WindowFeaturesID"] = idx_arr.astype(int)
                        attached = True
                        logger.info("Attached WindowFeaturesID from X_test_scaled.index.")
                except Exception:
                    pass

            if not attached:
                try:
                    idx_arr = np.asarray(df_results.index)
                    if idx_arr.dtype.kind in ('i', 'u') and idx_arr.shape[0] == len(df_results):
                        df_results = df_results.reset_index(drop=True)
                        df_results["WindowFeaturesID"] = idx_arr.astype(int)
                        attached = True
                        logger.info("Attached WindowFeaturesID from df_results.index as fallback.")
                except Exception:
                    pass

            if not attached:
                logger.warning(
                    "No WindowFeaturesID attached to df_results. Prepared predictions with 0 WF ids. df_results.index sample: %s; first 10 df_results rows:\n%s",
                    repr(df_results.index[:10]),
                    df_results.head(10).to_dict(orient='records')
                )
    except Exception as e:
        logger.exception("Error while trying to attach WindowFeaturesID to df_results: %s", e)

    # Attach true labels (string)
    try:
        if y_test is not None:
            df_results["true_label"] = safe_inverse_labels(label_encoder, y_test)
        else:
            df_results["true_label"] = None
    except Exception:
        try:
            df_results["true_label"] = [str(int(v)) for v in y_test]
        except Exception:
            df_results["true_label"] = None

    # Ensure ModelVersion exists
    try:
        ensure_model_version_exists(MODEL_VERSION)
    except Exception as e:
        logger.exception("ModelVersion ensure failed: %s", e)
        return

    # Prepare and insert Predictions
    pred_rows_tuplelist, pred_row_indices = prepare_predictions_rows(df_results)
    logger.info("Prepared %d prediction rows (with WindowFeaturesID) out of %d total rows", len(pred_rows_tuplelist), len(df_results))

    inserted_prediction_ids = []
    idx_to_predid = {}
    if len(pred_rows_tuplelist) > 0:
        wf_list = [int(r[0]) for r in pred_rows_tuplelist]
        existing_wfs = get_existing_windowfeatures(wf_list)

        missing_wfs = set(wf_list) - existing_wfs if existing_wfs else set(wf_list)
        if missing_wfs:
            wf_file = find_window_features_file(OUTPUT_DIR)
            features_df = load_window_features_file(wf_file) if wf_file else None
            if features_df is not None:
                logger.info("Attempting to insert %d missing WindowFeatures from features file %s", len(missing_wfs), wf_file)
                added = insert_missing_windowfeatures_from_df(list(missing_wfs), features_df)
                logger.info("Inserted %d WindowFeatures rows from features file.", len(added))
            existing_wfs = get_existing_windowfeatures(wf_list)
            missing_wfs = set(wf_list) - existing_wfs
            if missing_wfs:
                logger.info("Still %d missing WindowFeatures after attempting detailed inserts; will try minimal inserts (best-effort).", len(missing_wfs))
                added_min = insert_missing_windowfeatures_minimal(list(missing_wfs))
                logger.info("Inserted %d WindowFeatures minimal rows.", len(added_min))
                existing_wfs = get_existing_windowfeatures(wf_list)

        if existing_wfs and len(existing_wfs) < len(wf_list):
            logger.warning(
                "Only %d out of %d WindowFeaturesID exist in DB; will insert predictions for existing ones only.",
                len(existing_wfs), len(wf_list))
        elif not existing_wfs:
            logger.info(
                "Could not verify WindowFeatures existence (empty set returned) — will attempt optimistic insert with per-row fallback.")

        if existing_wfs:
            filtered_rows = []
            filtered_indices = []
            for row, idx in zip(pred_rows_tuplelist, pred_row_indices):
                if int(row[0]) in existing_wfs:
                    filtered_rows.append(row)
                    filtered_indices.append(idx)
            if len(filtered_rows) == 0:
                logger.warning("No prediction rows left after filtering by existing WindowFeaturesIDs. Skipping Predictions insertion.")
                filtered_rows = []
                filtered_indices = []
        else:
            filtered_rows = pred_rows_tuplelist
            filtered_indices = pred_row_indices

        if len(filtered_rows) > 0:
            assigned_ids = get_next_ids(TABLE_PREDICTIONS, "PredictionsID", len(filtered_rows))
            actually_inserted_ids = insert_predictions_bulk(filtered_rows, assigned_ids)
            for idx_row, pid in zip(filtered_indices, actually_inserted_ids):
                idx_to_predid[idx_row] = pid
            inserted_prediction_ids = actually_inserted_ids
        else:
            inserted_prediction_ids = []

    # Prepare and insert ConformalResults
    conformal_rows = prepare_conformal_rows(df_results, MODEL_VERSION, ALPHA)

    if len(conformal_rows) > 0:
        wf_ids_in_conformal = [int(r[0]) for r in conformal_rows]
        existing_for_conformal = get_existing_windowfeatures(wf_ids_in_conformal)
        if not existing_for_conformal:
            missing_wfs = sorted(set(wf_ids_in_conformal) - set(existing_for_conformal))
            if missing_wfs:
                wf_file = find_window_features_file(OUTPUT_DIR)
                features_df = load_window_features_file(wf_file) if wf_file else None
                if features_df is not None:
                    inserted_from_df = insert_missing_windowfeatures_from_df(missing_wfs, features_df)
                    logger.info("Inserted %d WindowFeatures for ConformalResults from features file.", len(inserted_from_df))
                if missing_wfs:
                    inserted_min = insert_missing_windowfeatures_minimal(missing_wfs)
                    logger.info("Inserted %d minimal WindowFeatures for ConformalResults.", len(inserted_min))
            existing_for_conformal = get_existing_windowfeatures(wf_ids_in_conformal)

        if existing_for_conformal and len(existing_for_conformal) < len(wf_ids_in_conformal):
            logger.warning("Only %d out of %d ConformalResults WF ids exist; will insert conformal rows for existing ones only.", len(existing_for_conformal), len(wf_ids_in_conformal))

        if existing_for_conformal:
            filtered_conformal_rows = [r for r in conformal_rows if int(r[0]) in existing_for_conformal]
        else:
            filtered_conformal_rows = conformal_rows

        insert_conformal_bulk(filtered_conformal_rows)
    else:
        logger.info("No conformal rows to insert.")

    # Alerts
    alert_rows, skipped_alerts = prepare_alert_rows(df_results, idx_to_predid)
    if alert_rows:
        insert_alerts_sql = f"""
        INSERT INTO {TABLE_ALERTS}
          (AlertID, WindowFeaturesID, PredictionsID, Ts, Severity, Message, Handled)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """
        try:
            db_client.execute(insert_alerts_sql, alert_rows)
            logger.info("Inserted %d alerts.", len(alert_rows))
        except Exception as e:
            logger.warning("Batch insert alerts failed: %s. Falling back to per-row.", e)
            inserted = 0
            for r in alert_rows:
                try:
                    db_client.execute(insert_alerts_sql, [r])
                    inserted += 1
                except Exception as e2:
                    logger.warning("Skipping alert insert for AlertID=%s due to error: %s", r[0], e2)
            logger.info("Inserted %d/%d alerts after fallback.", inserted, len(alert_rows))
    else:
        logger.info("No alerts to insert. skipped_alerts=%d", skipped_alerts)

    # Summaries
    counts = df_results["final_label"].value_counts(dropna=False).to_dict() if "final_label" in df_results.columns else {}
    unknown_pct = float((df_results["final_label"].str.lower() == "unknown").mean() * 100.0) if "final_label" in df_results.columns else 0.0
    logger.info("Conformal final_label counts: %s", counts)
    logger.info("Unknown rate: %.2f%%", unknown_pct)
    logger.info("Predictions inserted: %d, Alerts inserted: %d, Alerts skipped (missing WF/Pred): %d", len(inserted_prediction_ids), len(alert_rows) if alert_rows else 0, skipped_alerts)


if __name__ == "__main__":
    main()
