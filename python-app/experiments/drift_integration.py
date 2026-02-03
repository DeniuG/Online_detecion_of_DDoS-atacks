#!/usr/bin/env python3
# drift_integration.py
"""
Drift integration runner for Day 4 (ONLINE + ADWIN).

Features:
 - Offline scan (--run) and Live polling (--live).
 - Uses exact column names provided (FlowCount, Pps, Bps, EntropySrcIP, ...).
 - On drift: triggers adaptation_callback -> HTTP POST to ADAPTATION_ENDPOINT.
 - After offline run: computes F1 pre/post drift using online_no_drift.sliding_window_metrics (if available),
   computes mean time_to_detect and time_to_recover, saves CSV/PNG, inserts summary into ModelMetrics.

Usage:
  python drift_integration.py --run --force-start-wfid 1
  python drift_integration.py --live --poll-interval 5 --force-start-wfid 1

Env:
  OUT_DIR (default /experiments/online_no_drift)
  ADAPTATION_ENDPOINT (default http://127.0.0.1:8000/trigger_adaptation)
  MODEL_VERSION
  TRACKED_METRICS
"""

import os
import sys
sys.path.append('/app')
import argparse
import logging
import time
import signal
import json
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("drift_integration")

# imports provided by project
try:
    from detector import DriftMonitor
    logger.info("Imported DriftMonitor from detector.py")
except Exception:
    try:
        from drift.detector import DriftMonitor
        logger.info("Imported DriftMonitor from drift.detector")
    except Exception as e:
        logger.exception("Could not import DriftMonitor (detector.py or drift.detector). Aborting.")
        raise

try:
    from db_client import read_query, execute, connect
    logger.info("Imported db_client")
except Exception:
    logger.exception("db_client import failed - required for DB access.")
    raise

# optional helpers from online_no_drift
try:
    import online_no_drift as ond
    _load_predictions_and_windows = getattr(ond, "load_predictions_and_windows", None)
    _sliding_window_metrics = getattr(ond, "sliding_window_metrics", None)
    _write_csv_with_fallback = getattr(ond, "_write_csv_with_fallback", None)
    OUT_DIR = os.environ.get("OUT_DIR", "/experiments/online_drift")
    TS = getattr(ond, "TS", datetime.utcnow().strftime("%Y%m%dT%H%M%SZ"))
    logger.info("Imported helpers from online_no_drift")
except Exception:
    _load_predictions_and_windows = None
    _sliding_window_metrics = None
    _write_csv_with_fallback = None
    OUT_DIR = os.environ.get("OUT_DIR", "/experiments/online_drift")
    TS = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    logger.info("online_no_drift helpers not available; using local defaults")

os.makedirs(OUT_DIR, exist_ok=True)

# fixed table and column names (you provided)
TABLE_NAME = "WindowFeaturesExtended"
SELECT_COLUMNS = [
    "WindowFeaturesID", "WindowStart", "WindowEnd",
    "FlowCount", "Pps", "Bps", "EntropySrcIP", "EntropyDstIP",
    "TopUdpRatio", "SynRatio", "Label", "UdpPacketRatio", "TcpPacketRatio",
    "DistinctSrcPorts", "DistinctDstPorts", "DistinctSrcIPs", "DistinctDstIPs",
    "FlagsSynCount", "FlagsAckCount", "FlagsRstCount",
    "RollingMeanBps", "RollingStdBps", "LogFlowCount", "LogBps", "LogPps",
    "bytes_per_pkt", "FlowCount_z", "FlowCount_roll_max", "FlowCount_roll_median",
    "Bps_roll_pct_10", "Bps_roll_pct_50", "Bps_roll_pct_90",
    "Pps_roll_pct_10", "Pps_roll_pct_50", "Pps_roll_pct_90",
    "FracToTopDstPort", "FracToPort111", "DstPortEntropy", "TopDstPortCount",
    "TotalDstPortFlows", "DistinctDstPort_ratio", "DistinctSrcIP_ratio",
    "FlagsSynFrac", "FlagsAckFrac", "FlagsRstFrac", "LabelConfirmed"
]
SELECT_CLAUSE = ", ".join(f"[{c}]" for c in SELECT_COLUMNS)

# config via env
ADAPTATION_ENDPOINT = os.environ.get("ADAPTATION_ENDPOINT", "http://127.0.0.1:8000/trigger_adaptation")
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1_baseline")
TRACKED_METRICS = os.environ.get("TRACKED_METRICS", "pps,bps,entropy_srcip").split(",")
# parameters for recovery detection
PRE_WINDOW_SECONDS = int(os.environ.get("PRE_WINDOW_SECONDS", "600"))    # 10 min
POST_WINDOW_SECONDS = int(os.environ.get("POST_WINDOW_SECONDS", "1800")) # 30 min
RECOVERY_THRESHOLD = float(os.environ.get("RECOVERY_THRESHOLD", "0.9"))  # 90% of pre-drift F1

# DB helpers
def safe_read(sql: str, params: Optional[tuple] = None):
    try:
        if params:
            return read_query(sql, params)
        return read_query(sql)
    except Exception:
        if params:
            s = sql
            for p in params:
                repl = f"'{str(p)}'" if p is not None else "NULL"
                s = s.replace("?", repl, 1)
            return read_query(s)
        raise

def safe_execute(sql: str, params: Optional[tuple] = None):
    try:
        if params:
            return execute(sql, params)
        return execute(sql)
    except Exception:
        if params:
            s = sql
            for p in params:
                repl = f"'{str(p)}'" if p is not None else "NULL"
                s = s.replace("?", repl, 1)
            return execute(s)
        raise

# ---------------------------------------------------------------------
# ModelMetrics helpers (use same ModelMetrics table and logic as in online_drift_conformal.py)
# ---------------------------------------------------------------------
def ensure_modelmetrics_table():
    """
    Ensure ModelMetrics exists with expected schema (compatible with online_drift_conformal).
    If table already exists, this is a no-op.
    """
    try:
        safe_execute("""
        IF OBJECT_ID('dbo.ModelMetrics','U') IS NULL
        BEGIN
            CREATE TABLE ModelMetrics (
                ModelMetricsID INT IDENTITY(1,1) PRIMARY KEY,
                PredictionsID INT NOT NULL,
                ModelVersion NVARCHAR(50) NOT NULL,
                Ts DATETIME NOT NULL,
                Scenario NVARCHAR(50),
                Precision FLOAT,
                Recall FLOAT,
                F1 FLOAT,
                AucPR FLOAT,
                Notes NVARCHAR(255),
                CONSTRAINT FK_ModelMetrics_Predictions FOREIGN KEY (PredictionsID)
                    REFERENCES Predictions(PredictionsID),
                CONSTRAINT FK_ModelMetrics_ModelVersions FOREIGN KEY (ModelVersion)
                    REFERENCES ModelVersions(ModelVersion)
            );
        END;
        """)
        logger.debug("Ensured ModelMetrics table exists (or already present)")
    except Exception:
        logger.exception("Failed to ensure ModelMetrics table exists (continuing)")

def get_next_modelmetrics_id() -> int:
    """
    Compute next ModelMetricsID if the table exists but ModelMetricsID is not IDENTITY or requires explicit value.
    Race conditions possible - this is a pragmatic fallback for environments where ModelMetricsID isn't IDENTITY.
    """
    try:
        rows = safe_read("SELECT ISNULL(MAX(ModelMetricsID), 0) + 1 AS nxt FROM ModelMetrics")
        if not rows:
            return 1
        row0 = rows[0]
        if isinstance(row0, dict) and 'nxt' in row0:
            return int(row0['nxt'])
        return int(row0[0])
    except Exception:
        logger.exception("Failed to get next ModelMetricsID; fallback to 1")
        return 1

def insert_modelmetrics_row_linked(predictions_id: int, model_version: str, scenario: str,
                                   prec: Optional[float], rec: Optional[float], f1: Optional[float],
                                   aucpr: Optional[float], notes: Optional[str], meta_config: Optional[Dict[str,Any]]):
    """
    Tries to insert into ModelMetrics:
     1) Attempt explicit ModelMetricsID insertion (handles cases where column is NOT IDENTITY and NOT NULL)
     2) On failure, fallback to insertion without explicit ModelMetricsID (works if column IS IDENTITY)
    Notes: to keep Notes <= NVARCHAR(255) we truncate combined notes.
    """
    try:
        ensure_modelmetrics_table()
        # prepare notes: combine human notes + meta_config (truncate to ~240 chars)
        notes_base = (notes or "")
        cfg_str = ""
        try:
            if meta_config:
                cfg_str = " config=" + json.dumps(meta_config, ensure_ascii=False)
        except Exception:
            cfg_str = ""
        notes_combined = (notes_base + " " + cfg_str).strip()
        if len(notes_combined) > 240:
            notes_combined = notes_combined[:240] + "..."

        mm_id = get_next_modelmetrics_id()
        # ------------- explicit insert (for non-IDENTITY schemas) -------------
        try:
            sql_explicit = (
                "INSERT INTO ModelMetrics "
                "(ModelMetricsID, PredictionsID, ModelVersion, Ts, Scenario, Precision, Recall, F1, AucPR, Notes) "
                "VALUES (?, ?, ?, GETDATE(), ?, ?, ?, ?, ?, ?)"
            )
            params_explicit = (
                mm_id,
                predictions_id,
                model_version,
                scenario,
                prec,
                rec,
                f1,
                aucpr,
                notes_combined
            )
            safe_execute(sql_explicit, params_explicit)
            logger.info("Inserted aggregated metrics into ModelMetrics linked to PredictionsID=%s (ModelMetricsID=%s)", predictions_id, mm_id)
            return
        except Exception:
            logger.exception("Failed to insert into ModelMetrics with explicit ModelMetricsID; trying fallback without explicit ID")

        # ------------- fallback insert (for IDENTITY schemas) -------------
        try:
            sql_fallback = (
                "INSERT INTO ModelMetrics "
                "(PredictionsID, ModelVersion, Ts, Scenario, Precision, Recall, F1, AucPR, Notes) "
                "VALUES (?, ?, GETDATE(), ?, ?, ?, ?, ?, ?)"
            )
            params_fallback = (
                predictions_id,
                model_version,
                scenario,
                prec,
                rec,
                f1,
                aucpr,
                notes_combined
            )
            safe_execute(sql_fallback, params_fallback)
            logger.info("Inserted aggregated metrics into ModelMetrics linked to PredictionsID=%s (fallback no explicit ID)", predictions_id)
            return
        except Exception:
            logger.exception("Failed to insert into ModelMetrics in both explicit and fallback modes")
    except Exception:
        logger.exception("ModelMetrics insertion failure (outer)")

# ---------------------------------------------------------------------
# fetch WindowFeatures by WFIDs using exact columns
# ---------------------------------------------------------------------
def fetch_windowfeatures_by_wfids(wf_ids: List[int], chunk_size: int = 500) -> pd.DataFrame:
    if not wf_ids:
        return pd.DataFrame()
    out = []
    for i in range(0, len(wf_ids), chunk_size):
        chunk = wf_ids[i:i+chunk_size]
        ids = ",".join(str(int(x)) for x in chunk)
        sql = f"SELECT {SELECT_CLAUSE} FROM [{TABLE_NAME}] WHERE WindowFeaturesID IN ({ids}) ORDER BY WindowStart ASC"
        try:
            rows = safe_read(sql)
            if rows:
                out.extend(rows)
        except Exception as e:
            logger.warning("Chunk fetch failed for wf ids %d..%d: %s", i, i+len(chunk)-1, e)
            # small-chunk fallback
            for j in range(0, len(chunk), 50):
                small = chunk[j:j+50]
                ids_s = ",".join(str(int(x)) for x in small)
                sql2 = f"SELECT {SELECT_CLAUSE} FROM [{TABLE_NAME}] WHERE WindowFeaturesID IN ({ids_s}) ORDER BY WindowStart ASC"
                try:
                    r2 = safe_read(sql2)
                    if r2:
                        out.extend(r2)
                except Exception:
                    continue
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out)
    for c in ("Pps","Bps","EntropySrcIP","EntropyDstIP"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

# compute time-to-detect episodes (reuse earlier function approach)
def compute_episodes_from_wf(df_wf: pd.DataFrame, preds_df: Optional[pd.DataFrame] = None, max_gap_seconds=120) -> List[Dict[str, Any]]:
    """
    Robust episodes extraction:
    - coalesces duplicated columns in preds_df into single-series columns,
    - computes episodes of consecutive attack-labelled WF rows,
    - tries to detect each episode using preds (PredIsAttack, labels, probs).
    """
    out = []
    if df_wf is None or df_wf.empty:
        return out

    df = df_wf.copy()
    df['WindowStart_dt'] = pd.to_datetime(df['WindowStart'], errors='coerce')

    def is_attack_label(l):
        if l is None:
            return False
        try:
            s = str(l).strip().lower()
            return False if s in ("", "benign", "normal", "ok", "none") else True
        except Exception:
            return False

    if 'Label' not in df.columns:
        df['Label'] = None

    attack_mask = df['Label'].apply(is_attack_label).fillna(False).astype(bool)
    if not attack_mask.any():
        return out

    # ---------- helpers ----------
    def coalesce_column(df_local: pd.DataFrame, target_name: str):
        """Return a Series coalesced from possibly multiple columns matching target_name (case-insensitive)."""
        if df_local is None or df_local.empty:
            return None
        matches = [c for c in df_local.columns if c == target_name]
        if not matches:
            matches = [c for c in df_local.columns if c.lower() == target_name.lower()]
        if not matches:
            return None
        if len(matches) == 1:
            return df_local[matches[0]]
        sel = df_local.loc[:, df_local.columns.isin(matches)]
        try:
            coalesced = sel.bfill(axis=1).iloc[:, 0]
        except Exception:
            coalesced = sel.iloc[:, 0]
        coalesced.index = df_local.index
        return coalesced

    # Normalize preds_df -> preds_norm with unique columns (coalesced)
    preds_norm = None
    if preds_df is not None and len(preds_df) > 0:
        try:
            temp = preds_df.copy()
            unique_cols = []
            for c in list(temp.columns):
                if c not in unique_cols:
                    unique_cols.append(c)
            new_cols = {}
            for name in unique_cols:
                sel = temp.loc[:, temp.columns == name]
                if isinstance(sel, pd.DataFrame) and sel.shape[1] > 1:
                    # coalesce duplicates with same name (shouldn't happen because we selected exact name),
                    # but handle defensively
                    try:
                        col = sel.bfill(axis=1).iloc[:, 0]
                    except Exception:
                        col = sel.iloc[:, 0]
                else:
                    col = temp[name] if name in temp.columns else None
                new_cols[name] = col
            preds_norm = pd.DataFrame(new_cols, index=temp.index)

            # Additionally, coalesce case-insensitive duplicates into canonical names for keys we need
            for canonical in ('Ts', 'WindowFeaturesID', 'PredIsAttack', 'PredictionProb_attack', 'PredictionProbAttack', 'PredictionLabel_resolved', 'PredictionLabel'):
                s = coalesce_column(preds_norm, canonical)
                if s is not None:
                    preds_norm[canonical] = s

            # Now enforce unique columns by rebuilding from coalesced groups (safe)
            final_cols = []
            final_data = {}
            for c in preds_norm.columns:
                if c not in final_cols:
                    final_cols.append(c)
                    final_data[c] = preds_norm[c]
            preds_norm = pd.DataFrame(final_data, index=preds_norm.index)

            # ensure numeric WindowFeaturesID if present
            if 'WindowFeaturesID' in preds_norm.columns:
                preds_norm['WindowFeaturesID'] = pd.to_numeric(preds_norm['WindowFeaturesID'], errors='coerce').astype('Int64')
                preds_norm = preds_norm[~preds_norm['WindowFeaturesID'].isna()].copy()
                preds_norm['WindowFeaturesID'] = preds_norm['WindowFeaturesID'].astype(int)

            # build Ts_dt from coalesced Ts
            ts_series = coalesce_column(preds_norm, 'Ts')
            if ts_series is not None:
                preds_norm['Ts_dt'] = pd.to_datetime(ts_series, errors='coerce')
            else:
                # try common alternate names
                for alt in ('ts', 'timestamp', 'time'):
                    ts_series = coalesce_column(preds_norm, alt)
                    if ts_series is not None:
                        preds_norm['Ts_dt'] = pd.to_datetime(ts_series, errors='coerce')
                        break
        except Exception:
            logger.exception("Failed to normalize preds_df inside compute_episodes_from_wf; continuing with original preds_df")
            preds_norm = preds_df.copy()

    # ---------- iterate episodes ----------
    ep_id = 0
    i = 0
    n = len(df)
    while i < n:
        if not attack_mask.iloc[i]:
            i += 1
            continue
        start_idx = i
        start_ts = df.iloc[i]['WindowStart_dt']
        last_ts = start_ts
        j = i + 1
        while j < n:
            if not attack_mask.iloc[j]:
                break
            curr_ts = df.iloc[j]['WindowStart_dt']
            gap = (curr_ts - last_ts).total_seconds() if (pd.notna(curr_ts) and pd.notna(last_ts)) else 0
            if gap > max_gap_seconds:
                break
            last_ts = curr_ts
            j += 1

        ep_rows = df.iloc[start_idx:j]
        wf_start_id = int(ep_rows['WindowFeaturesID'].iloc[0]) if 'WindowFeaturesID' in ep_rows.columns else None
        wf_end_id = int(ep_rows['WindowFeaturesID'].iloc[-1]) if 'WindowFeaturesID' in ep_rows.columns else None
        ep_start_ts = ep_rows['WindowStart_dt'].iloc[0] if 'WindowStart_dt' in ep_rows.columns else None
        ep_end_ts = ep_rows['WindowStart_dt'].iloc[-1] if 'WindowStart_dt' in ep_rows.columns else ep_start_ts

        detected = False
        detection_ts = None

        if preds_norm is not None and not preds_norm.empty:
            # prefer match by WindowFeaturesID
            try:
                if 'WindowFeaturesID' in preds_norm.columns:
                    pred_mask = preds_norm['WindowFeaturesID'].isin(ep_rows['WindowFeaturesID'].values)
                else:
                    pred_mask = pd.Series([False] * len(preds_norm), index=preds_norm.index)
            except Exception:
                try:
                    pred_wfids = pd.to_numeric(preds_norm.get('WindowFeaturesID'), errors='coerce').astype('Int64')
                    pred_mask = pred_wfids.isin(ep_rows['WindowFeaturesID'].astype('Int64'))
                except Exception:
                    pred_mask = pd.Series([False] * len(preds_norm), index=preds_norm.index)

            preds_ep = preds_norm.loc[pred_mask].copy()
            # fallback by time range
            if preds_ep.empty and 'Ts_dt' in preds_norm.columns and ep_start_ts is not None and ep_end_ts is not None:
                try:
                    preds_ep = preds_norm.loc[(preds_norm['Ts_dt'].notna()) & (preds_norm['Ts_dt'] >= ep_start_ts) & (preds_norm['Ts_dt'] <= ep_end_ts)].copy()
                except Exception:
                    preds_ep = preds_norm.loc[pred_mask].copy()

            if not preds_ep.empty:
                if 'Ts_dt' not in preds_ep.columns and 'Ts_dt' in preds_norm.columns:
                    preds_ep['Ts_dt'] = preds_norm['Ts_dt'].loc[preds_ep.index]

                preds_ep = preds_ep.sort_values('Ts_dt', na_position='last').reset_index(drop=True)

                for _, prow in preds_ep.iterrows():
                    # PredIsAttack explicit (safe check)
                    p_is = prow.get('PredIsAttack', None)
                    if pd.notna(p_is):
                        try:
                            if bool(p_is):
                                detection_ts = prow.get('Ts_dt') if 'Ts_dt' in prow else None
                                detected = True
                                break
                        except Exception:
                            pass

                    # textual label fallback
                    txt_res = prow.get('PredictionLabel_resolved') if 'PredictionLabel_resolved' in prow else prow.get('PredictionLabel', None)
                    try:
                        if txt_res is not None:
                            s = str(txt_res).strip().lower()
                            if s not in ("", "benign", "normal", "ok", "none"):
                                detection_ts = prow.get('Ts_dt') if 'Ts_dt' in prow else None
                                detected = True
                                break
                    except Exception:
                        pass

                    # probability fallback: check available prob columns safely
                    prob_attack_val = None
                    for pk in ('PredictionProb_attack', 'PredictionProbAttack', 'PredictionProb'):
                        if pk in prow:
                            v = prow.get(pk)
                            if pd.notna(v) and v != '':
                                try:
                                    prob_attack_val = float(v)
                                    break
                                except Exception:
                                    prob_attack_val = None
                    try:
                        if prob_attack_val is not None and float(prob_attack_val) >= 0.5:
                            detection_ts = prow.get('Ts_dt') if 'Ts_dt' in prow else None
                            detected = True
                            break
                    except Exception:
                        pass

        # compute TTD
        ttd = None
        if detected and detection_ts is not None and pd.notna(ep_start_ts):
            try:
                ttd_val = (pd.to_datetime(detection_ts) - pd.to_datetime(ep_start_ts)).total_seconds()
                if 0 <= ttd_val < 30*24*3600:
                    ttd = ttd_val
                else:
                    detected = False
                    ttd = None
            except Exception:
                ttd = None
                detected = False

        out.append({
            'ep_id': ep_id,
            'wf_start_id': wf_start_id,
            'wf_end_id': wf_end_id,
            'start_ts': ep_start_ts,
            'end_ts': ep_end_ts,
            'detected': bool(detected),
            'detection_ts': detection_ts,
            'time_to_detect_sec': ttd
        })

        ep_id += 1
        i = j

    return out

# offline scan that also computes pre/post-drift metrics and inserts ModelMetrics
def offline_drift_scan_and_summarize(drift_monitor: DriftMonitor, force_start_wfid: Optional[int] = None, batch_size: int = 1000):
    logger.info("Starting offline scan + summarize")
    # reuse earlier offline scanning logic to feed drift_monitor
    # get wfids (prefer merged predictions helper)
    wfids = []
    if _load_predictions_and_windows is not None:
        try:
            merged = _load_predictions_and_windows(max_history_days=30)
            if merged is not None and not merged.empty and 'WindowFeaturesID' in merged.columns:
                wfids = sorted(pd.to_numeric(merged['WindowFeaturesID'], errors='coerce').dropna().astype(int).unique().tolist())
        except Exception:
            logger.exception("load_predictions_and_windows failed; fallback to table scan")
    if not wfids:
        try:
            rows = safe_read(f"SELECT WindowFeaturesID FROM [{TABLE_NAME}] ORDER BY WindowStart ASC")
            if rows:
                if isinstance(rows[0], dict):
                    wfids = [int(r.get("WindowFeaturesID")) for r in rows if r.get("WindowFeaturesID") is not None]
                else:
                    wfids = [int(r[0]) for r in rows if r]
                wfids = sorted(set(wfids))
        except Exception:
            logger.exception("Failed to fetch WFIDs from table")
    if force_start_wfid is not None:
        wfids = [w for w in wfids if w >= int(force_start_wfid)]
    if not wfids:
        logger.error("No wfids to process; exiting")
        return

    # feed the drift monitor
    for i in range(0, len(wfids), batch_size):
        chunk = wfids[i:i+batch_size]
        logger.info("Processing chunk %d..%d", i, i+len(chunk)-1)
        df_wf = fetch_windowfeatures_by_wfids(chunk, chunk_size=batch_size)
        if df_wf.empty:
            logger.warning("No rows for chunk")
            continue
        if 'WindowStart' in df_wf.columns:
            df_wf['WindowStart_dt'] = pd.to_datetime(df_wf['WindowStart'], errors='coerce')
            df_wf = df_wf.sort_values('WindowStart_dt').reset_index(drop=True)
        for _, row in df_wf.iterrows():
            metrics_snapshot = {
                "pps": float(row.get("Pps")) if "Pps" in row and not pd.isna(row.get("Pps")) else None,
                "bps": float(row.get("Bps")) if "Bps" in row and not pd.isna(row.get("Bps")) else None,
                "entropy_srcip": float(row.get("EntropySrcIP")) if "EntropySrcIP" in row and not pd.isna(row.get("EntropySrcIP")) else None
            }
            if any(v is not None for v in metrics_snapshot.values()):
                try:
                    drift_monitor.process_window(metrics_snapshot)
                except Exception:
                    logger.exception("drift_monitor.process_window failed for WFID %s", row.get("WindowFeaturesID"))
        time.sleep(0.05)

    # read drift events
    try:
        drift_rows = safe_read("SELECT DriftID, ModelVersion, Ts, MetricName, OldValue, NewValue, Description FROM DriftEvents ORDER BY Ts ASC")
    except Exception:
        drift_rows = []
        logger.exception("Failed to read DriftEvents")

    if drift_rows:
        df_de = pd.DataFrame(drift_rows)
        path_csv = os.path.join(OUT_DIR, f"drift_events_{TS}.csv")
        try:
            if _write_csv_with_fallback:
                _write_csv_with_fallback(df_de, path_csv)
            else:
                df_de.to_csv(path_csv, index=False)
            logger.info("Saved drift events CSV to %s", path_csv)
        except Exception:
            logger.exception("Failed to save drift events CSV")

    # compute episodes and time-to-detect using WindowFeatures and Predictions (if possible)
    # prepare window features df (distinct WF rows)
    try:
        rows_wf = safe_read(f"SELECT {SELECT_CLAUSE} FROM [{TABLE_NAME}] ORDER BY WindowStart ASC")
        if rows_wf:
            df_all_wf = pd.DataFrame(rows_wf)
        else:
            df_all_wf = pd.DataFrame()
    except Exception:
        df_all_wf = pd.DataFrame()
        logger.exception("Failed to read all WindowFeatures")

    preds_df = None
    try:
        # try to use merged variable if exists, else load from DB via existing helper
        if _load_predictions_and_windows is not None:
            merged = _load_predictions_and_windows(max_history_days=30)
            if merged is not None and not merged.empty:
                preds_df = merged.copy()
        else:
            # try to read Predictions table and select canonical columns (best-effort)
            rows_p = safe_read("SELECT PredictionsID, WindowFeaturesID, Ts, PredictionLabel, PredictionProb, PredictionProbPredicted, PredictionProbAttack, PredictionProbaJson, Latency_ms FROM Predictions ORDER BY Ts ASC")
            if rows_p:
                preds_df = pd.DataFrame(rows_p)
    except Exception:
        preds_df = None
        logger.exception("Failed to prepare preds_df")

    # episodes detection
    episodes = compute_episodes_from_wf(df_all_wf, preds_df=preds_df, max_gap_seconds=120)

    # compute sliding-window metrics if helper available and merged present
    sw = None
    if _sliding_window_metrics is not None and (preds_df is not None):
        try:
            sw = _sliding_window_metrics(preds_df, window_size_seconds=300, step_seconds=60)
            # save sliding windows CSV
            try:
                sw_path = os.path.join(OUT_DIR, f"sliding_windows_{TS}.csv")
                if _write_csv_with_fallback:
                    _write_csv_with_fallback(sw, sw_path)
                else:
                    sw.to_csv(sw_path, index=False)
                logger.info("Saved sliding-window metrics to %s", sw_path)
            except Exception:
                logger.exception("Failed to save sliding-window CSV")
        except Exception:
            sw = None
            logger.exception("sliding_window_metrics failed")

    # For each detected episode, compute pre/post mean f1 (binary attack) and time_to_recover
    recovery_times = []
    ttd_values = []
    f1_before_list = []
    f1_after_list = []
    n_drifts = 0

    if episodes:
        n_drifts = len(episodes)
    else:
        n_drifts = 0

    if sw is not None and not sw.empty and episodes:
        # ensure sw has window_start as datetime
        if 'window_start' in sw.columns:
            sw['window_start_dt'] = pd.to_datetime(sw['window_start'], errors='coerce')
        for ep in episodes:
            det_ts = ep.get('detection_ts') or ep.get('start_ts')
            if det_ts is None or pd.isna(det_ts):
                continue
            det_ts = pd.to_datetime(det_ts)
            # pre window range
            pre_start = det_ts - pd.Timedelta(seconds=PRE_WINDOW_SECONDS)
            pre_mask = (sw['window_start_dt'] >= pre_start) & (sw['window_start_dt'] < det_ts)
            pre_vals = sw.loc[pre_mask, 'f1_binary_attack'].dropna().astype(float) if 'f1_binary_attack' in sw.columns else pd.Series(dtype=float)
            avg_pre = float(pre_vals.mean()) if not pre_vals.empty else None
            # post window range
            post_end = det_ts + pd.Timedelta(seconds=POST_WINDOW_SECONDS)
            post_mask = (sw['window_start_dt'] >= det_ts) & (sw['window_start_dt'] <= post_end)
            post_vals = sw.loc[post_mask, 'f1_binary_attack'].dropna().astype(float) if 'f1_binary_attack' in sw.columns else pd.Series(dtype=float)
            avg_post = float(post_vals.mean()) if not post_vals.empty else None

            f1_before_list.append(avg_pre)
            f1_after_list.append(avg_post)

            # time_to_detect if present in ep
            if ep.get('time_to_detect_sec') is not None:
                ttd_values.append(float(ep['time_to_detect_sec']))

            # time_to_recover: find first window time in post_vals where f1 >= RECOVERY_THRESHOLD*avg_pre
            t_recover = None
            if avg_pre is not None and avg_pre > 0 and not post_vals.empty:
                target = RECOVERY_THRESHOLD * avg_pre
                post_windows = sw.loc[post_mask].sort_values('window_start_dt')
                for _, prow in post_windows.iterrows():
                    val = prow.get('f1_binary_attack')
                    try:
                        if val is not None and not pd.isna(val) and float(val) >= target:
                            t_recover = (pd.to_datetime(prow['window_start_dt']) - det_ts).total_seconds()
                            break
                    except Exception:
                        continue
            recovery_times.append(t_recover)

    # aggregate summary
    mean_ttd = float(np.mean(ttd_values)) if ttd_values else None
    mean_recover = float(np.nanmean([rt for rt in recovery_times if rt is not None])) if any(rt is not None for rt in recovery_times) else None
    avg_f1_before = float(np.nanmean([x for x in f1_before_list if x is not None])) if any(x is not None for x in f1_before_list) else None
    avg_f1_after = float(np.nanmean([x for x in f1_after_list if x is not None])) if any(x is not None for x in f1_after_list) else None

    # Save summary JSON
    summary = {
        "timestamp": TS,
        "model_version": MODEL_VERSION,
        "scenario": "online_adwin",
        "drifts_count": n_drifts,
        "mean_time_to_detect": mean_ttd,
        "mean_time_to_recover": mean_recover,
        "avg_f1_before": avg_f1_before,
        "avg_f1_after": avg_f1_after,
        "notes": f"PRE_WINDOW_SECONDS={PRE_WINDOW_SECONDS},POST_WINDOW_SECONDS={POST_WINDOW_SECONDS},RECOVERY_THRESHOLD={RECOVERY_THRESHOLD}"
    }
    try:
        summary_path = os.path.join(OUT_DIR, f"summary_{TS}.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info("Saved summary JSON to %s", summary_path)
    except Exception:
        logger.exception("Failed to save summary JSON")

    # insert into ModelMetrics: we will link to most recent PredictionsID if available
    try:
        # Get a fallback PredictionsID: the last inserted prediction in Predictions table (if exists)
        last_pred_id = None
        try:
            rows = safe_read("SELECT ISNULL(MAX(PredictionsID), 0) AS mx FROM Predictions")
            if rows and len(rows) > 0:
                row0 = rows[0]
                if isinstance(row0, dict):
                    last_pred_id = int(row0.get("mx", 0)) if row0.get("mx", 0) else None
                else:
                    last_pred_id = int(row0[0]) if row0[0] else None
            if last_pred_id == 0:
                last_pred_id = None
        except Exception:
            logger.exception("Failed to determine last PredictionsID; will attempt ModelMetrics insert without PredictionsID link (but table requires it)")

        # If no predictions id available, try to insert using 1 as fallback (or skip)
        if last_pred_id is None:
            logger.warning("No PredictionsID found; using PredictionsID=1 as fallback for ModelMetrics insert")
            last_pred_id = 1

        insert_modelmetrics_row_linked(
            predictions_id=last_pred_id,
            model_version=MODEL_VERSION,
            scenario="online_adwin",
            prec=None,
            rec=None,
            f1=None,
            aucpr=None,
            notes=summary.get("notes"),
            meta_config={
                "pre_window": PRE_WINDOW_SECONDS,
                "post_window": POST_WINDOW_SECONDS,
                "recovery_threshold": RECOVERY_THRESHOLD
            }
        )
    except Exception:
        logger.exception("Failed to persist ModelMetrics row")

    # generate comparative plot if sw available and drift events exist
    try:
        if sw is not None and not sw.empty and drift_rows:
            plt.figure(figsize=(12,4))
            sw = sw.sort_values('window_start')
            xs = pd.to_datetime(sw['window_start'])
            ys = sw['f1_binary_attack'] if 'f1_binary_attack' in sw.columns else (sw.get('f1_macro') if 'f1_macro' in sw.columns else None)
            if ys is not None:
                plt.plot(xs, ys, label='f1')
            for r in drift_rows:
                try:
                    ts = pd.to_datetime(r.get('Ts'))
                    plt.axvline(ts, color='red', linestyle='--', alpha=0.6)
                except Exception:
                    continue
            plt.title("F1 (binary attack) over time with drift events")
            plt.xlabel("time"); plt.ylabel("F1")
            plt.tight_layout()
            pth = os.path.join(OUT_DIR, f"f1_with_drifts_{TS}.png")
            plt.savefig(pth); plt.close()
            logger.info("Saved f1+drift plot to %s", pth)
    except Exception:
        logger.exception("Failed to generate comparative plot")

    logger.info("offline scan + summarize finished")

# live polling mode
_stop = False
def _sig_handler(sig, frame):
    global _stop
    logger.info("Signal %s received, stopping live polling...", sig)
    _stop = True
signal.signal(signal.SIGINT, _sig_handler)
signal.signal(signal.SIGTERM, _sig_handler)

def live_polling(drift_monitor: DriftMonitor, poll_interval: float = 5.0, start_wfid: Optional[int] = None, fetch_limit: int = 100):
    logger.info("Starting live polling")
    last_wfid = start_wfid or 0
    # get current max if not provided
    if last_wfid == 0:
        try:
            r = safe_read(f"SELECT MAX(WindowFeaturesID) as mx FROM [{TABLE_NAME}]")
            if r and len(r) > 0:
                mv = r[0]
                v = mv.get("mx") if isinstance(mv, dict) else mv[0]
                if v is not None:
                    last_wfid = int(v)
        except Exception:
            logger.exception("Failed to get initial max WindowFeaturesID; start from 0")

    while not _stop:
        try:
            sql = f"SELECT TOP {fetch_limit} {SELECT_CLAUSE} FROM [{TABLE_NAME}] WHERE WindowFeaturesID > ? ORDER BY WindowStart ASC"
            rows = safe_read(sql, (last_wfid,))
            if rows:
                df = pd.DataFrame(rows) if isinstance(rows[0], dict) else pd.DataFrame(rows)
                if 'WindowStart' in df.columns:
                    df['WindowStart_dt'] = pd.to_datetime(df['WindowStart'], errors='coerce')
                    df = df.sort_values('WindowStart_dt').reset_index(drop=True)
                for _, row in df.iterrows():
                    wf_id = int(row.get("WindowFeaturesID")) if row.get("WindowFeaturesID") is not None else None
                    metrics_snapshot = {
                        "pps": float(row.get("Pps")) if "Pps" in row and not pd.isna(row.get("Pps")) else None,
                        "bps": float(row.get("Bps")) if "Bps" in row and not pd.isna(row.get("Bps")) else None,
                        "entropy_srcip": float(row.get("EntropySrcIP")) if "EntropySrcIP" in row and not pd.isna(row.get("EntropySrcIP")) else None
                    }
                    if any(v is not None for v in metrics_snapshot.values()):
                        try:
                            drift_monitor.process_window(metrics_snapshot)
                        except Exception:
                            logger.exception("drift_monitor.process_window failed for wf %s", wf_id)
                    if wf_id:
                        last_wfid = max(last_wfid, wf_id)
            time.sleep(poll_interval)
        except Exception:
            logger.exception("Exception in live polling loop; sleeping briefly")
            time.sleep(poll_interval)
    logger.info("Live polling stopped.")

# --- adaptation callback: try HTTP POST, fallback to DB insert ---
def adaptation_callback_http(model_version: str, metric_name: str, old_value: Optional[float], new_value: Optional[float]):
    payload = {
        "metric_name": metric_name,
        "model_version": model_version,
        "old_value": old_value,
        "new_value": new_value
    }
    try:
        # import here to avoid hard dependency if requests not installed in some contexts
        import requests
        logger.info("Calling adaptation endpoint %s payload=%s", ADAPTATION_ENDPOINT, payload)
        resp = requests.post(ADAPTATION_ENDPOINT, json=payload, timeout=10)
        try:
            status_text = resp.text[:1000]
        except Exception:
            status_text = "<no-body>"
        logger.info("Adaptation endpoint response: %s %s", resp.status_code, status_text)
        return
    except Exception:
        logger.exception("Failed to POST to adaptation endpoint; falling back to DB AdaptationActions insert")

    # fallback: try to create and insert into AdaptationActions table
    try:
        safe_execute("""
        IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='AdaptationActions' AND xtype='U')
        CREATE TABLE AdaptationActions (
            ActionID INT IDENTITY(1,1) PRIMARY KEY,
            ModelVersion NVARCHAR(50),
            Ts DATETIME DEFAULT(GETDATE()),
            TriggerMetric NVARCHAR(100),
            OldValue FLOAT NULL,
            NewValue FLOAT NULL,
            Action NVARCHAR(200),
            Notes NVARCHAR(500) NULL
        )
        """)
    except Exception:
        logger.debug("AdaptationActions creation attempt failed or table exists (continuing)")

    try:
        safe_execute(
            "INSERT INTO AdaptationActions (ModelVersion, TriggerMetric, OldValue, NewValue, Action) VALUES (?, ?, ?, ?, ?)",
            (model_version, metric_name, old_value, new_value, "fallback_trigger")
        )
        logger.info("Inserted fallback AdaptationActions row for metric %s", metric_name)
    except Exception:
        logger.exception("Failed fallback AdaptationActions insert; adaptation event lost")

# CLI
def main():
    parser = argparse.ArgumentParser(description="Drift integration Day4 (online+adwin)")
    parser.add_argument("--run", action="store_true", help="Offline scan + summarize")
    parser.add_argument("--live", action="store_true", help="Live polling mode")
    parser.add_argument("--preview", action="store_true", help="Preview some rows")
    parser.add_argument("--force-start-wfid", type=int, default=None)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    args = parser.parse_args()

    # create DriftMonitor with adaptation callback pointing to online_processor endpoint
    dm = DriftMonitor(model_version=MODEL_VERSION, metrics=["pps","bps","entropy_srcip"], thresholds=None, adaptation_callback=adaptation_callback_http)
    logger.info("DriftMonitor created with adaptation callback to %s", ADAPTATION_ENDPOINT)

    if args.preview:
        try:
            rows = safe_read(f"SELECT TOP {min(50,args.limit)} {SELECT_CLAUSE} FROM [{TABLE_NAME}] ORDER BY WindowStart ASC")
            if rows:
                df = pd.DataFrame(rows) if isinstance(rows[0], dict) else pd.DataFrame(rows)
                print(df.head(50).to_string(index=False))
            else:
                logger.warning("No rows found for preview")
        except Exception:
            logger.exception("Preview failed")
        return

    if args.run:
        offline_drift_scan_and_summarize(dm, force_start_wfid=args.force_start_wfid, batch_size=args.limit)
        return

    if args.live:
        live_polling(dm, poll_interval=args.poll_interval, start_wfid=args.force_start_wfid, fetch_limit=args.limit)
        return

    parser.print_help()

if __name__ == "__main__":
    main()
