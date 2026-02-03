#!/usr/bin/env python3
# online_drift_conformal.py
# ONLINE + ADWIN + CONFORMAL experiment runner (fixed ORDER BY / TOP issue)
import os
import sys
sys.path.append('/app')
import time
import json
import logging
from typing import Optional, Dict, Any, List
import numpy as np
import pandas as pd

# project imports
from db_client import read_query, execute
from drift.detector import DriftMonitor
from models.online_model import OnlineModel
from conformal.icp import InductiveConformalPredictor

# metrics
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("online_drift_conformal")

# ------------ config -------------
OUT_DIR = os.environ.get("OUT_DIR", "/experiments/online_adwin_conformal")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_PATH = os.environ.get("MODEL_PATH", "/models/river_model.pkl")
CALIB_PATH = os.environ.get("CALIB_PATH", "/data_py/calib.json")
ALPHA = float(os.environ.get("CONFORMAL_ALPHA", "0.1"))
MODEL_VERSION = os.environ.get("MODEL_VERSION", "v1_baseline")
LIMIT = int(os.environ.get("EXP_LIMIT", "10000"))
FORCE_START_WFID = int(os.environ.get("FORCE_START_WFID", "1"))

TRACKED_METRICS = ["pps", "bps", "entropy_srcip"]

# ---------------- helpers --------------
def fetch_window_features(limit: Optional[int] = None, min_wfid: Optional[int] = None) -> pd.DataFrame:
    """
    Use read_query(sql) with a single argument. Build SQL so that ORDER BY is only in the final statement
    (no ORDER BY inside derived tables) to be SQL Server compatible.
    """
    select_cols = ("WindowFeaturesID, WindowStart, WindowEnd, FlowCount, Pps, Bps, "
                   "EntropySrcIP, EntropyDstIP, TopUdpRatio, SynRatio, Label")
    where_clauses = []
    if min_wfid is not None:
        try:
            mv = int(min_wfid)
            where_clauses.append(f"WindowFeaturesID >= {mv}")
        except Exception:
            logger.warning("Invalid min_wfid provided (%s) — ignoring filter", repr(min_wfid))

    where_sql = (" WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
    order_sql = " ORDER BY WindowStart ASC"

    if limit is not None and int(limit) > 0:
        # Direct query with TOP and ORDER BY — no derived table
        sql = f"SELECT TOP {int(limit)} {select_cols} FROM WindowFeaturesExtended{where_sql}{order_sql}"
    else:
        sql = f"SELECT {select_cols} FROM WindowFeaturesExtended{where_sql}{order_sql}"

    rows = read_query(sql)  # single-arg usage
    if not rows:
        return pd.DataFrame()
    if isinstance(rows[0], dict):
        df = pd.DataFrame(rows)
    else:
        cols = ["WindowFeaturesID", "WindowStart", "WindowEnd", "FlowCount", "Pps", "Bps",
                "EntropySrcIP", "EntropyDstIP", "TopUdpRatio", "SynRatio", "Label"]
        try:
            df = pd.DataFrame(rows, columns=cols)
        except Exception:
            df = pd.DataFrame(rows)
    return df

def build_payload_from_row(row: pd.Series) -> Dict[str, Any]:
    def _safe(v):
        return None if (v is None or (isinstance(v, float) and np.isnan(v))) else v
    payload = {
        "flow_count": _safe(row.get("FlowCount") or row.get("flowcount") or row.get("flow_count")),
        "pps": _safe(row.get("Pps") or row.get("pps")),
        "bps": _safe(row.get("Bps") or row.get("bps")),
        "entropy_srcip": _safe(row.get("EntropySrcIP") or row.get("Entropy_SrcIP") or row.get("entropy_srcip")),
        "entropy_dstip": _safe(row.get("EntropyDstIP") or row.get("entropy_dstip")),
        "top_udp_ratio": _safe(row.get("TopUdpRatio") or row.get("top_udp_ratio")),
        "syn_ratio": _safe(row.get("SynRatio") or row.get("syn_ratio")),
    }
    return {k: v for k, v in payload.items() if v is not None}

def ensure_predictions_columns():
    try:
        execute("""
        IF COL_LENGTH('dbo.Predictions', 'ConformalPvalue') IS NULL
        ALTER TABLE Predictions ADD ConformalPvalue FLOAT NULL
        """)
    except Exception:
        logger.debug("Prediction ConformalPvalue column may already exist or creation failed (continuing).")
    try:
        execute("""
        IF COL_LENGTH('dbo.Predictions', 'FinalLabel') IS NULL
        ALTER TABLE Predictions ADD FinalLabel NVARCHAR(200) NULL
        """)
    except Exception:
        logger.debug("Prediction FinalLabel column may already exist or creation failed (continuing).")

def get_next_prediction_id() -> int:
    try:
        rows = read_query("SELECT ISNULL(MAX(PredictionsID), 0) + 1 AS nxt FROM Predictions")
        if isinstance(rows[0], dict) and 'nxt' in rows[0]:
            return int(rows[0]['nxt'])
        return int(rows[0][0])
    except Exception:
        logger.exception("Failed to get next prediction id; fallback to 1")
        return 1

def get_next_modelmetrics_id() -> int:
    """
    Compute next ModelMetricsID in case the ModelMetrics table does not have IDENTITY set.
    This is a pragmatic fallback to avoid INSERT failing when the column is non-IDENTITY and NOT NULL.
    Note: this is subject to race conditions in highly concurrent environments.
    """
    try:
        rows = read_query("SELECT ISNULL(MAX(ModelMetricsID), 0) + 1 AS nxt FROM ModelMetrics")
        if isinstance(rows[0], dict) and 'nxt' in rows[0]:
            return int(rows[0]['nxt'])
        return int(rows[0][0])
    except Exception:
        logger.exception("Failed to get next ModelMetricsID; fallback to 1")
        return 1

def insert_prediction_row(wf_id: int, ts_str: str, prediction_label: Optional[str],
                          prediction_prob_predicted: Optional[float],
                          prediction_prob_attack: Optional[float],
                          prediction_proba_json: Optional[str],
                          conformal_pvalue: Optional[float],
                          final_label: Optional[str], latency_ms: float) -> Optional[int]:
    try:
        ensure_predictions_columns()
        pid = get_next_prediction_id()
        sql = """
            INSERT INTO Predictions (
                PredictionsID, WindowFeaturesID, Ts, PredictionLabel,
                PredictionProbPredicted, PredictionProbAttack, PredictionProbaJson,
                ConformalPvalue, FinalLabel, Latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (pid, wf_id, ts_str, prediction_label, prediction_prob_predicted,
                  prediction_prob_attack, prediction_proba_json, conformal_pvalue,
                  final_label, latency_ms)
        execute(sql, params)
        logger.debug("Inserted prediction id=%s wf=%s final_label=%s pval=%s", pid, wf_id, final_label, conformal_pvalue)
        return int(pid)
    except Exception:
        logger.exception("Failed to insert prediction for wf %s", wf_id)
        return None

def ensure_modelmetrics_table():
    try:
        execute("""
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
    except Exception:
        logger.exception("Failed to ensure ModelMetrics table exists (continuing)")

# ---------------- main flow ----------------
def run_experiment():
    logger.info("Loading online model from %s", MODEL_PATH)
    model = OnlineModel(model_path=MODEL_PATH)
    logger.info("Model loaded.")

    # Fetch WF rows early to infer classes if needed
    df_wf = fetch_window_features(limit=LIMIT, min_wfid=FORCE_START_WFID)
    if df_wf.empty:
        logger.error("No WindowFeatures rows to process. Exiting.")
        return
    logger.info("Loaded %d WF rows", len(df_wf))

    # Infer classes robustly (calib -> model -> probe -> labels -> fallback)
    inferred_classes = None

    # 1) calib file meta.classes
    try:
        if os.path.exists(CALIB_PATH):
            with open(CALIB_PATH, "r", encoding="utf-8") as f:
                payload = json.load(f)
            meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
            cs = meta.get("classes") if isinstance(meta, dict) else None
            if cs and isinstance(cs, list) and len(cs) > 0:
                inferred_classes = [str(c) for c in cs]
                logger.info("Inferred classes from calibration file: %s", inferred_classes)
    except Exception:
        logger.debug("Calibration read failed during classes inference", exc_info=True)

    # 2) model.classes_ or model.get_classes()
    if inferred_classes is None:
        try:
            mc = getattr(model, "classes_", None)
            if mc is not None:
                inferred_classes = [str(c) for c in mc]
                logger.info("Inferred classes from model.classes_: %s", inferred_classes)
            else:
                if hasattr(model, "get_classes") and callable(getattr(model, "get_classes")):
                    mc = model.get_classes()
                    if mc:
                        inferred_classes = [str(c) for c in mc]
                        logger.info("Inferred classes from model.get_classes(): %s", inferred_classes)
        except Exception:
            logger.debug("Model classes inference failed", exc_info=True)

    # 3) probe model.predict on first sample
    if inferred_classes is None:
        try:
            sample_row = df_wf.iloc[0]
            sample_payload = build_payload_from_row(sample_row)
            try:
                sample_pred = model.predict(sample_payload)
            except Exception:
                sample_pred = None
            if isinstance(sample_pred, (list, tuple)) and len(sample_pred) >= 4 and isinstance(sample_pred[3], dict):
                inferred_classes = sorted([str(k) for k in sample_pred[3].keys()])
                logger.info("Inferred classes from model.predict() proba_dict keys: %s", inferred_classes)
            elif isinstance(sample_pred, (list, tuple)) and len(sample_pred) >= 1:
                pred_label = sample_pred[0]
                if pred_label is not None:
                    inferred_classes = [str(pred_label)]
                    logger.info("Inferred single class from sample predict: %s", inferred_classes)
        except Exception:
            logger.debug("Probing model.predict for classes failed", exc_info=True)

    # 4) derive from df_wf.Label
    if inferred_classes is None:
        try:
            if 'Label' in df_wf.columns:
                unique_labels = df_wf['Label'].dropna().astype(str).str.strip().unique().tolist()
                unique_labels = [s for s in unique_labels if s != ""]
                if len(unique_labels) > 0:
                    inferred_classes = [str(x) for x in sorted(unique_labels)]
                    logger.info("Inferred classes from WindowFeatures labels: %s", inferred_classes)
        except Exception:
            logger.debug("Failed to infer classes from df_wf.Label", exc_info=True)

    # 5) fallback
    if inferred_classes is None or len(inferred_classes) == 0:
        inferred_classes = ["benign", "attack"]
        logger.warning("Could not infer classes — falling back to %s. Provide calibration/model.classes_ for better results.", inferred_classes)

    # Create ICP
    try:
        icp = InductiveConformalPredictor(model=model, classes=inferred_classes, mondrian=True)
        try:
            if os.path.exists(CALIB_PATH):
                icp.load_calibration(CALIB_PATH)
                logger.info("Loaded calibration into ICP from %s", CALIB_PATH)
        except Exception:
            logger.exception("Failed to load calibration into ICP (continuing without calibration)")
        icp_calibrated = False
        nonconf_method = "one_minus_p"  # default

        # try to detect calibration meta if present on ICP object or on CALIB file
        try:
            # if your ICP exposes a meta attr or you previously saved meta -> try to detect
            if hasattr(icp, "meta") and isinstance(getattr(icp, "meta"), dict):
                nonconf_method = icp.meta.get("nonconformity", nonconf_method)
        except Exception:
            pass

        # Quick runtime probe: ask ICP for p-values on a uniform input and see if results are sensible
        try:
            test_prob = np.ones(len(icp.classes_), dtype=float) / float(len(icp.classes_))
            # build nonconformity according to assumed method
            eps = 1e-12
            if nonconf_method == "neglog":
                test_nonconf = -np.log(test_prob + eps)
            else:
                test_nonconf = 1.0 - test_prob
            test_p = None
            try:
                test_p = icp._pvalues_for_sample(test_nonconf, mondrian_val=None)
            except Exception:
                # some implementations may expect different signature; try without mondrian_val arg
                test_p = icp._pvalues_for_sample(test_nonconf)
            # check if test_p contains nonzero sensible values
            if isinstance(test_p, dict):
                if any((v is not None and float(v) > 1e-12) for v in test_p.values()):
                    icp_calibrated = True
            elif isinstance(test_p, (list, tuple, np.ndarray)):
                arr = np.asarray(test_p, dtype=float)
                if arr.size > 0 and (arr > 1e-12).any():
                    icp_calibrated = True
            else:
                # numeric scalar
                try:
                    if float(test_p) > 1e-12:
                        icp_calibrated = True
                except Exception:
                    icp_calibrated = False
        except Exception:
            icp_calibrated = False

        if not icp_calibrated:
            logger.warning("ICP appears UNCALIBRATED or calibration invalid. p-values will be unreliable. "
                           "Check CALIB_PATH=%s and ensure calibration nonconformity method matches (one_minus_p vs neglog).",
                           CALIB_PATH)
        else:
            logger.info("ICP calibration check passed (method=%s).", nonconf_method)
    except Exception:
        logger.exception("Failed to instantiate InductiveConformalPredictor with classes=%s", inferred_classes)
        raise

    # Init DriftMonitor
    dm = DriftMonitor(model_version=MODEL_VERSION, metrics=TRACKED_METRICS, thresholds=None, adaptation_callback=None)
    logger.info("DriftMonitor initialized for metrics=%s", TRACKED_METRICS)

    results_rows = []
    inserted_prediction_ids: List[int] = []

    for idx, r in df_wf.iterrows():
        try:
            wf_id = int(r['WindowFeaturesID'])
        except Exception:
            logger.warning("Row without WindowFeaturesID at index %s — skipping", idx)
            continue

        payload = build_payload_from_row(r)
        metrics_snapshot = {
            "pps": float(payload.get("pps")) if payload.get("pps") is not None else None,
            "bps": float(payload.get("bps")) if payload.get("bps") is not None else None,
            "entropy_srcip": float(payload.get("entropy_srcip")) if payload.get("entropy_srcip") is not None else None
        }
        try:
            dm.process_window(metrics_snapshot)
        except Exception:
            logger.exception("DriftMonitor.process_window failed for wf %s", wf_id)

        t0 = time.time()
        try:
            pred_result = model.predict(payload)
        except Exception:
            logger.exception("Model.predict failed for wf %s — skipping", wf_id)
            continue
        latency = time.time() - t0

        pred_label = None; prob_predicted = None; prob_attack = None; proba_dict = None
        if isinstance(pred_result, (list, tuple)):
            if len(pred_result) >= 1:
                pred_label = pred_result[0]
            if len(pred_result) >= 2:
                try: prob_predicted = float(pred_result[1])
                except Exception: prob_predicted = None
            if len(pred_result) >= 3:
                try: prob_attack = float(pred_result[2])
                except Exception: prob_attack = None
            if len(pred_result) >= 4:
                proba_dict = pred_result[3] if isinstance(pred_result[3], dict) else None
        else:
            pred_label = pred_result

        # Build probability dict (robust mapping from model labels/proba to icp.classes_)
        def map_label_to_icp_class(label, classes):
            """Map a model label (e.g. 'Portmap', 'Syn', 'BENIGN') to one of icp.classes_.
               Strategy:
               1) case-insensitive exact match;
               2) if 'benign' present in classes, treat anything != 'benign' as attack (or map to first non-benign class);
               3) substring fuzzy match fallback;
               4) final fallback -> first class.
            """
            if label is None:
                return None
            s = str(label).strip().lower()
            cls_list = [str(c).strip().lower() for c in icp.classes_]
            # exact match
            for orig_c, lc in zip(icp.classes_, cls_list):
                if lc == s:
                    return orig_c
            # explicit benign/attack collapsing
            if 'benign' in cls_list:
                if s == 'benign':
                    return icp.classes_[cls_list.index('benign')]
                # map any non-benign to 'attack' if available, else to first non-benign
                if 'attack' in cls_list:
                    return icp.classes_[cls_list.index('attack')]
                for i, lc in enumerate(cls_list):
                    if lc != 'benign':
                        return icp.classes_[i]
            # substring / partial match
            for orig_c, lc in zip(icp.classes_, cls_list):
                if lc in s or s in lc:
                    return orig_c
            # fallback
            return icp.classes_[0]

        prob_vec_dict = {}
        if proba_dict:
            # aggregate probabilities from model's proba dict into icp.classes_
            agg = {c: 0.0 for c in icp.classes_}
            total = 0.0
            for k, v in proba_dict.items():
                try:
                    pv = float(v)
                except Exception:
                    pv = 0.0
                total += pv
                mapped = map_label_to_icp_class(k, icp.classes_)
                agg[mapped] = agg.get(mapped, 0.0) + pv
            if total <= 0.0:
                # fallback to uniform if proba sum is zero
                prob_vec_dict = {c: 1.0 / len(icp.classes_) for c in icp.classes_}
            else:
                # normalize aggregated probs
                prob_vec_dict = {c: agg.get(c, 0.0) / total for c in icp.classes_}
        else:
            # no detailed proba dict available — build coarse probabilities mapped to icp.classes_
            mapped_pred = map_label_to_icp_class(pred_label, icp.classes_) if pred_label is not None else None
            if mapped_pred is None:
                prob_vec_dict = {c: 1.0 / len(icp.classes_) for c in icp.classes_}
            else:
                p_main = float(prob_predicted) if prob_predicted is not None else 0.99
                p_main = max(0.0, min(1.0, p_main))
                n_other = max(1, len(icp.classes_) - 1)
                other_share = max(0.0, 1.0 - p_main)
                per_other = other_share / n_other
                for c in icp.classes_:
                    prob_vec_dict[c] = p_main if str(c) == str(mapped_pred) else per_other

        # final safety: normalize to sum=1 (guard numerical issues)
        ssum = sum(float(v) for v in prob_vec_dict.values()) if prob_vec_dict else 0.0
        if ssum <= 0.0:
            prob_vec_dict = {c: 1.0 / len(icp.classes_) for c in icp.classes_}
            ssum = 1.0
        else:
            if abs(ssum - 1.0) > 1e-6:
                for c in prob_vec_dict:
                    prob_vec_dict[c] = float(prob_vec_dict[c]) / ssum

        prob_vec = np.array([prob_vec_dict.get(c, 0.0) for c in icp.classes_], dtype=float)

        # --- compute conformal p-values (fixed: feed nonconformity scores, add debug and fallbacks) ---
        try:
            # safety normalize prob_vec
            prob_vec = np.asarray(prob_vec, dtype=float)
            if prob_vec.size == 0:
                prob_vec = np.ones(len(icp.classes_), dtype=float) / len(icp.classes_)
            else:
                ssum_local = float(prob_vec.sum())
                if ssum_local <= 0.0:
                    prob_vec = np.ones_like(prob_vec) / len(prob_vec)
                else:
                    prob_vec = prob_vec / ssum_local

            # convert probabilities -> nonconformity scores
            # common choices: nonconf = 1 - p  OR  nonconf = -np.log(p + eps)
            # 1-p is simple and compatible with many ICP calibrations done on probs.
            eps = 1e-12
            nonconformity = 1.0 - prob_vec
            # if your ICP was calibrated on -log(p) scores, uncomment next line:
            # nonconformity = -np.log(prob_vec + eps)

            # choose mondrian key: must be one of icp.classes_ when mondrian=True
            mapped_for_mondrian = map_label_to_icp_class(pred_label, icp.classes_) if getattr(icp, "mondrian",
                                                                                              False) else None

            # call ICP p-value routine with nonconformity vector
            # Note: using the internal method as before, but passing nonconformity (not probabilities)
            pvals = icp._pvalues_for_sample(nonconformity, mondrian_val=mapped_for_mondrian)

            # normalize keys for lookup (defensive)
            p_for_pred = None
            if isinstance(pvals, dict) and len(pvals) > 0:
                key_map = {str(k).strip().lower(): v for k, v in pvals.items()}
                if mapped_for_mondrian is not None:
                    p_for_pred = key_map.get(str(mapped_for_mondrian).strip().lower())
                if p_for_pred is None and pred_label is not None:
                    p_for_pred = key_map.get(str(pred_label).strip().lower())
                # final fallback: pick the maximum p-value (most conforming class)
                if p_for_pred is None:
                    try:
                        p_for_pred = float(max(pvals.values()))
                    except Exception:
                        p_for_pred = None
            else:
                # if pvals not dict, try to coerce numeric
                try:
                    p_for_pred = float(pvals)
                except Exception:
                    p_for_pred = None

        except Exception:
            logger.exception("ICP p-values failed for wf %s", wf_id)
            pvals = {}
            p_for_pred = None

        # debug: show what we fed and what p-values we got (will help troubleshooting)
        try:
            logger.debug(
                "ICP classes=%s prob_vec_sum=%.6f nonconf_min=%.6f nonconf_max=%.6f p_for_pred=%s pvals_keys=%s",
                getattr(icp, "classes_", getattr(icp, "classes", icp.classes_)),
                float(prob_vec.sum()),
                float(np.min(nonconformity)) if np.size(nonconformity) else None,
                float(np.max(nonconformity)) if np.size(nonconformity) else None,
                p_for_pred,
                list(pvals.keys()) if isinstance(pvals, dict) else None)
        except Exception:
            pass

        logger.debug("WF %s pred=%s mapped_pred=%s prob_vec_sum=%.6f p_for_pred=%s pvals_keys=%s",
                     wf_id, pred_label, mapped_pred_label if 'mapped_pred_label' in locals() else None,
                     float(prob_vec.sum()), p_for_pred, list(pvals.keys()) if isinstance(pvals, dict) else None)

        final_label_conformal = pred_label
        is_unknown = False
        try:
            if p_for_pred is None:
                final_label_conformal = "Unknown"; is_unknown = True
            else:
                if float(p_for_pred) < ALPHA:
                    final_label_conformal = "Unknown"; is_unknown = True
                else:
                    is_unknown = False
        except Exception:
            final_label_conformal = "Unknown"; is_unknown = True

        ts_str = time.strftime("%Y-%m-%d %H:%M:%S")
        pid = insert_prediction_row(
            wf_id=wf_id,
            ts_str=ts_str,
            prediction_label=str(pred_label) if pred_label is not None else None,
            prediction_prob_predicted=float(prob_predicted) if prob_predicted is not None else None,
            prediction_prob_attack=float(prob_attack) if prob_attack is not None else None,
            prediction_proba_json=json.dumps(prob_vec_dict, ensure_ascii=False),
            conformal_pvalue=float(p_for_pred) if p_for_pred is not None else None,
            final_label=str(final_label_conformal) if final_label_conformal is not None else None,
            latency_ms=latency * 1000.0
        )
        if pid is not None:
            inserted_prediction_ids.append(pid)

        results_rows.append({
            "PredictionsID": pid,
            "WindowFeaturesID": wf_id,
            "WindowStart": str(r.get("WindowStart")),
            "Label": r.get("Label"),
            "Predicted": pred_label,
            "PredProb": prob_predicted,
            "PredProbAttack": prob_attack,
            "ConformalPvalue": p_for_pred,
            "FinalLabel": final_label_conformal,
            "IsUnknown": bool(is_unknown),
            "Latency_ms": latency * 1000.0
        })

    # Save results CSV
    df_res = pd.DataFrame(results_rows)
    csv_path = os.path.join(OUT_DIR, "exp_results.csv")
    try:
        df_res.to_csv(csv_path, index=False)
        logger.info("Saved experiment results to %s", csv_path)
    except Exception:
        logger.exception("Failed to save exp_results.csv")

    # Compute UDR and aggregated metrics
    try:
        attacks_mask = df_res['Label'].notna() & (df_res['Label'].astype(str).str.strip().str.lower() != "benign")
        benign_mask = df_res['Label'].isna() | (df_res['Label'].astype(str).str.strip().str.lower() == "benign")
        total_att = int(attacks_mask.sum())
        total_ben = int(benign_mask.sum())
        unknown_att = int(df_res.loc[attacks_mask, 'IsUnknown'].sum()) if total_att > 0 else 0
        unknown_ben = int(df_res.loc[benign_mask, 'IsUnknown'].sum()) if total_ben > 0 else 0
        udr_attack = float(unknown_att / total_att) if total_att > 0 else None
        udr_benign = float(unknown_ben / total_ben) if total_ben > 0 else None
        avg_latency_ms = float(df_res['Latency_ms'].mean()) if len(df_res) > 0 else None
    except Exception:
        logger.exception("Failed to compute UDR/summary stats")
        udr_attack = udr_benign = avg_latency_ms = None
        total_att = total_ben = unknown_att = unknown_ben = 0

    # Compute precision/recall/f1 on FinalLabel (skip Unknown)
    try:
        df_eval = df_res.copy()
        df_eval['y_true_bin'] = df_eval['Label'].fillna('benign').astype(str).str.strip().str.lower().apply(lambda x: 1 if x != 'benign' else 0)
        def final_to_bin(x):
            if x is None:
                return None
            s = str(x).strip().lower()
            if s == 'unknown':
                return None
            return 1 if s != 'benign' else 0
        df_eval['y_pred_bin'] = df_eval['FinalLabel'].apply(final_to_bin)
        mask_valid = df_eval['y_pred_bin'].notna()
        if mask_valid.sum() > 0:
            y_true_v = df_eval.loc[mask_valid, 'y_true_bin'].astype(int).values
            y_pred_v = df_eval.loc[mask_valid, 'y_pred_bin'].astype(int).values
            prec = precision_score(y_true_v, y_pred_v, pos_label=1, zero_division=0)
            rec = recall_score(y_true_v, y_pred_v, pos_label=1, zero_division=0)
            f1 = f1_score(y_true_v, y_pred_v, pos_label=1, zero_division=0)
        else:
            prec = rec = f1 = None
    except Exception:
        logger.exception("Failed compute precision/recall/f1")
        prec = rec = f1 = None

    # AUC-PR if PredProbAttack present
    try:
        if 'PredProbAttack' in df_res.columns and df_res['PredProbAttack'].notna().any():
            y = df_res['Label'].fillna('benign').astype(str).str.strip().str.lower().apply(lambda x: 1 if x != 'benign' else 0).values
            scores = df_res['PredProbAttack'].fillna(0.0).astype(float).values
            aucpr = float(average_precision_score(y, scores))
        else:
            aucpr = None
    except Exception:
        logger.exception("Failed compute AucPR")
        aucpr = None

    summary = {
        "timestamp": time.strftime("%Y%m%dT%H%M%SZ"),
        "model_version": MODEL_VERSION,
        "scenario": "online_adwin_conformal",
        "n_rows": len(df_res),
        "total_attacks": total_att,
        "total_benign": total_ben,
        "unknown_attacks": unknown_att,
        "unknown_benign": unknown_ben,
        "udr_attack": udr_attack,
        "udr_benign": udr_benign,
        "avg_latency_ms": avg_latency_ms,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "aucpr": aucpr,
        "notes": f"alpha={ALPHA}"
    }

    try:
        with open(os.path.join(OUT_DIR, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info("Saved summary to %s", os.path.join(OUT_DIR, "summary.json"))
    except Exception:
        logger.exception("Failed to write summary.json")

    # Sliding-window metrics (simple reuse)
    try:
        df_res['WindowStart_dt'] = pd.to_datetime(df_res['WindowStart'], errors='coerce')
        if df_res['WindowStart_dt'].notna().any():
            ws_min = df_res['WindowStart_dt'].min()
            ws_max = df_res['WindowStart_dt'].max()
            window_size = pd.Timedelta(seconds=300); step = pd.Timedelta(seconds=60)
            rows = []
            cur = ws_min
            while cur <= ws_max:
                wnd_end = cur + window_size
                sub = df_res[(df_res['WindowStart_dt'] >= cur) & (df_res['WindowStart_dt'] < wnd_end)]
                n = len(sub)
                if n > 0:
                    y_true = sub['Label'].fillna('benign').astype(str).str.strip().str.lower().apply(lambda x: 'attack' if x != 'benign' else 'benign')
                    y_pred = sub['FinalLabel'].fillna('__missing__').astype(str).str.strip().str.lower().apply(lambda x: ('attack' if x != 'benign' and x != 'unknown' else ('benign' if x == 'benign' else '__missing__')))
                    mask = (y_pred != '__missing__')
                    if mask.sum() > 0:
                        try:
                            f1_w = f1_score(y_true[mask], y_pred[mask], pos_label='attack')
                            p_w = precision_score(y_true[mask], y_pred[mask], pos_label='attack', zero_division=0)
                            r_w = recall_score(y_true[mask], y_pred[mask], pos_label='attack', zero_division=0)
                        except Exception:
                            f1_w = p_w = r_w = None
                    else:
                        f1_w = p_w = r_w = None
                else:
                    f1_w = p_w = r_w = None
                rows.append({"window_start": cur, "window_end": wnd_end, "n": n, "f1_binary_attack": f1_w, "precision_binary_attack": p_w, "recall_binary_attack": r_w})
                cur += step
            sw_df = pd.DataFrame(rows)
            sw_path = os.path.join(OUT_DIR, "sliding_windows.csv")
            sw_df.to_csv(sw_path, index=False)
            logger.info("Saved sliding windows to %s", sw_path)
    except Exception:
        logger.exception("Failed compute sliding windows")

    # Insert summary row to ModelMetrics linked to last inserted PredictionsID
    # Insert summary row to ModelMetrics linked to last inserted PredictionsID
    try:
        ensure_modelmetrics_table()
        if len(inserted_prediction_ids) == 0:
            logger.warning("No predictions inserted; skipping ModelMetrics insert.")
        else:
            last_pid = int(inserted_prediction_ids[-1])

            # Try explicit insertion including ModelMetricsID (for DBs where ModelMetricsID is NOT IDENTITY)
            mm_id = get_next_modelmetrics_id()
            try:
                sql_explicit = (
                    "INSERT INTO ModelMetrics "
                    "(ModelMetricsID, PredictionsID, ModelVersion, Ts, Scenario, Precision, Recall, F1, AucPR, Notes) "
                    "VALUES (?, ?, ?, GETDATE(), ?, ?, ?, ?, ?, ?)"
                )
                params_explicit = (
                    mm_id,
                    last_pid,
                    MODEL_VERSION,
                    "online_adwin_conformal",
                    prec,
                    rec,
                    f1,
                    aucpr,
                    json.dumps({"alpha": ALPHA}, ensure_ascii=False)
                )
                execute(sql_explicit, params_explicit)
                logger.info(
                    "Inserted aggregated metrics into ModelMetrics linked to PredictionsID=%s (ModelMetricsID=%s)",
                    last_pid, mm_id
                )
            except Exception:
                logger.exception("Failed to insert into ModelMetrics with explicit ModelMetricsID; trying without explicit ID as a fallback")
                # Fallback: try to insert without explicit ModelMetricsID (works when column is IDENTITY)
                try:
                    sql_fallback = (
                        "INSERT INTO ModelMetrics "
                        "(PredictionsID, ModelVersion, Ts, Scenario, Precision, Recall, F1, AucPR, Notes) "
                        "VALUES (?, ?, GETDATE(), ?, ?, ?, ?, ?, ?)"
                    )
                    params_fallback = (
                        last_pid,
                        MODEL_VERSION,
                        "online_adwin_conformal",
                        prec,
                        rec,
                        f1,
                        aucpr,
                        json.dumps({"alpha": ALPHA}, ensure_ascii=False)
                    )
                    execute(sql_fallback, params_fallback)
                    logger.info(
                        "Inserted aggregated metrics into ModelMetrics linked to PredictionsID=%s (fallback no explicit ID)",
                        last_pid
                    )
                except Exception:
                    logger.exception("Failed to insert into ModelMetrics (both explicit-id and fallback methods failed)")
    except Exception:
        logger.exception("ModelMetrics insertion failure")

    logger.info("Experiment finished. Wrote %d rows; summary: %s", len(df_res), summary)


if __name__ == "__main__":
    run_experiment()
