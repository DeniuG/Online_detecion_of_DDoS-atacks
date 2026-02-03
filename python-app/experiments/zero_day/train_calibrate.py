#!/usr/bin/env python3
# train_and_calibrate_fixed.py
"""
Train model on train_set.csv, calibrate ICP on val_set.csv, save model and calibration JSON,
and insert metadata into existing ModelVersions table (if --db-insert).

Key fixes implemented here (addressing problems 1..6):
- Consistent determination of 'Unknown' final_label from parsed p_values -> unknown iff candidate_count != 1.
- Robust parsing of p_values (handles JSON strings, lists, arrays, dicts, scalars).
- Mapping of unnamed/indexed p_values (0..N-1) to label names using label encoder / provided classes.
- Fallback when candidate_count == 0: choose argmax as single candidate (avoid zero-candidate rows).
- Single shared logic to compute candidate counts and final_label used both for results and p_values summary.
- Log differences between any pre-existing final_label and the computed final_label and then make the computed label canonical.
"""
import os
import sys
sys.path.append('/app')
import argparse
import json
import logging
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support, precision_recall_curve, auc

# try xgboost first
try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False

# conformal ICP
from conformal.icp import InductiveConformalPredictor

# db_client - your existing DB helper (must provide execute/read_query/connect as available)
import db_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train_and_calibrate")


def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path)
    return df


def prepare_xy(df: pd.DataFrame, label_col: Optional[str] = None):
    if label_col is None:
        candidates = ["label", "Label", "attack", "attack_type", "class"]
        for c in candidates:
            if c in df.columns:
                label_col = c
                break
    if label_col is None:
        raise RuntimeError("Label column not specified and couldn't be auto-detected.")
    drop_cols = [c for c in df.columns if c.lower() in ("wf_id", "windowfeaturesid", "id", "index")]
    feature_cols = [c for c in df.columns if c != label_col and c not in drop_cols]
    X = df[feature_cols].copy()
    y = df[label_col].copy()
    return X, y, feature_cols, label_col


class SimpleModelWrapper:
    """
    Minimal wrapper to present predict_proba and classes_ to ICP.
    - Ensures features are provided in the expected order (feature_names).
    - Reorders predict_proba columns so that they correspond to label_encoder.classes_ (strings)
      when possible.
    """
    def __init__(self, inner_model, classes_list: List[str], feature_names: Optional[List[str]] = None, label_encoder: Optional[LabelEncoder] = None):
        self.inner = inner_model
        self.feature_names = feature_names[:] if feature_names is not None else None
        self.label_encoder = label_encoder
        if label_encoder is not None:
            self.classes_ = np.array([str(x) for x in label_encoder.classes_])
        else:
            self.classes_ = np.array([str(c) for c in classes_list])

        self._reorder_idxs = None
        try:
            inner_classes = getattr(self.inner, "classes_", None)
            if inner_classes is not None and label_encoder is not None:
                inner_arr = np.asarray(inner_classes)
                idxs = []
                ok = True
                for desired_label in label_encoder.classes_:
                    found = None
                    matches = np.where(inner_arr.astype(str) == str(desired_label))[0]
                    if matches.size > 0:
                        found = int(matches[0])
                    else:
                        try:
                            encoded = int(label_encoder.transform([desired_label])[0])
                            matches = np.where((inner_arr == encoded) | (inner_arr.astype(str) == str(encoded)))[0]
                            if matches.size > 0:
                                found = int(matches[0])
                        except Exception:
                            pass
                    if found is None:
                        ok = False
                        break
                    idxs.append(found)
                if ok and len(idxs) == len(label_encoder.classes_):
                    self._reorder_idxs = idxs
                    logger.info("SimpleModelWrapper: determined reorder mapping for predict_proba columns.")
                else:
                    self._reorder_idxs = None
                    logger.info("SimpleModelWrapper: could not determine safe reorder mapping for predict_proba; will assume inner order matches classes_ or leave as-is.")
            else:
                self._reorder_idxs = None
        except Exception as e:
            logger.warning("SimpleModelWrapper: error computing reorder mapping: %s", e)
            self._reorder_idxs = None

    def _ensure_feature_order(self, X):
        if self.feature_names is not None and hasattr(X, "columns"):
            missing = [c for c in self.feature_names if c not in X.columns]
            if missing:
                logger.warning("Input is missing %d features required by model; filling them with zeros. Missing sample: %s", len(missing), missing[:10])
            Xr = X.reindex(columns=self.feature_names)
            try:
                Xr = Xr.apply(pd.to_numeric, errors='coerce')
            except Exception:
                pass
            Xr = Xr.fillna(0)
            return Xr.values
        if hasattr(X, "values"):
            return X.values
        return np.asarray(X)

    def predict_proba(self, X):
        arr = self._ensure_feature_order(X)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        probs = self.inner.predict_proba(arr)
        if probs.ndim == 1:
            probs = np.vstack([1 - probs, probs]).T
        try:
            if self._reorder_idxs is not None:
                probs = probs[:, self._reorder_idxs]
        except Exception as e:
            logger.warning("Failed to reorder predict_proba columns: %s", e)
        return probs


def train_model(X_train: pd.DataFrame, y_train: np.ndarray, feature_names: List[str], use_xgb: bool = True):
    logger.info("Training model (X shape=%s)...", X_train.shape)
    if use_xgb and XGB_AVAILABLE:
        logger.info("Using XGBoost (XGBClassifier).")
        model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_jobs=4, verbosity=0, random_state=42)
    else:
        logger.info("XGBoost not available or disabled; using RandomForestClassifier.")
        model = RandomForestClassifier(n_estimators=200, n_jobs=4, random_state=42)
    model.fit(X_train.values if hasattr(X_train, "values") else X_train, y_train)
    try:
        inner_classes = getattr(model, "classes_", None)
        if inner_classes is not None:
            logger.info("Trained model classes (inner): %s", list(map(str, inner_classes)))
        else:
            logger.info("Trained model (no classes_ attribute on inner).")
    except Exception:
        pass
    return model


def evaluate_basic(model, X_test, y_test):
    probs = model.predict_proba(X_test.values if hasattr(X_test, "values") else X_test)
    preds = model.classes_[np.argmax(probs, axis=1)]
    p, r, f, _ = precision_recall_fscore_support(y_test, preds, average="macro", zero_division=0)
    try:
        pr_auc_per = []
        for i, cls in enumerate(model.classes_):
            y_true_i = (np.array(y_test) == cls).astype(int)
            y_score_i = probs[:, i]
            precision, recall, _ = precision_recall_curve(y_true_i, y_score_i)
            if recall.size > 1:
                pr_auc = auc(recall, precision)
                pr_auc_per.append(pr_auc)
        pr_auc_macro = float(np.mean(pr_auc_per)) if pr_auc_per else 0.0
    except Exception:
        pr_auc_macro = 0.0
    return {"precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f), "aucpr_macro": pr_auc_macro}


def insert_model_version_record(model_version: str, description: str, config: Dict, try_db: bool = True):
    """
    Insert into existing ModelVersions table if possible. No DDL performed.
    This is the simple INSERT / fallback implementation (restored as requested).
    """
    if not try_db:
        logger.info("DB insert disabled by flag.")
        return
    now = datetime.utcnow()
    cfg_json = json.dumps(config, ensure_ascii=False)
    ins_sql = "INSERT INTO ModelVersions (ModelVersion, CreatedAt, Description, ConfigJson) VALUES (?, ?, ?, ?)"
    try:
        if hasattr(db_client, "execute"):
            db_client.execute(ins_sql, [(model_version, now, description, cfg_json)])
            logger.info("Inserted ModelVersion '%s' via db_client.execute", model_version)
            return
    except Exception as e:
        logger.warning("db_client.execute insert failed: %s", e)
    # fallback string-interpolated insert (escaping single quotes)
    try:
        esc = lambda s: str(s).replace("'", "''")
        sql = f"INSERT INTO ModelVersions (ModelVersion, CreatedAt, Description, ConfigJson) VALUES ('{esc(model_version)}', '{now.strftime('%Y-%m-%d %H:%M:%S')}', '{esc(description)}', '{esc(cfg_json)}')"
        if hasattr(db_client, "read_query"):
            db_client.read_query(sql)
            logger.info("Inserted ModelVersion '%s' via db_client.read_query fallback", model_version)
            return
    except Exception as e:
        logger.warning("Fallback insert into ModelVersions failed: %s", e)

    logger.warning("Could not insert ModelVersion into DB (table might not exist or permissions missing). Continuing without DB insert.")


def make_json_serializable(obj: Any):
    """ Recursively convert numpy scalars/arrays and NaN into JSON-serializable Python types.
        NaN -> None
    """
    if isinstance(obj, dict):
        return {str(k): make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return make_json_serializable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if np.isnan(v):
            return None
        return v
    if obj is None:
        return None
    if isinstance(obj, (int, str, bool)):
        return obj
    try:
        return str(obj)
    except Exception:
        return None


def parse_pvals_item(v) -> Optional[Dict[Any, float]]:
    """
    Parse a single p_values-like item into a dict {key: float}.
    Accepts: dict, list, tuple, np.ndarray, JSON string, scalar.
    Returns None on failure/empty.
    """
    if v is None:
        return None
    try:
        if isinstance(v, dict):
            out = {}
            for k, val in v.items():
                try:
                    out[k] = float(val)
                except Exception:
                    try:
                        out[k] = float(str(val))
                    except Exception:
                        pass
            return out if out else None
        if isinstance(v, (list, tuple, np.ndarray, pd.Series)):
            arr = list(v)
            out = {}
            for i, val in enumerate(arr):
                try:
                    out[i] = float(val)
                except Exception:
                    pass
            return out if out else None
        if isinstance(v, str):
            s = v.strip()
            if s == "":
                return None
            try:
                parsed = json.loads(s)
                return parse_pvals_item(parsed)
            except Exception:
                try:
                    return {0: float(s)}
                except Exception:
                    return None
        if isinstance(v, (int, float, np.integer, np.floating)):
            return {0: float(v)}
        try:
            fv = float(v)
            return {0: fv}
        except Exception:
            return None
    except Exception:
        return None


def map_parsed_to_classvals(parsed: Optional[Dict[Any, float]], classes_list: List[str]) -> Optional[Dict[str, float]]:
    """
    Normalize parsed p_values dict into a mapping {class_name: p_value}.
    Handles keys that are class names, numeric indices (0..N-1), or string indices.
    Returns None if parsed is None or cannot extract values.
    """
    if parsed is None:
        return None
    if not classes_list:
        # no mapping possible, try to cast keys to str
        try:
            return {str(k): float(v) for k, v in parsed.items()}
        except Exception:
            return None
    # If keys already look like class names -> preserve keys as strings
    parsed_keys = list(parsed.keys())
    # quick check: any key matches a class name exactly
    key_strs = [str(k) for k in parsed_keys]
    classes_set = set(classes_list)
    if any(ks in classes_set for ks in key_strs):
        out = {}
        for k, v in parsed.items():
            try:
                ks = str(k)
                if ks in classes_set:
                    out[ks] = float(v)
            except Exception:
                pass
        # If we captured at least one class-key mapping, return it
        if out:
            return out
    # Try numeric index mapping
    numeric_map = {}
    for k, v in parsed.items():
        try:
            idx = int(k)
            if 0 <= idx < len(classes_list):
                numeric_map[classes_list[idx]] = float(v)
            else:
                # ignore out-of-range index
                pass
        except Exception:
            # if key not integer, skip
            pass
    if numeric_map:
        return numeric_map

    # If parsed came from a list but keys are 0..n-1 as ints (already handled) — fallback to assigning by order
    try:
        # try to order by original insertion order of parsed keys
        vals = [float(parsed[k]) for k in parsed_keys]
        if len(vals) == len(classes_list):
            out = {classes_list[i]: vals[i] for i in range(len(classes_list))}
            return out
        # if fewer vals than classes, assign to first len(vals) classes
        if 0 < len(vals) < len(classes_list):
            out = {classes_list[i]: vals[i] for i in range(len(vals))}
            return out
    except Exception:
        pass

    # final fallback: return string-keyed mapping
    try:
        return {str(k): float(v) for k, v in parsed.items()}
    except Exception:
        return None


def compute_candidates_from_pvals_column(pvals_column: pd.Series, classes_list: List[str], alpha: float) -> Tuple[pd.Series, pd.Series, List[List[str]]]:
    """
    Given a series of raw p_values items (mixed types), return three things:
      - pmax_series: series of per-row maximum p-value (float or NaN)
      - candidate_counts_series: integer series with number of candidates (after fallback to argmax if 0)
      - candidate_sets: list of lists with candidate class names (length == len(pvals_column))
    Uses parse_pvals_item + map_parsed_to_classvals for normalization.
    Ensures candidate_counts >= 1 by falling back to argmax when necessary.
    """
    pmax_list = []
    candidate_counts = []
    candidate_sets = []
    for raw in pvals_column.fillna(np.nan).tolist():
        parsed = parse_pvals_item(raw)
        mapped = map_parsed_to_classvals(parsed, classes_list)
        if mapped:
            # filter valid float values and NaNs
            kvs = {}
            for k, v in mapped.items():
                try:
                    fv = float(v)
                    if np.isnan(fv):
                        continue
                    kvs[str(k)] = fv
                except Exception:
                    pass
            if kvs:
                # compute pmax
                vals = list(kvs.values())
                pmax = float(np.nanmax(vals))
                # candidates with p >= alpha
                cand = [k for k, vv in kvs.items() if vv >= alpha]
                # if none passed the threshold, fallback to argmax
                if len(cand) == 0:
                    # pick argmax
                    max_k = max(kvs.items(), key=lambda t: t[1])[0]
                    cand = [max_k]
                pmax_list.append(pmax)
                candidate_counts.append(len(cand))
                candidate_sets.append(cand)
                continue
        # parsed/mapped failed -> try to coerce raw numeric
        try:
            fv = float(raw)
            pmax_list.append(fv)
            # treat numeric scalar as single candidate (index 0 -> map to first class if available)
            if classes_list:
                candidate_sets.append([classes_list[0]])
                candidate_counts.append(1)
            else:
                candidate_sets.append(["0"])
                candidate_counts.append(1)
            continue
        except Exception:
            pass
        # ultimate fallback: unknown / no values
        pmax_list.append(np.nan)
        # no candidate -> we will mark as unknown by default but to avoid zero we pick first class if available
        if classes_list:
            candidate_sets.append([classes_list[0]])
            candidate_counts.append(1)
        else:
            candidate_sets.append(["0"])
            candidate_counts.append(1)
    pmax_series = pd.to_numeric(pd.Series(pmax_list, index=pvals_column.index), errors='coerce')
    candidate_counts_series = pd.Series(candidate_counts, index=pvals_column.index)
    return pmax_series, candidate_counts_series, candidate_sets


def summarize_p_values_max(icp, X_eval, alpha=0.05, df_pred: Optional[pd.DataFrame] = None, classes_list: Optional[List[str]] = None):
    """
    Compute summary stats for p_values' per-row maximum.
    If df_pred provided, it will be used; also compute candidate_count distribution when p_values present.
    This function uses the same candidate computation logic as main -> avoids inconsistencies.
    """
    try:
        if df_pred is None:
            df_pred = icp.predict(X_eval, mondrian_vals=None, alpha=alpha, return_type='df', return_probs=True)
        candidates = ('p_values_max', 'p_values_maximum', 'p_values', 'p_values_json')
        for candidate in candidates:
            if candidate in df_pred.columns:
                col = candidate
                # If column is explicit p_values_max (scalar per-row), use it directly for describe
                if col in ("p_values_max", "p_values_maximum"):
                    arr_series = pd.to_numeric(df_pred[col], errors='coerce')
                    desc = arr_series.describe().to_dict()
                else:
                    # parse p_values column and compute pmax using shared logic
                    classes = classes_list if classes_list is not None else (getattr(icp, 'classes', None) or [])
                    pmax_series, candidate_counts_series, _ = compute_candidates_from_pvals_column(df_pred[col], classes, alpha)
                    arr_series = pd.to_numeric(pmax_series, errors='coerce')
                    desc = arr_series.describe().to_dict()
                s_clean = {}
                for k, vv in desc.items():
                    if isinstance(vv, (np.floating, float)) and np.isnan(vv):
                        s_clean[k] = None
                    elif isinstance(vv, (np.integer, int)):
                        s_clean[k] = int(vv)
                    elif isinstance(vv, (np.floating, float)):
                        s_clean[k] = float(vv)
                    else:
                        s_clean[k] = vv
                n_total = int(len(arr_series))
                n_count = int(arr_series.count())
                n_nan = int(arr_series.isna().sum())
                n_lt_alpha = int((arr_series < alpha).sum())
                frac_lt = float(n_lt_alpha) / max(1, n_total)
                out = {"column": col, "describe": s_clean, "n_total": n_total, "count": n_count, "nan_count": n_nan, "n_lt_alpha": n_lt_alpha, "frac_lt_alpha": frac_lt}
                # candidate count distribution (if p_values parsable)
                if 'p_values' in df_pred.columns:
                    classes = classes_list if classes_list is not None else (getattr(icp, 'classes', None) or [])
                    _, candidate_counts_series, _ = compute_candidates_from_pvals_column(df_pred['p_values'], classes, alpha)
                    out["candidate_count_dist"] = {str(k): int(v) for k, v in candidate_counts_series.value_counts().to_dict().items()}
                logger.info("p_values_max column '%s': count=%s, nan=%s, n_lt_alpha=%s (alpha=%s)", col, n_count, n_nan, n_lt_alpha, alpha)
                logger.info("p_values_max describe: %s", s_clean)
                logger.info("Fraction of p_values_max < alpha(%s): %f", alpha, frac_lt)
                return out
        logger.info("No p_values_max-like column found in df_pred. Columns: %s", df_pred.columns.tolist())
        return {"column": None, "describe": {}, "n_total": len(df_pred), "count": 0, "nan_count": 0, "n_lt_alpha": 0, "frac_lt_alpha": 0.0}
    except Exception as e:
        logger.warning("summarize_p_values_max failed: %s", e)
        return {"error": str(e)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, help="train_set.csv path")
    parser.add_argument("--val", required=True, help="val_set.csv path (for ICP calibration)")
    parser.add_argument("--model-out", required=True, help="output pickle path for model (eg. models/xgb_v1.pkl)")
    parser.add_argument("--calib-out", required=True, help="output JSON path for icp calibration results (actual calibration file)")
    parser.add_argument("--model-version", required=True, help="Model version string to save in ModelVersions")
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.01, 0.05, 0.1], help="alpha levels to evaluate")
    parser.add_argument("--db-insert", action="store_true", help="Attempt to insert ModelVersion metadata into existing ModelVersions table")
    args = parser.parse_args()

    # Load CSVs
    train_df = load_csv(args.train)
    val_df = load_csv(args.val)
    logger.info("Train shape %s, Val shape %s", train_df.shape, val_df.shape)

    # Prepare X,y
    X_train, y_train, feature_cols, label_col = prepare_xy(train_df)
    X_val, y_val, _, _ = prepare_xy(val_df, label_col=label_col)
    logger.info("Using %d features. Label column: %s", len(feature_cols), label_col)

    # Ensure label encoder (string labels)
    le = LabelEncoder()
    y_train_str = np.asarray(y_train).astype(str)
    y_val_str = np.asarray(y_val).astype(str)

    le.fit(np.concatenate([y_train_str, y_val_str]))
    logger.info("LabelEncoder classes: %d classes: %s", len(le.classes_), list(map(str, le.classes_)))

    y_train_enc = le.transform(y_train_str)

    model = train_model(X_train, y_train_enc, feature_cols, use_xgb=True)

    model_obj = {
        "model": model,
        "feature_names": feature_cols,
        "label_encoder": le
    }

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)
    import pickle
    try:
        with open(args.model_out, "wb") as f:
            pickle.dump(model_obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        try:
            os.chmod(args.model_out, 0o640)
        except Exception:
            pass
        logger.info("Saved model pickle to %s", args.model_out)
    except Exception as e:
        logger.exception("Failed to save model pickle to %s: %s", args.model_out, e)
        raise

    model_label_names = [str(x) for x in le.classes_]
    wrapper = SimpleModelWrapper(model, model_label_names, feature_names=feature_cols, label_encoder=le)
    try:
        if not np.array_equal(np.asarray(wrapper.classes_), np.asarray([str(x) for x in le.classes_])):
            logger.warning("wrapper.classes_ differs from label_encoder.classes_. wrapper: %s, le: %s", wrapper.classes_.tolist(), le.classes_.tolist())
    except Exception:
        pass

    icp = InductiveConformalPredictor(wrapper, classes=np.array(model_label_names), mondrian=False, missing_class_strategy='global')

    X_cal = X_val
    y_cal = np.asarray(y_val).astype(str)
    if X_cal is None or len(X_cal) == 0:
        logger.info("Val set empty; creating calibration from part of train set (10%%).")
        from sklearn.model_selection import train_test_split
        X_cal, _, y_cal, _ = train_test_split(X_train, y_train_str, test_size=0.9, random_state=42, stratify=y_train_str if len(np.unique(y_train_str))>1 else None)

    logger.info("Fitting ICP calibration on %d samples...", len(y_cal))
    try:
        icp.fit(X_cal, y_cal, overwrite=True)
    except Exception as e:
        logger.exception("ICP.fit failed: %s", e)
        raise

    calib_dir = os.path.dirname(args.calib_out) or "."
    os.makedirs(calib_dir, exist_ok=True)
    saved_calib_ok = False
    try:
        icp.save_calibration(args.calib_out)
        logger.info("Saved calibration to %s via icp.save_calibration()", args.calib_out)
        try:
            os.chmod(args.calib_out, 0o640)
        except Exception:
            pass
        saved_calib_ok = True
    except Exception as e:
        logger.warning("icp.save_calibration failed: %s", e)
        try:
            calib_content = getattr(icp, "calib_scores", None)
            with open(args.calib_out, "w", encoding="utf-8") as cf:
                json.dump(make_json_serializable({"calib_scores": calib_content}), cf, ensure_ascii=False, indent=2)
            logger.info("Saved ICP calibration fallback JSON to %s", args.calib_out)
            saved_calib_ok = True
        except Exception as e2:
            logger.warning("Could not save ICP calibration: %s ; %s", e, e2)

    results = {}
    pvals_summaries = {}
    for alpha in args.alphas:
        try:
            df_pred = icp.predict(X_val, mondrian_vals=None, alpha=alpha, return_type='df', return_probs=True)
        except Exception as e:
            logger.exception("ICP.predict failed for alpha=%s: %s", alpha, e)
            results[str(alpha)] = {"error": str(e)}
            pvals_summaries[str(alpha)] = {}
            continue

        # ensure true labels aligned to df_pred if possible
        if "true_label" in df_pred.columns:
            true_arr = df_pred["true_label"].astype(str).values
        else:
            # try to align by length
            if len(df_pred) == len(y_val_str):
                true_arr = np.asarray(y_val_str).astype(str)
            else:
                true_arr = np.asarray(y_val_str).astype(str)
                if len(true_arr) != len(df_pred):
                    logger.warning("Length mismatch: df_pred (%d rows) vs y_val (%d). Using y_val truncated/padded to df_pred length.", len(df_pred), len(true_arr))
                    min_len = min(len(df_pred), len(true_arr))
                    true_arr = true_arr[:min_len]
                    df_pred = df_pred.iloc[:min_len]

        # Parse p_values per row into dicts and compute candidate sets using unified logic
        if "p_values" in df_pred.columns:
            classes = model_label_names
            pmax_series, candidate_counts_series, candidate_sets = compute_candidates_from_pvals_column(df_pred['p_values'], classes, alpha)
            # Count parsing failures for visibility (parse -> map -> failure)
            n_unparsed = 0
            for raw in df_pred['p_values'].fillna(np.nan).tolist():
                parsed = parse_pvals_item(raw)
                if parsed is None:
                    n_unparsed += 1
                    continue
                if map_parsed_to_classvals(parsed, classes) is None:
                    n_unparsed += 1
            if n_unparsed:
                logger.info("p_values parsing failures (unparsed rows): %d", n_unparsed)
        else:
            # if p_values missing, try to fall back to p_values_max or use predict_proba to compute
            if 'p_values_max' in df_pred.columns:
                pmax_series = pd.to_numeric(df_pred['p_values_max'], errors='coerce')
                # we don't have per-class p-values -> assume single best class from predict column
                # try to extract predicted/probability-based candidate
                try:
                    probs = np.array([parse_pvals_item(v) for v in []])
                except Exception:
                    pass
                candidate_counts_series = pd.Series([1] * len(df_pred), index=df_pred.index)
                candidate_sets = [[str(x)] for x in (df_pred.get('predicted', df_pred.get('prediction', [model_label_names[0]] * len(df_pred))).astype(str).tolist())]
                pmax_series.index = df_pred.index
            else:
                # last resort: use model.predict_proba via wrapper (if available)
                try:
                    probs = wrapper.predict_proba(X_val)
                    # map columns to classes_safe
                    class_names = model_label_names
                    pmax_series = pd.Series(np.max(probs, axis=1), index=df_pred.index)
                    candidate_sets = []
                    candidate_counts = []
                    for row in probs:
                        vals = list(row)
                        # candidates >= alpha
                        cands = [class_names[i] for i, vv in enumerate(vals) if vv >= alpha]
                        if not cands:
                            # choose argmax
                            cands = [class_names[int(np.argmax(vals))]]
                        candidate_sets.append(cands)
                        candidate_counts.append(len(cands))
                    candidate_counts_series = pd.Series(candidate_counts, index=df_pred.index)
                except Exception:
                    # fallback: mark all as one candidate (first class)
                    candidate_counts_series = pd.Series([1] * len(df_pred), index=df_pred.index)
                    candidate_sets = [[model_label_names[0]] for _ in range(len(df_pred))]
                    pmax_series = pd.Series([np.nan] * len(df_pred), index=df_pred.index)

        # Determine computed final label: single candidate -> that label, else 'Unknown'
        computed_final_labels = []
        for cand_list in candidate_sets:
            if cand_list is None or len(cand_list) != 1:
                computed_final_labels.append('Unknown')
            else:
                computed_final_labels.append(str(cand_list[0]))
        # Attach computed columns to df_pred to make them canonical for downstream metrics
        df_pred = df_pred.copy()
        # Preserve original if present
        if 'final_label' in df_pred.columns:
            df_pred['final_label_orig'] = df_pred['final_label'].astype(str)
        df_pred['final_label'] = pd.Series(computed_final_labels, index=df_pred.index)

        # computed_unknown_mask per unified rule
        computed_unknown_mask = (pd.Series([len(x) if x is not None else 0 for x in candidate_sets], index=df_pred.index) != 1)

        # If there was an original final column, compare and log differences
        mismatches = 0
        sample_mismatch_idx = []
        for cand in ("final_label", "final", "FinalLabel", "finalLabel"):
            if cand in df_pred.columns and cand != 'final_label':
                try:
                    reported_unknown_mask = df_pred[cand].astype(str).str.lower() == "unknown"
                    mismatches = int((reported_unknown_mask != computed_unknown_mask).sum())
                    if mismatches:
                        logger.info("Alpha=%s: mismatch between computed unknown_mask and reported final_col '%s': %d rows differ. (computed unknown_count=%d, reported unknown_count=%d)", alpha, cand, mismatches, int(computed_unknown_mask.sum()), int(reported_unknown_mask.sum()))
                        sample_mismatch_idx = df_pred.index[(reported_unknown_mask != computed_unknown_mask)][:10].tolist()
                        try:
                            sample_rows = df_pred.loc[sample_mismatch_idx, [c for c in df_pred.columns if c in ("p_values","p_values_max","final_label","prediction","predicted","true_label")]]
                            logger.info("Sample mismatch rows (index -> row): %s", sample_rows.to_dict(orient='index'))
                        except Exception:
                            pass
                    # We **do not** overwrite user's prediction columns except we canonicalize final_label as computed above.
                except Exception as e:
                    logger.warning("Could not compare final_col to computed unknown mask: %s", e)

        # Optionally canonicalize raw 'predicted' column so downstream consumers see ICP final_label as the primary label
        if 'predicted' in df_pred.columns:
            try:
                # preserve original model argmax
                df_pred['predicted_model_orig'] = df_pred['predicted'].astype(str)
                df_pred['predicted'] = df_pred['final_label']
                logger.info("Canonicalized 'predicted' => replaced with ICP final_label and preserved original in 'predicted_model_orig'.")
            except Exception:
                pass

        # Use computed_final_labels / computed_unknown_mask as ground truth for metrics so they align with p_values summary
        unknown_mask = computed_unknown_mask
        n_total = int(len(df_pred))
        n_unknown = int(unknown_mask.sum())
        unknown_rate = float(n_unknown) / max(1, n_total)

        # true labels
        true_arr = np.asarray(true_arr).astype(str)
        if len(true_arr) != n_total:
            min_len = min(len(true_arr), n_total)
            true_arr = true_arr[:min_len]
            df_pred = df_pred.iloc[:min_len]
            unknown_mask = unknown_mask.iloc[:min_len]
            pmax_series = pmax_series.iloc[:min_len]
            candidate_counts_series = candidate_counts_series.iloc[:min_len]
            n_total = int(min_len)
            n_unknown = int(unknown_mask.sum())
            unknown_rate = float(n_unknown) / max(1, n_total)

        is_benign = np.array([str(x).lower() == "benign" for x in true_arr])
        n_benign = int(is_benign.sum())
        n_false_unknown = int(np.logical_and(is_benign, unknown_mask.values).sum())
        # two rates: over all samples and over benign-only
        false_unknown_rate = float(n_false_unknown) / max(1, n_total)
        false_unknown_rate_over_benign = float(n_false_unknown) / max(1, n_benign) if n_benign > 0 else None

        # compute precision/recall/f1 on non-unknowns if possible
        non_unknown_mask = ~unknown_mask
        if non_unknown_mask.sum() > 0:
            preds_known = None
            for col in ("predicted", "prediction", "PredictionLabel", "final_label", "final"):
                if col in df_pred.columns:
                    preds_known = df_pred.loc[non_unknown_mask, col]
                    break
            trues_known = np.array(true_arr)[non_unknown_mask.values]
            if preds_known is not None:
                try:
                    p, r, f, _ = precision_recall_fscore_support(trues_known, preds_known.astype(str), average="macro", zero_division=0)
                except Exception:
                    p = r = f = None
            else:
                p = r = f = None
        else:
            p = r = f = None

        results[str(alpha)] = {
            "unknown_rate": unknown_rate,
            "unknown_count": n_unknown,
            "false_unknown_rate": false_unknown_rate,
            "false_unknown_count": n_false_unknown,
            "false_unknown_rate_over_benign": false_unknown_rate_over_benign,
            "precision_non_unknown_macro": float(p) if p is not None else None,
            "recall_non_unknown_macro": float(r) if r is not None else None,
            "f1_non_unknown_macro": float(f) if f is not None else None,
            "n_samples": int(n_total),
            "n_benign": int(n_benign),
            "computed_candidate_count_dist": {str(k): int(v) for k, v in (
                candidate_counts_series.value_counts().to_dict() if 'candidate_counts_series' in locals() else pd.Series([len(x) for x in candidate_sets]).value_counts().to_dict()
            ).items()}
        }

        # Build p_values summary (includes candidate_count_dist) using the shared logic
        pvals_summary = summarize_p_values_max(icp, X_val, alpha=alpha, df_pred=df_pred, classes_list=model_label_names)
        # augment with candidate_count_dist (we already included in results) if not present
        if "candidate_count_dist" not in pvals_summary and "computed_candidate_count_dist" in results[str(alpha)]:
            pvals_summary["candidate_count_dist"] = results[str(alpha)]["computed_candidate_count_dist"]
        pvals_summaries[str(alpha)] = pvals_summary

        # Log basic debug info (mirrors your requested output style)
        logger.info("alpha=%s: unknown_count=%d, p_lt_count=%d", alpha, int(n_unknown), int(pvals_summary.get("n_lt_alpha", 0)))
        # show small sample mismatches if any
        if mismatches:
            logger.info("Alpha=%s: sample mismatch indices: %s", alpha, sample_mismatch_idx)

    # choose alpha
    cand_alphas = sorted([a for a in args.alphas])
    best_alpha = None
    best_unknown = -1.0
    for a in cand_alphas:
        rr = results.get(str(a), {})
        fur = rr.get("false_unknown_rate", 1.0)
        unk = rr.get("unknown_rate", 0.0)
        if fur is None:
            continue
        if fur <= 0.05 and unk > best_unknown:
            best_unknown = unk
            best_alpha = a
    if best_alpha is None:
        if 0.05 in cand_alphas:
            best_alpha = 0.05
        else:
            best_alpha = cand_alphas[len(cand_alphas)//2]
    chosen_alpha = float(best_alpha)

    calib_meta = {
        "alphas": cand_alphas,
        "results": results,
        "p_values_summaries": pvals_summaries,
        "chosen_alpha": chosen_alpha,
        "created_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_version": args.model_version,
        "saved_calibration_file": args.calib_out if saved_calib_ok else None
    }

    summary_out = args.calib_out + ".summary.json"
    try:
        with open(summary_out, "w", encoding="utf-8") as cf:
            json.dump(make_json_serializable(calib_meta), cf, ensure_ascii=False, indent=2)
        try:
            os.chmod(summary_out, 0o640)
        except Exception:
            pass
        logger.info("Wrote calibration summary JSON to %s", summary_out)
    except Exception as e:
        logger.warning("Failed to write calibration summary JSON: %s", e)

    description = f"Trained model saved to {args.model_out}; ICP calib saved to {args.calib_out} (summary: {summary_out})"
    config = {
        "feature_count": len(feature_cols),
        "features": feature_cols,
        "alphas_tested": cand_alphas,
        "chosen_alpha": chosen_alpha
    }
    if args.db_insert:
        try:
            insert_model_version_record(args.model_version, description, config, try_db=True)
        except Exception as e:
            logger.warning("ModelVersions insert error: %s", e)

    logger.info("Training + calibration finished. Model pickle: %s, calib JSON: %s, summary: %s, chosen_alpha=%s",
                args.model_out, args.calib_out, summary_out, chosen_alpha)


if __name__ == "__main__":
    main()
