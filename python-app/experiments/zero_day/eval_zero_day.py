#!/usr/bin/env python3
import os
import sys
sys.path.append('/app')
import json
import ast
import argparse
import logging
import pickle
from datetime import datetime
from typing import Optional, List, Any, Dict, Tuple
from alerter import send_alert_async
import numpy as np
import pandas as pd

try:
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score
    from sklearn.model_selection import train_test_split
except Exception:
    precision_recall_fscore_support = None
    accuracy_score = None
    train_test_split = None

from conformal.icp import InductiveConformalPredictor
import db_client

from difflib import SequenceMatcher, get_close_matches
import csv

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('inference_conformal_improved_v2')

TABLE_PREDICTIONS = 'Predictions'
TABLE_CONFORMAL = 'ConformalResults'
TABLE_ALERTS = 'Alerts'
TABLE_MODELV = 'ModelVersions'
TABLE_WINDOW = 'WindowFeatures'


def _norm(name: str) -> str:
    return (
        name.lower().strip()
        .replace(" ", "_")
        .replace("-", "_")
    )


COMMON_PREFIXES = ["drdos_", "ddos_", "dos_", "drdos", "drdos-"]


def _strip_common_prefixes(name: str) -> str:
    for p in COMMON_PREFIXES:
        if name.startswith(p):
            return name[len(p):]
    return name


def _closeratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def build_class_mapping(
    model_classes: List[str],
    calib_classes: List[str],
    *,
    cutoff: float = 0.6,
    raise_on_unmatched: bool = False,
    save_csv: Optional[str] = None,
    force_map_unmapped: bool = True,     # <--- new param
    force_threshold: float = 0.0         # if >=0.0, assign even low-score matches; set >0 to require minimal similarity
) -> Dict[str, List[str]]:
    """
    Возвращает mapping: calib_class -> list[model_class]
    Добавлены опции:
      - force_map_unmapped: если True — все model_classes будут принудительно сопоставлены
        к лучшему calib_class (по closeratio), если были пропущены.
      - force_threshold: минимальная closeratio для принудительного маппинга (по умолчанию 0.0 — всегда присвоить лучший).
    """
    model_classes = list(map(str, model_classes))
    calib_classes = list(map(str, calib_classes))

    # build normalized -> original maps, but preserve duplicates by storing lists
    model_norm_map: Dict[str, List[str]] = {}
    for c in model_classes:
        key = _norm(c)
        model_norm_map.setdefault(key, []).append(c)

    calib_norm_map: Dict[str, str] = { _norm(c): c for c in calib_classes }

    mapping: Dict[str, List[str]] = {c: [] for c in calib_classes}
    used_models = set()

    def add_by_model_norm_key(calib_orig, key):
        if key in model_norm_map:
            for m in model_norm_map[key]:
                if m not in mapping[calib_orig]:
                    mapping[calib_orig].append(m)
                    used_models.add(m)
            return True
        return False

    # 1) exact normalized match
    for cn_norm, c_orig in calib_norm_map.items():
        add_by_model_norm_key(c_orig, cn_norm)

    # 2) try common prefixes (calib 'udp' -> model 'drdos_udp')
    for c_orig in calib_classes:
        if mapping[c_orig]:
            continue
        cn = _norm(c_orig)
        for p in COMMON_PREFIXES:
            candidate = p + cn
            if add_by_model_norm_key(c_orig, candidate):
                break

    # 3) substring / containment with closeratio check
    for c_orig in calib_classes:
        if mapping[c_orig]:
            continue
        cn = _norm(c_orig)
        for mn_norm, mn_list in model_norm_map.items():
            if cn in mn_norm or mn_norm in cn:
                score = _closeratio(cn, mn_norm)
                if score >= cutoff:
                    for mn_orig in mn_list:
                        if mn_orig not in mapping[c_orig]:
                            mapping[c_orig].append(mn_orig)
                            used_models.add(mn_orig)

    # 4) difflib close matches
    for c_orig in calib_classes:
        if mapping[c_orig]:
            continue
        cn = _norm(c_orig)
        candidates = get_close_matches(cn, list(model_norm_map.keys()), n=2, cutoff=cutoff)
        for cand in candidates:
            for mn_orig in model_norm_map.get(cand, []):
                if mn_orig not in mapping[c_orig]:
                    mapping[c_orig].append(mn_orig)
                    used_models.add(mn_orig)

    # 5) permissive fallback
    for c_orig in calib_classes:
        if mapping[c_orig]:
            continue
        cn = _norm(c_orig)
        best = None
        for mn_norm, mn_list in model_norm_map.items():
            score = _closeratio(cn, mn_norm)
            if best is None or score > best[0]:
                best = (score, mn_list)
        if best and best[0] >= 0.4:
            for candidate_model in best[1]:
                if candidate_model not in mapping[c_orig]:
                    mapping[c_orig].append(candidate_model)
                    used_models.add(candidate_model)

    # --- NEW: force mapping for unmapped model classes ---
    unmapped_model = [m for m in model_classes if m not in used_models]
    if unmapped_model and force_map_unmapped:
        log.info("Forcing mapping for %d unmapped model classes", len(unmapped_model))
        # Precompute normalized calib keys
        calib_norm_keys = [( _norm(c), c ) for c in calib_classes]
        for m in unmapped_model:
            mn_norm = _norm(m)
            # find best calib by closeratio
            best_score = -1.0
            best_calib = None
            for cn_norm, c_orig in calib_norm_keys:
                score = _closeratio(mn_norm, cn_norm)
                if score > best_score:
                    best_score = score
                    best_calib = c_orig
            if best_calib is None:
                # fallback to first calib (shouldn't happen if calib_classes non-empty)
                best_calib = calib_classes[0] if calib_classes else None
            # only assign if meets threshold (or threshold==0)
            if best_calib is not None and best_score >= force_threshold:
                if m not in mapping[best_calib]:
                    mapping[best_calib].append(m)
                    used_models.add(m)
                    log.info("Forced map model '%s' -> calib '%s' (score=%.3f)", m, best_calib, best_score)
            else:
                # If didn't meet threshold but force_map_unmapped==True and threshold <=0, still assign:
                if force_threshold <= 0 and best_calib is not None:
                    mapping[best_calib].append(m)
                    used_models.add(m)
                    log.info("Forced (no-threshold) map model '%s' -> calib '%s' (score=%.3f)", m, best_calib, best_score)
                else:
                    log.warning("Did NOT force map model '%s' (best_score=%.3f) — remains unmapped", m, best_score)

    # Save CSV if requested
    if save_csv:
        try:
            os.makedirs(os.path.dirname(save_csv), exist_ok=True)
            with open(save_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["calib_class", "mapped_model_classes"])
                for c in calib_classes:
                    writer.writerow([c, ",".join(mapping[c])])
            log.info("Class mapping saved to %s", save_csv)
        except Exception:
            log.exception("Failed to save class mapping CSV")

    mapped_count = sum(1 for v in mapping.values() if v)
    total = len(mapping)
    log.info("Class mapping: %d/%d calibration classes mapped to model classes", mapped_count, total)

    unmapped_calib = [c for c, v in mapping.items() if not v]
    if unmapped_calib:
        log.warning("Unmatched calibration classes: %s", unmapped_calib)
        if raise_on_unmatched:
            raise ValueError(f"Unmatched calibration classes: {unmapped_calib}")

    unmapped_model_final = [m for m in model_classes if m not in used_models]
    if unmapped_model_final:
        log.warning("Model classes not used by calibration mapping (unmapped model classes): %s", unmapped_model_final)

    return mapping



# --- Выровнять вектор вероятностей (model order -> calib order) ---
def reorder_prob_vector(
    prob_vec: List[float],
    model_classes: List[str],
    calib_order: List[str],
    mapping: Dict[str, List[str]],
    *,
    renormalize: bool = True,
    redistribute_unmapped: bool = True,
    tol: float = 1e-9
) -> Tuple[List[float], float]:
    """
    Преобразует prob_vec (в порядке model_classes) в порядок calib_order.
    Возвращает (aligned_probs, unmapped_mass).
    Правила:
      - суммируем вероятности model-классов по целевым calib-классам;
      - model-классы, не вошедшие в mapping — считаются 'unmapped_mass';
      - если redistribute_unmapped=True, то эта масса пропорционально добавляется к aligned_probs;
      - в конце аккуратная нормализация с допуском tol.
    """
    # safety
    n_model = len(model_classes)
    if len(prob_vec) < n_model:
        log.warning("prob_vec length (%d) < model_classes (%d); padding zeros", len(prob_vec), n_model)
    # map name -> index
    model_index = {m: i for i, m in enumerate(model_classes)}
    aligned = []
    for calib in calib_order:
        s = 0.0
        for mm in mapping.get(calib, []):
            idx = model_index.get(mm)
            if idx is None:
                continue
            if idx >= len(prob_vec):
                continue
            s += float(prob_vec[idx])
        aligned.append(s)

    mapped_models = {mm for lst in mapping.values() for mm in lst}
    unmapped_mass = 0.0
    for i, m in enumerate(model_classes):
        if m not in mapped_models:
            if i < len(prob_vec):
                unmapped_mass += float(prob_vec[i])

    total_input = sum(float(x) for x in prob_vec)
    # if total_input deviates significantly from 1 -> log.debug (don't spam)
    if abs(total_input - 1.0) > 1e-6:
        log.debug("Input prob_vec sum != 1 (%.9f). continuing with actual sum.", total_input)

    sum_aligned = sum(aligned)
    if unmapped_mass > tol:
        log.info("Unmapped model probability mass = %.6g (redistribute=%s)", unmapped_mass, redistribute_unmapped)
        if redistribute_unmapped:
            if sum_aligned > tol:
                factor = unmapped_mass / sum_aligned
                aligned = [a + a * factor for a in aligned]
            else:
                # nothing aligned: uniform distribution
                n = len(aligned) if aligned else 1
                aligned = [a + unmapped_mass / n for a in aligned]

    # final normalization / safety corrections
    final_sum = sum(aligned)
    if final_sum <= tol:
        n = len(aligned) if aligned else len(calib_order)
        if n == 0:
            return ([], unmapped_mass)
        aligned = [1.0 / n] * n
        final_sum = 1.0

    if renormalize:
        aligned = [float(x) / final_sum for x in aligned]
        final_sum = 1.0

    # clip small numeric issues
    aligned = [max(0.0, min(1.0, float(x))) for x in aligned]
    s2 = sum(aligned)
    if abs(s2 - 1.0) > 1e-9:
        # если всё ещё есть заметное отклонение — нормализуем
        aligned = [x / s2 for x in aligned]

    return aligned, unmapped_mass

def load_pickle(path: str):
    with open(path, 'rb') as f:
        return pickle.load(f)


def safe_json_load(path: str):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.debug("safe_json_load failed: %s", e)
        return None


def parse_prob_json_field(pj: Any) -> Dict[str, float]:
    if pj is None or (isinstance(pj, float) and np.isnan(pj)):
        return {}
    if isinstance(pj, dict):
        out = {}
        for k, v in pj.items():
            try:
                out[str(k).strip().lower()] = float(v)
            except Exception:
                try:
                    out[str(k).strip().lower()] = float(str(v))
                except Exception:
                    pass
        return out
    if isinstance(pj, str):
        try:
            obj = json.loads(pj)
            if isinstance(obj, dict):
                return parse_prob_json_field(obj)
        except Exception:
            pass
        try:
            obj = ast.literal_eval(pj)
            if isinstance(obj, dict):
                return parse_prob_json_field(obj)
        except Exception:
            pass
        return {}
    try:
        return dict(pj)
    except Exception:
        return {}


def safe_inverse_labels(label_encoder: Any, y_encoded: Any) -> np.ndarray:
    if label_encoder is None:
        return np.asarray([str(x) for x in np.asarray(y_encoded)])
    try:
        return label_encoder.inverse_transform(np.asarray(y_encoded))
    except Exception:
        try:
            return np.asarray([str(int(v)) for v in y_encoded])
        except Exception:
            return np.asarray([str(v) for v in y_encoded])


def decode_label_safe(v: Any, label_encoder: Any) -> Optional[str]:
    if v is None:
        return None
    try:
        s = str(v).strip()
        if s == '':
            return None
        try:
            idx = int(float(s))
            if label_encoder is not None and hasattr(label_encoder, 'inverse_transform'):
                try:
                    inv = label_encoder.inverse_transform([idx])[0]
                    return str(inv)
                except Exception:
                    pass
            if label_encoder is not None and hasattr(label_encoder, 'classes_'):
                try:
                    classes = list(label_encoder.classes_)
                    if 0 <= idx < len(classes):
                        return str(classes[idx])
                except Exception:
                    pass
            return s
        except Exception:
            return s
    except Exception:
        return str(v)


def _parse_pvals_any(x: Any) -> Dict[str, float]:
    if x is None:
        return {}
    if isinstance(x, dict):
        return parse_prob_json_field(x)
    if isinstance(x, str):
        return parse_prob_json_field(x)
    try:
        return dict(x)
    except Exception:
        return {}


def compute_max_pval_from_row(row: pd.Series) -> Optional[float]:
    for candidate in ('p_values_max', 'p_values_maximum', 'conformal_pval_max', 'pvalues_max'):
        if candidate in row.index and pd.notnull(row.get(candidate)):
            try:
                return float(row.get(candidate))
            except Exception:
                pass
    for candidate in ('p_values', 'p_values_json', 'PValues', 'PValuesJson', 'pvalues', 'p_values_str'):
        if candidate in row.index and pd.notnull(row.get(candidate)):
            try:
                pmap = _parse_pvals_any(row.get(candidate))
                if pmap:
                    vals = []
                    for v in pmap.values():
                        try:
                            vals.append(float(v))
                        except Exception:
                            pass
                    if vals:
                        return max(vals)
            except Exception:
                pass
    for candidate in ('ConformalPvalue', 'conformal_pvalue', 'conformalPvalue', 'conformal_pval'):
        if candidate in row.index and pd.notnull(row.get(candidate)):
            try:
                return float(row.get(candidate))
            except Exception:
                pass
    return None

class ReorderProbWrapper:
    """
    Wrapper that reorders predict_proba columns to match target_classes robustly.
    It builds a mapping target_class -> inner_class_index using several heuristics
    (exact match, drdos_ prefix add/remove, substring match).
    """
    def __init__(self, inner, target_classes, inner_classes=None):
        self.inner = inner
        # canonical lists (strip)
        self.target_classes = [str(x).strip() for x in list(target_classes)]
        if inner_classes is not None:
            self.inner_classes = [str(x).strip() for x in list(inner_classes)]
        else:
            try:
                self.inner_classes = [str(x).strip() for x in list(getattr(inner, 'classes_', []))]
            except Exception:
                self.inner_classes = []

        self.classes_ = np.array(self.target_classes)

        self.mapping = build_class_mapping(self.inner_classes, self.target_classes,
                                          raise_on_unmatched=False, cutoff=0.6)
        self.model_index = {m: i for i, m in enumerate(self.inner_classes)}

    def _ensure_array(self, arr):
        a = np.asarray(arr)
        if a.ndim == 1:
            a = a.reshape(1, -1)
        return a

    def _coerce_aligned(self, maybe_aligned, n_target):
        """
        Turn various possible aligned outputs into a list of floats of length n_target.
        """
        # numpy array / list -> list of floats
        aligned = np.asarray(maybe_aligned, dtype=float).flatten().tolist() if maybe_aligned is not None else []
        # adjust length
        if len(aligned) < n_target:
            aligned = aligned + [0.0] * (n_target - len(aligned))
        elif len(aligned) > n_target:
            aligned = aligned[:n_target]
        return [float(x) for x in aligned]

    def predict_proba(self, X):
        probs = self.inner.predict_proba(X)
        probs = self._ensure_array(probs)  # (n_samples, n_inner)
        n_samples, n_inner = probs.shape
        n_target = len(self.target_classes)
        out = np.zeros((n_samples, n_target), dtype=float)

        for i in range(n_samples):
            prob_vec = probs[i].tolist()

            try:
                reordered_res = reorder_prob_vector(
                    prob_vec,
                    self.inner_classes,
                    self.target_classes,
                    self.mapping,
                    renormalize=True
                )
            except Exception as e:
                log.warning("reorder_prob_vector raised exception: %s — falling back to uniform", e)
                out[i, :] = 1.0 / n_target
                continue

            # support both return styles: list/ndarray OR (aligned_list, unmapped_mass)
            if isinstance(reordered_res, tuple) and len(reordered_res) == 2:
                maybe_aligned, unmapped_mass = reordered_res
            else:
                maybe_aligned = reordered_res
                unmapped_mass = 0.0

            # coerce aligned vector to proper length/list of floats
            aligned = self._coerce_aligned(maybe_aligned, n_target)

            # if there's unmapped mass, distribute it uniformly across target classes
            try:
                unmapped_mass = float(unmapped_mass)
            except Exception:
                unmapped_mass = 0.0

            if unmapped_mass and unmapped_mass > 0:
                per = unmapped_mass / float(n_target)
                aligned = [p + per for p in aligned]

            s = float(sum(aligned)) if aligned else 0.0

            # fallback: try to use top inner -> best matching target if sum==0
            if s == 0.0 or np.isclose(s, 0.0):
                try:
                    inner_row = probs[i, :]
                    top_inner_idx = int(np.argmax(inner_row))
                    inner_name = self.inner_classes[top_inner_idx] if top_inner_idx < len(self.inner_classes) else None
                    if inner_name:
                        best_j = None
                        for j, t in enumerate(self.target_classes):
                            if str(inner_name).lower() in str(t).lower() or str(t).lower() in str(inner_name).lower():
                                best_j = j
                                break
                        if best_j is not None:
                            aligned = [0.0] * n_target
                            aligned[best_j] = float(inner_row[top_inner_idx])
                            s = float(sum(aligned))
                except Exception as e:
                    log.debug("fallback top-inner failed: %s", e)
                    aligned = [0.0] * n_target
                    s = 0.0

            # final fallback: uniform if still zero
            if s == 0.0 or not np.isfinite(s):
                aligned = [1.0 / n_target for _ in range(n_target)]
                s = 1.0

            # normalize if not already ~1.0
            if not np.isclose(s, 1.0):
                aligned = [float(x) / s for x in aligned]

            out[i, :] = np.asarray(aligned, dtype=float)

        return out

    def predict(self, X):
        probs = self.predict_proba(X)
        idxs = np.argmax(probs, axis=1)
        return [self.target_classes[i] for i in idxs]

def reconcile_icp_with_calib_json(icp: InductiveConformalPredictor,
                                  calib_path: str,
                                  model_obj,
                                  mondrian_flag: bool,
                                  label_encoder: Any = None):
    """
    Robust loader: read calib JSON, create ReorderProbWrapper(model, meta_classes) if needed,
    recreate ICP with classes in calibration JSON and load calibration.
    If inner model.classes_ are numeric and label_encoder provided, map them to names.
    Returns (icp_instance, wrapper_or_model, calib_meta)
    """
    calib_meta = safe_json_load(calib_path)
    if not isinstance(calib_meta, dict):
        logger.warning("Calibration JSON unreadable or not dict: %s", calib_path)
        return icp, model_obj, None

    # get meta (either top-level or under 'meta')
    meta = calib_meta.get('meta') if isinstance(calib_meta.get('meta'), dict) else calib_meta

    meta_classes = None
    if 'classes' in meta and isinstance(meta['classes'], (list, tuple, np.ndarray)):
        meta_classes = [str(x).strip() for x in meta['classes']]

    meta_mondrian = bool(meta.get('mondrian')) if 'mondrian' in meta else False
    logger.info("Calibration JSON meta extracted: mondrian=%s, classes_count=%s", meta_mondrian, (len(meta_classes) if meta_classes is not None else None))

    # log per-class calib lengths if present
    try:
        calib_block = calib_meta.get('calibration') or calib_meta.get('calib') or {}
        if isinstance(calib_block, dict):
            for k, v in calib_block.items():
                if isinstance(v, (list, tuple)):
                    logger.info("Calibration bucket '%s' length=%d", k, len(v))
    except Exception:
        logger.debug("Couldn't log calibration buckets.")

    if meta_classes:
        # model_obj might be dict with 'model' or a raw model
        inner_model = model_obj['model'] if isinstance(model_obj, dict) and 'model' in model_obj else model_obj

        # Attempt to get inner model classes (and map using label_encoder if numeric)
        inner_classes_raw = None
        try:
            if hasattr(inner_model, 'classes_'):
                inner_classes_raw = list(inner_model.classes_)
        except Exception:
            inner_classes_raw = None

        inner_classes_mapped = None
        if inner_classes_raw is not None:
            # try to map numeric classes to string names via label_encoder
            try:
                # detect numeric
                if label_encoder is not None and all(isinstance(x, (int, np.integer, float, np.floating, str)) for x in inner_classes_raw):
                    # If numeric/integer, try inverse_transform on array
                    # but guard conversion to int if floats like 0.0 exist
                    try:
                        arr = np.asarray(inner_classes_raw)
                        # If arr numeric and label_encoder can inverse_transform
                        if np.issubdtype(arr.dtype, np.number) and hasattr(label_encoder, 'inverse_transform'):
                            mapped = label_encoder.inverse_transform(arr.astype(int))
                            inner_classes_mapped = [str(x).strip() for x in mapped]
                            logger.info("Mapped inner model classes to names using label_encoder; sample: %s", inner_classes_mapped[:10])
                    except Exception as e:
                        logger.debug("Label encoder mapping failed: %s", e)
            except Exception:
                inner_classes_mapped = None

        # fallback: if mapping not possible, but inner classes exist and are strings, use them
        if inner_classes_mapped is None and inner_classes_raw is not None:
            try:
                inner_classes_mapped = [str(x).strip() for x in inner_classes_raw]
            except Exception:
                inner_classes_mapped = None

        # Count overlaps
        overlap_count = 0
        if inner_classes_mapped is not None:
            set_meta = set([c.lower() for c in meta_classes])
            set_inner = set([c.lower() for c in inner_classes_mapped])
            overlap = set_meta.intersection(set_inner)
            overlap_count = len(overlap)
            logger.info("Found %d overlapping class names between mapped inner classes and calibration JSON classes.", overlap_count)

        # Create ReorderProbWrapper with inner_classes_mapped if available
        try:
            reorder_wrapper = ReorderProbWrapper(inner_model, meta_classes, inner_classes=inner_classes_mapped)
            effective_mondrian = bool(meta_mondrian) if meta_mondrian is not None else bool(mondrian_flag)
            icp_new = InductiveConformalPredictor(reorder_wrapper, classes=np.array(meta_classes), mondrian=effective_mondrian, missing_class_strategy='global')
            icp_new.load_calibration(calib_path)
            logger.info("Loaded calibration into ICP re-created with classes order from JSON (mondrian=%s).", effective_mondrian)
            return icp_new, reorder_wrapper, calib_meta
        except Exception as e:
            logger.warning("Failed to recreate ICP with reorder wrapper and load calibration: %s", e)
            # fallback: try original icp.load_calibration
            try:
                icp.load_calibration(calib_path)
                logger.info("Loaded calibration into existing ICP instance as fallback.")
                return icp, model_obj, calib_meta
            except Exception as e2:
                logger.warning("Fallback load_calibration also failed: %s", e2)
                return icp, model_obj, calib_meta
    else:
        # no classes list in JSON; just try to load
        try:
            icp.load_calibration(calib_path)
            logger.info("Loaded calibration (no classes list in JSON).")
        except Exception as e:
            logger.warning("icp.load_calibration failed (no classes in JSON): %s", e)
        return icp, model_obj, calib_meta


# --- helpers ---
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
    except Exception:
        try:
            conn = db_client.connect()
            cur = conn.cursor()
            cur.execute(q)
            r = cur.fetchone()
            conn.close()
            if r:
                maxid = int(r[0] or 0)
        except Exception:
            maxid = 0
    return [maxid + i for i in range(1, count + 1)]


def prepare_predictions_rows_from_df(df_results: pd.DataFrame) -> Tuple[List[Tuple], List[int]]:
    """
    Returns:
      rows: list of tuples ready for DB insert
      wf_list: list of WindowFeaturesID corresponding to rows (same order)
    """
    rows = []
    wf_list = []
    for idx, row in df_results.iterrows():
        wf = None
        for candidate in ("WindowFeaturesID", "wf_id", "wf", "WindowFeatures_Id", "wfIdx", "WindowFeaturesId"):
            if candidate in df_results.columns and pd.notnull(row.get(candidate)):
                try:
                    wf = int(row.get(candidate))
                    break
                except Exception:
                    wf = None
        if wf is None:
            try:
                if isinstance(idx, (int, np.integer)):
                    wf = int(idx)
            except Exception:
                wf = None
        if wf is None:
            continue
        ts = datetime.utcnow()

        # predicted label normalization
        pred_label = None
        for cands in ('predicted', 'PredictionLabel', 'predicted_label'):
            if cands in df_results.columns and pd.notnull(row.get(cands)):
                pl = str(row.get(cands)).strip()
                pred_label = pl if pl != '' else None
                break

        # pred_prob
        pred_prob_val = None
        try:
            if 'pred_prob' in df_results.columns and pd.notnull(row.get('pred_prob')):
                pred_prob_val = float(row.get('pred_prob'))
        except Exception:
            pred_prob_val = None
        if pred_prob_val is None:
            pjson = row.get('PredictionProbaJson') if 'PredictionProbaJson' in df_results.columns else None
            if pjson is not None:
                pm = parse_prob_json_field(pjson)
                if isinstance(pred_label, str):
                    pl = pred_label.strip().lower()
                else:
                    pl = ''
                if pl and pl in pm:
                    pred_prob_val = pm.get(pl)
                elif 'benign' in pm:
                    try:
                        pred_prob_val = max(0.0, 1.0 - float(pm.get('benign')))
                    except Exception:
                        pred_prob_val = None
                elif pm:
                    try:
                        pred_prob_val = max([float(v) for v in pm.values()])
                    except Exception:
                        pred_prob_val = None

        conformal_pv = None
        try:
            conformal_pv = compute_max_pval_from_row(row)
        except Exception:
            conformal_pv = None
        if conformal_pv is None:
            try:
                conformal_pv = float(row.get('conformal_pvalue') or row.get('ConformalPvalue') or 0.0)
            except Exception:
                conformal_pv = 0.0

        final_label_raw = None
        for cand in ('final_label', 'FinalLabel'):
            if cand in df_results.columns and pd.notnull(row.get(cand)):
                final_label_raw = row.get(cand)
                break
        final_label_norm = None
        if final_label_raw is not None:
            try:
                fs = str(final_label_raw).strip()
                final_label_norm = fs if fs != '' else None
            except Exception:
                final_label_norm = None

        latency_ms = 0.0
        try:
            latency_ms = float(row.get('latency_ms') or row.get('Latency_ms') or 0.0)
        except Exception:
            latency_ms = 0.0

        rows.append((int(wf), ts, pred_label, pred_prob_val, conformal_pv, final_label_norm, latency_ms))
        wf_list.append(int(wf))
    return rows, wf_list


def insert_predictions_batch(pred_rows: List[Tuple]) -> Dict[int, int]:
    """
    Insert predictions and return mapping WindowFeaturesID -> PredictionsID for inserted rows.
    """
    if not pred_rows:
        return {}
    assigned_ids = get_next_ids(TABLE_PREDICTIONS, 'PredictionsID', len(pred_rows))
    insert_sql = f"INSERT INTO {TABLE_PREDICTIONS} (PredictionsID, WindowFeaturesID, Ts, PredictionLabel, PredictionProb, ConformalPvalue, FinalLabel, Latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
    params = []
    wf_order = []
    for pid, row in zip(assigned_ids, pred_rows):
        wf, ts, pred_label, pred_prob, conformal_pv, final_label, latency_ms = row
        params.append((int(pid), int(wf), ts, pred_label, pred_prob, conformal_pv, final_label, latency_ms))
        wf_order.append(int(wf))
    wf_to_predid = {}
    try:
        db_client.execute(insert_sql, params)
        logger.info('Inserted %d predictions into %s', len(params), TABLE_PREDICTIONS)
        # Build mapping
        for wf, pid in zip(wf_order, assigned_ids):
            wf_to_predid[int(wf)] = int(pid)
        return wf_to_predid
    except Exception as e:
        logger.warning('Batch insert predictions failed: %s. Trying per-row.', e)
        inserted = {}
        for p, row in zip(assigned_ids, params):
            try:
                db_client.execute(insert_sql, [row])
                inserted[int(row[1])] = int(p)
            except Exception as e2:
                logger.warning('Failed insert PredictionsID=%s (WF=%s): %s', p, row[1], e2)
                continue
        return inserted


def prepare_conformal_rows(df_results: pd.DataFrame, model_version: str, alpha: float) -> List[Tuple]:
    rows = []
    for idx, row in df_results.iterrows():
        wf = None
        for candidate in ("WindowFeaturesID", "wf_id", "wf", "WindowFeatures_Id"):
            if candidate in df_results.columns and pd.notnull(row.get(candidate)):
                try:
                    wf = int(row.get(candidate))
                    break
                except Exception:
                    wf = None
        if wf is None:
            continue
        true_label = row.get('true_label') if 'true_label' in df_results.columns else (row.get('label') if 'label' in df_results.columns else None)
        predicted_label = None
        for cand in ('predicted', 'PredictionLabel', 'predicted_label'):
            if cand in df_results.columns and pd.notnull(row.get(cand)):
                predicted_label = row.get(cand)
                break
        final_label = None
        for cand in ('final_label', 'FinalLabel'):
            if cand in df_results.columns and pd.notnull(row.get(cand)):
                final_label = row.get(cand)
                break
        pred_prob = None
        if 'pred_prob' in df_results.columns and pd.notnull(row.get('pred_prob')):
            try:
                pred_prob = float(row.get('pred_prob'))
            except Exception:
                pred_prob = None
        pvals_raw = None
        for pfield in ('p_values', 'p_values_json', 'PValues', 'PValuesJson', 'pvalues'):
            if pfield in df_results.columns and pd.notnull(row.get(pfield)):
                pvals_raw = row.get(pfield)
                break
        try:
            parsed = _parse_pvals_any(pvals_raw) if pvals_raw is not None else {}
            pvals_json = json.dumps(parsed, ensure_ascii=False) if parsed else None
        except Exception:
            pvals_json = None
        rows.append((int(wf), model_version, str(true_label) if true_label is not None else None, str(predicted_label) if predicted_label is not None else None, str(final_label) if final_label is not None else None, pred_prob, pvals_json, float(alpha), None))
    return rows


def insert_conformal_rows(rows: List[Tuple]):
    if not rows:
        return
    insert_sql = f"INSERT INTO {TABLE_CONFORMAL} (WindowFeaturesID, ModelVersion, TrueLabel, PredictedLabel, FinalLabel, PredictionProbability, PValues, Alpha, Notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
    try:
        db_client.execute(insert_sql, rows)
        logger.info('Inserted %d conformal rows', len(rows))
    except Exception as e:
        logger.warning('Batch insert ConformalResults failed: %s. Falling back to per-row.', e)
        inserted = 0
        for r in rows:
            try:
                db_client.execute(insert_sql, [r])
                inserted += 1
            except Exception as e2:
                logger.warning('Skipping ConformalResults insert for WF=%s due to %s', r[0], e2)
        logger.info('Inserted %d/%d conformal rows after fallback', inserted, len(rows))


def prepare_alerts_and_insert(df_results: pd.DataFrame, wf_to_predid: Dict[int, int], model_version: str) -> int:
    """
    wf_to_predid: mapping WindowFeaturesID -> PredictionsID returned from insert_predictions_batch
    Inserts alerts into DB and also fires send_alert_async for each created alert (fire-and-forget).
    Returns number of skipped rows (where alert could not be formed).
    """
    alert_rows = []
    skipped = 0

    # reserve AlertID sequence start (single id needed for sequential assignment)
    try:
        next_alert_id_list = get_next_ids(TABLE_ALERTS, 'AlertID', 1)
        next_alert_id = next_alert_id_list[0] if next_alert_id_list else 1
    except Exception:
        next_alert_id = 1

    for idx, row in df_results.iterrows():
        # determine final_label (prefer lowercase normalized)
        final_label = None
        for cand in ('final_label', 'FinalLabel'):
            if cand in df_results.columns and pd.notnull(row.get(cand)):
                try:
                    final_label_raw = row.get(cand)
                    final_label = str(final_label_raw).strip().lower() if final_label_raw is not None else None
                except Exception:
                    final_label = None
                break

        if final_label is None or final_label == '' or final_label == 'benign' or final_label == 'unknown':
            continue

        # find wf id
        wf = None
        for candidate in ("WindowFeaturesID", "wf_id", "wf"):
            if candidate in df_results.columns and pd.notnull(row.get(candidate)):
                try:
                    wf = int(row.get(candidate))
                    break
                except Exception:
                    wf = None
        if wf is None:
            skipped += 1
            continue

        pred_id = wf_to_predid.get(int(wf))
        if pred_id is None:
            # still allow alert creation but note skipped mapping
            # we choose to skip insertion (to keep FK constraints) and only send notification (without PredictionsID)
            # if you prefer to insert with NULL PredictionsID, adjust schema accordingly.
            skipped += 1
            # send notification anyway (we have wf and final_label)
            try:
                severity = 'HIGH'
                msg = f"Conformal alert (final={row.get('final_label') or row.get('FinalLabel')}, pred={row.get('predicted') or row.get('PredictionLabel')}, prob={row.get('pred_prob')})"
                extra = {
                    "model_version": model_version,
                    "wf_id": int(wf),
                    "final_label": final_label,
                    "predicted": row.get('predicted') or row.get('PredictionLabel'),
                    "pred_prob": row.get('pred_prob') if 'pred_prob' in row.index else None
                }
                # fire-and-forget; PredictionsID unknown -> pass None
                send_alert_async(int(wf), None, severity.upper(), str(msg)[:255], extra)
            except Exception:
                logger.exception("Failed to send alert async for WF without PredictionID wf=%s", wf)
            continue

        ts = datetime.utcnow()
        severity = 'high'
        message = f"Conformal alert (final={row.get('final_label') or row.get('FinalLabel')}, pred={row.get('predicted') or row.get('PredictionLabel')}, prob={row.get('pred_prob')})"
        handled = 0

        alert_rows.append((int(next_alert_id), int(wf), int(pred_id), ts, severity, str(message)[:255], handled))
        # prepare extra for notifier
        extra_for_notifier = {
            "model_version": model_version,
            "wf_id": int(wf),
            "predictions_id": int(pred_id),
            "final_label": final_label,
            "predicted": row.get('predicted') or row.get('PredictionLabel'),
            "pred_prob": row.get('pred_prob') if 'pred_prob' in row.index else None
        }

        # Immediately fire async notification (non-blocking) with the data we have.
        try:
            send_alert_async(int(wf), int(pred_id), severity.upper(), str(message)[:255], extra_for_notifier)
        except Exception:
            logger.exception("send_alert_async failed for wf=%s pred_id=%s", wf, pred_id)

        next_alert_id += 1

    if alert_rows:
        insert_sql = f"INSERT INTO {TABLE_ALERTS} (AlertID, WindowFeaturesID, PredictionsID, Ts, Severity, Message, Handled) VALUES (?, ?, ?, ?, ?, ?, ?)"
        try:
            db_client.execute(insert_sql, alert_rows)
            logger.info('Inserted %d alerts', len(alert_rows))
        except Exception as e:
            logger.warning('Batch insert alerts failed: %s. Falling back to per-row.', e)
            ins = 0
            for r in alert_rows:
                try:
                    db_client.execute(insert_sql, [r])
                    ins += 1
                except Exception as e2:
                    logger.warning('Skipping alert insert for AlertID=%s: %s', r[0], e2)
            logger.info('Inserted %d/%d alerts', ins, len(alert_rows))
    return skipped


def check_feature_alignment(model_obj: Any, feature_names: Optional[List[str]]):
    model_fnames = None
    try:
        booster_getter = getattr(model_obj, 'get_booster', None)
        booster = booster_getter() if callable(booster_getter) else None
        if booster is not None:
            model_fnames = getattr(booster, 'feature_names', None)
    except Exception:
        model_fnames = None
    if model_fnames is None:
        model_fnames = getattr(model_obj, 'feature_names', None)
    if model_fnames is None and feature_names is not None:
        model_fnames = feature_names
    if model_fnames is None:
        logger.info('Model feature names unavailable; cannot check alignment.')
        return True
    try:
        logger.info('Model expects %d features; sample: %s', len(model_fnames), list(model_fnames)[:10])
    except Exception:
        logger.info('Model expects %d features', len(model_fnames) if hasattr(model_fnames, '__len__') else 'unknown')
    return model_fnames


def compute_top2_gap_from_proba(row: pd.Series) -> Optional[float]:
    try:
        pm = {}
        if 'PredictionProbaJson' in row.index and pd.notnull(row.get('PredictionProbaJson')):
            pm = parse_prob_json_field(row.get('PredictionProbaJson'))
        if not pm:
            for k in row.index:
                if 'proba' in str(k).lower() or 'prob' in str(k).lower():
                    try:
                        cand = row.get(k)
                        tmp = parse_prob_json_field(cand)
                        if tmp:
                            pm = tmp
                            break
                    except Exception:
                        pass
        if not pm:
            return None
        vals = sorted([float(v) for v in pm.values()], reverse=True)
        if len(vals) == 0:
            return None
        if len(vals) == 1:
            return 0.0
        return float(vals[0] - vals[1])
    except Exception:
        return None


# --- recompute p-values (unchanged except for improved logging) ---
def recompute_pvalues_from_calibration(df_results: pd.DataFrame,
                                       icp: InductiveConformalPredictor,
                                       wrapped_model,
                                       calib_meta: Optional[dict],
                                       X_test,
                                       classes_order: Optional[List[str]] = None) -> pd.DataFrame:
    if classes_order is None:
        classes_order = getattr(wrapped_model, 'classes_', None)
        if classes_order is None:
            classes_order = getattr(icp, 'classes_', None)
    classes_order = [str(x) for x in list(classes_order)] if classes_order is not None else None

    n_classes = len(classes_order) if classes_order is not None else None
    cal_map = {}
    pooled = None

    try:
        if isinstance(calib_meta, dict):
            calib_block = calib_meta.get('calibration') or calib_meta.get('calib') or calib_meta
            if isinstance(calib_block, dict):
                for k, v in calib_block.items():
                    try:
                        arr = np.array(v, dtype=float)
                        cal_map[str(k).strip().lower()] = arr
                    except Exception:
                        pass
            else:
                try:
                    pooled = np.array(calib_block, dtype=float)
                except Exception:
                    pooled = None
    except Exception:
        pooled = None

    if not cal_map and pooled is None:
        try:
            cs = getattr(icp, 'calib_scores', None)
            if cs is not None:
                if isinstance(cs, dict):
                    for k, v in cs.items():
                        try:
                            cal_map[str(k).strip().lower()] = np.array(v, dtype=float)
                        except Exception:
                            pass
                else:
                    try:
                        pooled = np.array(cs, dtype=float)
                    except Exception:
                        pooled = None
        except Exception:
            pooled = None

    if not cal_map and pooled is None and isinstance(calib_meta, dict):
        try:
            calib_block = calib_meta.get('calibration') or calib_meta.get('calib') or calib_meta
            if isinstance(calib_block, dict):
                for k, v in calib_block.items():
                    try:
                        L = len(v) if isinstance(v, (list, tuple)) else 0
                        if L > 0:
                            cal_map[str(k).strip().lower()] = np.linspace(0.0, 1.0, num=L)
                    except Exception:
                        pass
        except Exception:
            pass

    if not cal_map and pooled is None:
        logger.warning('No usable calibration arrays found to recompute p-values (calib_meta/icp.calib_scores).')
        return df_results

    try:
        probs = wrapped_model.predict_proba(X_test)
        probs = np.asarray(probs)
        if probs.ndim == 1:
            probs = probs.reshape(1, -1)
    except Exception as e:
        logger.warning('wrapped_model.predict_proba failed during recompute_pvalues: %s', e)
        return df_results

    if n_classes is not None and probs.shape[1] != n_classes:
        logger.warning('Predict_proba returned %d cols but expected %d classes; attempting best-effort mapping.', probs.shape[1], n_classes)
        if probs.shape[1] < n_classes:
            eps = 1e-12
            pad = np.full((probs.shape[0], n_classes - probs.shape[1]), eps)
            probs = np.concatenate([probs, pad], axis=1)
        else:
            probs = probs[:, :n_classes]

    cal_map_low = {k.lower(): v for k, v in cal_map.items()}

    pvalues_per_row = []
    pvals_max_list = []

    for i in range(probs.shape[0]):
        pv_map = {}
        nonconfs_test = 1.0 - probs[i, :]
        for j, cls in enumerate(classes_order):
            cls_low = str(cls).strip().lower()
            nc = float(nonconfs_test[j])
            cal_arr = None
            if cls_low in cal_map_low:
                cal_arr = cal_map_low.get(cls_low)
            elif pooled is not None:
                cal_arr = pooled
            else:
                if cal_map_low:
                    cal_arr = list(cal_map_low.values())[0]

            if cal_arr is None or len(cal_arr) == 0:
                pv = 0.0
            else:
                try:
                    pv = float((cal_arr >= nc).sum() + 1.0) / float(len(cal_arr) + 1.0)
                except Exception:
                    try:
                        pv = float((cal_arr <= nc).sum() + 1.0) / float(len(cal_arr) + 1.0)
                    except Exception:
                        pv = 0.0
            pv_map[cls_low] = float(pv)
        pvalues_per_row.append(pv_map)
        try:
            pvals_max_list.append(max(pv_map.values()) if pv_map else 0.0)
        except Exception:
            pvals_max_list.append(0.0)

    try:
        pvals_jsons = [json.dumps(m, ensure_ascii=False) for m in pvalues_per_row]
        df_results = df_results.reset_index(drop=True)
        df_results['PValues'] = pvals_jsons
        df_results['p_values_max'] = pvals_max_list
    except Exception as e:
        logger.warning('Failed to attach recomputed p-values to dataframe: %s', e)

    logger.info('Recomputed p-values for %d rows using calibration arrays.', len(pvalues_per_row))
    return df_results


# ------------------ main ------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--calib', required=False)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--model-version', required=True)
    parser.add_argument('--alpha', type=float, default=0.05)
    parser.add_argument('--alpha-sweep', nargs='*', type=float, default=None)
    parser.add_argument('--no-db-insert', action='store_true')
    parser.add_argument('--mondrian', action='store_true')
    parser.add_argument('--mondrian-vals-from', choices=['pred','true'], default='pred')
    parser.add_argument('--enable-fallback-unknown', action='store_true', help='Allow fallback unknown detection when p_values are degenerate or when --fallback-always used')
    parser.add_argument('--fallback-always', action='store_true', help='Apply fallback rule even if p_values are not degenerate (use with caution)')
    parser.add_argument('--fallback-threshold', type=float, default=0.6)
    parser.add_argument('--fallback-top2-gap', type=float, default=0.15)
    parser.add_argument('--ignore-true-labels', action='store_true', help='Ignore any true labels present in split pickle (do not compute metrics)')
    args = parser.parse_args()

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    logger.info("Loading split from %s", args.split)
    split_obj = load_pickle(args.split)

    X_train_scaled = X_test_scaled = y_train = y_test = label_encoder = scaler = feature_names = None

    if isinstance(split_obj, dict):
        def safe_get(d, *keys):
            for k in keys:
                if k in d and d[k] is not None:
                    return d[k]
            return None
        X_train_scaled = safe_get(split_obj, 'X_train_scaled', 'X_train')
        X_test_scaled = safe_get(split_obj, 'X_test_scaled', 'X_test')
        y_train = safe_get(split_obj, 'y_train', 'y')
        y_test = split_obj.get('y_test') if ('y_test' in split_obj and split_obj['y_test'] is not None) else None
        label_encoder = safe_get(split_obj, 'label_encoder', 'le')
        feature_names = safe_get(split_obj, 'feature_names', 'features')
    # ---- NEW: try to extract true labels from payload.raw if y_test is missing ----
    if y_test is None:
        # common keys where raw table might be stored
        raw_candidates = ['raw', 'payload_raw', 'raw_df', 'table']
        raw_df = None
        for rc in raw_candidates:
            if rc in split_obj and split_obj.get(rc) is not None:
                raw_df = split_obj.get(rc)
                break
        # fallback: maybe split_obj itself contains DataFrame under other names
        if raw_df is None:
            for k, v in split_obj.items():
                # avoid very large objects that are not DataFrame
                if isinstance(v, pd.DataFrame):
                    raw_df = v
                    break
        if isinstance(raw_df, pd.DataFrame):
            for label_col in ('label', 'Label', 'true_label', 'target'):
                if label_col in raw_df.columns:
                    try:
                        y_test = raw_df[label_col].to_numpy()
                        logger.info("Extracted y_test from split_obj['%s'] (n=%d)", label_col, len(y_test))
                    except Exception:
                        y_test = None
                    break
        else:
            # sometimes 'raw' is a nested dict with 'raw' key (defensive)
            nested = split_obj.get('raw') if isinstance(split_obj.get('raw'), dict) else None
            if isinstance(nested, dict) and 'raw' in nested and isinstance(nested['raw'], pd.DataFrame):
                raw_df2 = nested['raw']
                for label_col in ('label', 'Label', 'true_label', 'target'):
                    if label_col in raw_df2.columns:
                        y_test = raw_df2[label_col].to_numpy()
                        logger.info("Extracted y_test from nested raw['raw'][%s] (n=%d)", label_col, len(y_test))
                        break
    # ---- end new block ----
    # --- BEGIN: detect labels presence and respect --ignore-true-labels early
    labels_present = False
    try:
        if isinstance(split_obj, dict) and 'raw' in split_obj and hasattr(split_obj['raw'], 'columns'):
            labels_present = 'label' in split_obj['raw'].columns
            if labels_present:
                cnt = int(split_obj['raw']['label'].notnull().sum())
                logger.info("Split pickle raw contains 'label' column — true labels present (count=%d).", cnt)
    except Exception:
        labels_present = False

    # If user asked to ignore true labels, immediately drop y_test for the rest of the run
    if getattr(args, 'ignore_true_labels', False):
        y_test = None
        logger.info("User requested to ignore true labels for evaluation (--ignore-true-labels): metrics will not be computed.")
    # --- END

    elif isinstance(split_obj, (list, tuple)):
        try:
            if len(split_obj) >= 1:
                X_train_scaled = split_obj[0]
            if len(split_obj) >= 2:
                X_test_scaled = split_obj[1]
            if len(split_obj) >= 3:
                y_train = split_obj[2]
            if len(split_obj) >= 4:
                y_test = split_obj[3]
        except Exception:
            logger.warning('Could not unpack split pickle into 4 parts; continuing best-effort.')

    if X_test_scaled is None:
        logger.error('X_test not found in split pickle — aborting.')
        return

    logger.info("Loading model from %s", args.model)
    model_obj = load_pickle(args.model)
    model = model_obj['model'] if isinstance(model_obj, dict) and 'model' in model_obj else model_obj
    if isinstance(model_obj, dict) and 'label_encoder' in model_obj and label_encoder is None:
        label_encoder = model_obj['label_encoder']
        logger.info("Loaded label_encoder from model pickle.")

    model_feature_names = model_obj.get('feature_names') if isinstance(model_obj, dict) else None
    if model_feature_names is None:
        model_feature_names = feature_names

    model_fnames = check_feature_alignment(model, model_feature_names)
    if isinstance(model_fnames, (list, tuple, np.ndarray)) and hasattr(X_test_scaled, 'columns'):
        try:
            xcols = list(X_test_scaled.columns)
            if len(xcols) != len(model_fnames):
                logger.warning('Feature count mismatch: X_test has %d cols; model expects %d', len(xcols), len(model_fnames))
            else:
                if list(xcols) != list(model_fnames):
                    logger.warning('Feature names differ between X_test and model; first 10 X_test: %s', xcols[:10])
        except Exception:
            logger.debug('Could not fetch X_test columns; skipping detailed alignment check.')

    class ModelWrapperSimple:
        def __init__(self, inner, classes_list=None, feature_names=None):
            self.inner = inner
            self.classes_ = np.array([str(c) for c in classes_list]) if classes_list is not None else getattr(inner, 'classes_', None)
            self.feature_names = feature_names
        def predict_proba(self, X):
            X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(1, -1)
            return self.inner.predict_proba(X_arr)
        def predict(self, X):
            X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(1, -1)
            return self.inner.predict(X_arr)

    model_classes = getattr(model, 'classes_', None)
    if model_classes is None and label_encoder is not None and hasattr(label_encoder, 'classes_'):
        model_classes = label_encoder.classes_
    wrapped = ModelWrapperSimple(model, classes_list=model_classes, feature_names=model_feature_names)

    icp = InductiveConformalPredictor(wrapped, classes=getattr(wrapped, 'classes_', None), mondrian=args.mondrian, missing_class_strategy='global')

    calib_meta = None
    if args.calib and os.path.exists(args.calib):
        try:
            raw_for_reconcile = None
            if isinstance(model_obj, dict) and 'model' in model_obj:
                raw_for_reconcile = model_obj['model']
            else:
                raw_for_reconcile = model if model is not None else model_obj

            icp, wrapper_or_model, calib_meta = reconcile_icp_with_calib_json(icp, args.calib, raw_for_reconcile,
                                                                              args.mondrian, label_encoder=label_encoder)

            if wrapper_or_model is not None:
                wrapped = wrapper_or_model

            if not getattr(icp, 'calib_scores', None):
                logger.error(
                    "Calibration appears not loaded (icp.calib_scores empty). Aborting prediction to avoid degenerate p_values. Check calibration JSON and classes order.")
            calib_mondrian_flag = False
            if isinstance(calib_meta, dict):
                meta_block = calib_meta.get('meta') if isinstance(calib_meta.get('meta'), dict) else calib_meta
                try:
                    calib_mondrian_flag = bool(meta_block.get('mondrian')) if meta_block is not None else False
                except Exception:
                    calib_mondrian_flag = False
            if calib_mondrian_flag and not args.mondrian:
                logger.info("Calibration file requested mondrian=True; setting mondrian mode for prediction (use --mondrian to replicate).")
                args.mondrian = True
        except Exception as e:
            logger.warning("Calibration reconciliation failed: %s", e)

    if not getattr(icp, 'calib_scores', None):
        try:
            if X_train_scaled is None or y_train is None:
                raise RuntimeError('Cannot create calibration: X_train or y_train is None')
            if train_test_split is None:
                raise RuntimeError('sklearn train_test_split unavailable; cannot auto-create calibration')
            X_cal, _, y_cal, _ = train_test_split(X_train_scaled, y_train, test_size=0.8, stratify=y_train, random_state=42)
            y_cal_labels = safe_inverse_labels(label_encoder, y_cal)
            icp.fit(X_cal, y_cal_labels, overwrite=True)
            if args.calib:
                try:
                    icp.save_calibration(args.calib)
                    logger.info("Saved generated calibration to %s", args.calib)
                except Exception:
                    logger.debug('Could not save calibration file.')
        except Exception as e:
            logger.warning('Failed to create calibration automatically: %s', e)

    alphas = args.alpha_sweep if args.alpha_sweep else [args.alpha]

    final_outputs = []

    mondrian_vals = None
    if args.mondrian:
        if args.mondrian_vals_from == 'pred':
            try:
                preds = wrapped.predict(X_test_scaled)
                mondrian_vals = [decode_label_safe(p, label_encoder) for p in preds]
                logger.info("Using predicted labels as mondrian_vals (len=%d).", len(mondrian_vals))
            except Exception as e:
                logger.warning("Could not compute model preds for mondrian: %s", e)
                mondrian_vals = None
        elif args.mondrian_vals_from == 'true' and y_test is not None:
            try:
                mondrian_vals = safe_inverse_labels(label_encoder, y_test).astype(str).tolist()
                logger.info("Using true labels as mondrian_vals (len=%d).", len(mondrian_vals))
            except Exception as e:
                logger.warning("Could not prepare true labels for mondrian: %s", e)
                mondrian_vals = None

    for alpha in alphas:
        try:
            logger.info('Predicting with ICP alpha=%s (mondrian=%s)', alpha, args.mondrian)
            df_results = icp.predict(X_test_scaled, mondrian_vals=mondrian_vals if args.mondrian else None, alpha=alpha, return_type='df', return_probs=True)
        except Exception as e:
            logger.exception('ICP prediction failed for alpha %s: %s', alpha, e)
            continue

        if df_results is None or df_results.shape[0] == 0:
            logger.warning("ICP returned empty df_results for alpha=%s; skipping.", alpha)
            continue

        try:
            if y_test is not None:
                df_results['true_label'] = safe_inverse_labels(label_encoder, y_test)
            else:
                df_results['true_label'] = None
        except Exception:
            df_results['true_label'] = None

        try:
            if 'WindowFeaturesID' not in df_results.columns or df_results['WindowFeaturesID'].isnull().all():
                wf_ids_test = None
                candidates_keys = [k for k in split_obj.keys()] if isinstance(split_obj, dict) else []
                for k in candidates_keys:
                    if 'wf' in k.lower() or 'window' in k.lower() or 'id' in k.lower():
                        try:
                            arr = np.asarray(split_obj.get(k))
                            if arr.size == df_results.shape[0]:
                                wf_ids_test = arr.astype(int)
                                break
                        except Exception:
                            continue
                if wf_ids_test is not None and len(wf_ids_test) == len(df_results):
                    df_results = df_results.reset_index(drop=True)
                    df_results['WindowFeaturesID'] = wf_ids_test
                    logger.info('Attached WindowFeaturesID from split')
        except Exception:
            logger.debug('Could not attach WindowFeaturesID from split')

        df_results.columns = [str(c) for c in df_results.columns]

        def compute_pred_prob_row(r: pd.Series) -> Optional[float]:
            try:
                if 'pred_prob' in r.index and pd.notnull(r.get('pred_prob')):
                    return float(r.get('pred_prob'))
            except Exception:
                pass
            try:
                if 'PredictionProbPredicted' in r.index and pd.notnull(r.get('PredictionProbPredicted')):
                    return float(r.get('PredictionProbPredicted'))
            except Exception:
                pass
            try:
                if 'PredictionProbaJson' in r.index and pd.notnull(r.get('PredictionProbaJson')):
                    pm = parse_prob_json_field(r.get('PredictionProbaJson'))
                    pl = str(r.get('PredictionLabel') or r.get('predicted') or '').strip().lower()
                    if pl and pl in pm:
                        return float(pm.get(pl))
                    if 'benign' in pm:
                        try:
                            return max(0.0, 1.0 - float(pm.get('benign')))
                        except Exception:
                            pass
                    if pm:
                        try:
                            return max([float(v) for v in pm.values()])
                        except Exception:
                            pass
            except Exception:
                pass
            for k in r.index:
                if 'proba' in str(k).lower() or 'prob' in str(k).lower():
                    try:
                        cand = r.get(k)
                        if isinstance(cand, (dict, str)):
                            pm = parse_prob_json_field(cand)
                            if pm:
                                return max([float(v) for v in pm.values()])
                    except Exception:
                        pass
            return None

        df_results['pred_prob_effective'] = df_results.apply(compute_pred_prob_row, axis=1)

        try:
            if 'final_label' in df_results.columns:
                df_results['final_label'] = df_results['final_label']
            elif 'FinalLabel' in df_results.columns:
                df_results['final_label'] = df_results['FinalLabel']
            else:
                df_results['final_label'] = None

            df_results['final_label'] = df_results['final_label'].apply(lambda v: decode_label_safe(v, label_encoder) if pd.notnull(v) else None)
            df_results['true_label'] = df_results['true_label'].apply(lambda v: decode_label_safe(v, label_encoder) if pd.notnull(v) else None)
            if 'predicted' in df_results.columns:
                df_results['predicted'] = df_results['predicted'].apply(lambda v: decode_label_safe(v, label_encoder) if pd.notnull(v) else None)
            elif 'predicted_label' in df_results.columns:
                df_results['predicted'] = df_results['predicted_label'].apply(lambda v: decode_label_safe(v, label_encoder) if pd.notnull(v) else None)
            elif 'PredictionLabel' in df_results.columns:
                df_results['predicted'] = df_results['PredictionLabel'].apply(lambda v: decode_label_safe(v, label_encoder) if pd.notnull(v) else None)

            df_results['p_values_max'] = df_results.apply(lambda r: compute_max_pval_from_row(r), axis=1)
            pvals_ser = pd.to_numeric(df_results['p_values_max'], errors='coerce')
            non_nan = pvals_ser.dropna()
            logger.info("p_values_max: count=%d, nan=%d", int(len(pvals_ser)), int(pvals_ser.isna().sum()))
            try:
                logger.info("p_values_max describe: %s", non_nan.describe().to_dict() if not non_nan.empty else "{}")
            except Exception:
                pass

            degenerate = False
            degenerate_reason = None
            try:
                if non_nan.empty:
                    degenerate = True
                    degenerate_reason = 'all_nan'
                    logger.warning("p_values_max: all values are NaN -> degenerate calibration/prediction.")
                else:
                    uv = np.unique(non_nan.fillna(-1))
                    if len(uv) == 1:
                        degenerate = True
                        degenerate_reason = 'constant'
                        logger.warning("p_values_max: constant value across all rows -> degenerate calibration/prediction. value=%s", float(uv[0]))
            except Exception:
                pass

            if degenerate:
                try:
                    classes_order = None
                    if hasattr(icp, 'classes_') and icp.classes_ is not None:
                        classes_order = list(icp.classes_)
                    elif hasattr(wrapped, 'classes_') and wrapped.classes_ is not None:
                        classes_order = list(wrapped.classes_)
                    else:
                        classes_order = None

                    df_recomp = recompute_pvalues_from_calibration(df_results, icp, wrapped, calib_meta, X_test_scaled, classes_order=classes_order)
                    if 'p_values_max' in df_recomp.columns and df_recomp['p_values_max'].notnull().any():
                        df_results['p_values_max'] = df_recomp['p_values_max']
                        if 'PValues' in df_recomp.columns:
                            df_results['PValues'] = df_recomp['PValues']
                        logger.info('Replaced p_values_max with recomputed values (degenerate reason=%s).', degenerate_reason)
                        pvals_ser = pd.to_numeric(df_results['p_values_max'], errors='coerce')
                        non_nan = pvals_ser.dropna()
                except Exception as e:
                    logger.warning('Recompute p-values failed: %s', e)
            try:
                if 'p_values_max' in df_results.columns:
                    pvals_ser = pd.to_numeric(df_results['p_values_max'], errors='coerce')
                else:
                    def _row_max_from_pvalues(x):
                        try:
                            pv_map = _parse_pvals_any(x)
                            if pv_map:
                                return max([float(v) for v in pv_map.values()])
                        except Exception:
                            pass
                        return np.nan

                    pvals_ser = df_results.apply(lambda r: _row_max_from_pvalues(
                        r.get('PValues') if 'PValues' in r.index else r.get('p_values')), axis=1)
                    pvals_ser = pd.to_numeric(pvals_ser, errors='coerce')

                df_results['p_values_max'] = pvals_ser.values

                mask_low_p = pvals_ser.notnull() & (pvals_ser < float(alpha))
                logger.info("p-values rule (after recompute) will mark %d rows as unknown (p_values_max < alpha=%s).",
                            int(mask_low_p.sum()), alpha)

                def decide_final_label(row):
                    try:
                        pred = None
                        for k in ('predicted', 'PredictionLabel', 'predicted_label'):
                            if k in row.index and pd.notnull(row.get(k)):
                                pred = str(row.get(k)).strip()
                                break
                        if pred is None:
                            pred = row.get('predicted') if 'predicted' in row.index else None
                        pv_raw = row.get('PValues') if 'PValues' in row.index else row.get(
                            'p_values') if 'p_values' in row.index else None
                        pv_map = _parse_pvals_any(pv_raw)
                        if not pv_map:
                            try:
                                if float(row.get('p_values_max', 0.0)) >= float(alpha):
                                    return pred
                                else:
                                    return 'unknown'
                            except Exception:
                                return 'unknown'
                        pred_key = str(pred).strip().lower() if pred is not None else None
                        pv_map_low = {str(k).strip().lower(): float(v) for k, v in pv_map.items()}
                        if pred_key and pred_key in pv_map_low and pv_map_low[pred_key] >= float(alpha):
                            return pred_key
                        any_ok = [k for k, v in pv_map_low.items() if v >= float(alpha)]
                        if any_ok:
                            if pred_key in any_ok:
                                return pred_key
                            else:
                                return max(pv_map_low.items(), key=lambda kv: kv[1])[0]
                        return 'unknown'
                    except Exception:
                        return 'unknown'

                df_results['final_label'] = df_results.apply(decide_final_label, axis=1)

            except Exception as e:
                logger.exception("Failed to update p_values / final_label after recompute: %s", e)
            mask_low_p = pvals_ser.notnull() & (pvals_ser < float(alpha))
            logger.info("p-values rule will mark %d rows as unknown (p_values_max < alpha=%s).", int(mask_low_p.sum()), alpha)
            df_results.loc[mask_low_p, 'final_label'] = 'unknown'

            fallback_used_count = 0
            if degenerate:
                logger.warning("degenerate p_values detected.")
            if (degenerate and args.enable_fallback_unknown) or args.fallback_always:
                thr = float(args.fallback_threshold)
                gap_thr = float(args.fallback_top2_gap)
                df_results['top2_gap'] = df_results.apply(lambda r: compute_top2_gap_from_proba(r), axis=1)
                cond_prob_low = df_results['pred_prob_effective'].isnull() | (df_results['pred_prob_effective'] < thr)
                cond_gap_small = df_results['top2_gap'].isnull() | (df_results['top2_gap'] < gap_thr)
                fallback_mask = cond_prob_low & cond_gap_small
                already_unknown_mask = df_results['final_label'].astype(str).str.lower() == 'unknown'
                new_fallback = (~already_unknown_mask) & fallback_mask
                if new_fallback.any():
                    df_results.loc[new_fallback, 'final_label'] = 'unknown'
                    fallback_used_count = int(new_fallback.sum())
                    logger.info("Fallback rule marked %d rows as 'unknown' (pred_prob_effective < %s and top2_gap < %s).", fallback_used_count, thr, gap_thr)
                else:
                    logger.info("Fallback rule did not mark any new unknown rows.")
            else:
                logger.debug("Fallback not applied (degenerate=%s, enable_fallback=%s, fallback_always=%s).", degenerate, args.enable_fallback_unknown, args.fallback_always)

            def norm_label(v):
                if v is None:
                    return None
                try:
                    s = str(v).strip()
                    if s == '' or s.lower() in ('none', 'nan'):
                        return None
                    return s.lower()
                except Exception:
                    return None

            df_results['final_label'] = df_results['final_label'].apply(norm_label)
            if 'predicted' in df_results.columns:
                df_results['predicted'] = df_results['predicted'].apply(lambda v: norm_label(v))

            mask_unknown_combined = df_results['final_label'].notnull() & (df_results['final_label'].astype(str).str.lower() == 'unknown')
            logger.info("Final unknown count after all rules for alpha=%s: %d (pvalues_rule=%d, fallback=%d)", alpha, int(mask_unknown_combined.sum()), int(mask_low_p.sum()), int(fallback_used_count))
        except Exception as e:
            logger.exception("Error during decoding / p_values_max computation: %s", e)
            mask_unknown_combined = pd.Series([False]*len(df_results), index=df_results.index)


        pred_rows, wf_list = prepare_predictions_rows_from_df(df_results)
        wf_to_predid = {}
        if pred_rows and not args.no_db_insert:
            wf_to_predid = insert_predictions_batch(pred_rows)

        conf_rows = prepare_conformal_rows(df_results, args.model_version, alpha)
        if conf_rows and not args.no_db_insert:
            insert_conformal_rows(conf_rows)

        skipped_alerts = 0
        if not args.no_db_insert:
            skipped_alerts = prepare_alerts_and_insert(df_results, wf_to_predid, args.model_version)

        summary = {}
        summary['alpha'] = alpha
        summary['n_rows'] = len(df_results)
        try:
            final_label_counts = df_results['final_label'].fillna('').astype(str).str.lower().replace({'':'<none>'}).value_counts().to_dict()
            if '<none>' in final_label_counts:
                count_none = final_label_counts.pop('<none>')
                if count_none:
                    final_label_counts['(none)'] = count_none
            summary['final_label_counts'] = final_label_counts
        except Exception:
            summary['final_label_counts'] = {}
        summary['unknown_count'] = int((df_results['final_label'].astype(str).str.lower() == 'unknown').sum())
        if 'true_label' in df_results.columns and df_results['true_label'].notnull().any():
            true_ben_mask = pd.Series(df_results['true_label']).astype(str).str.lower() == 'benign'
            if true_ben_mask.sum() > 0:
                fp_unknown = int(((df_results['final_label'].astype(str).str.lower() == 'unknown') & true_ben_mask).sum())
                summary['n_benign'] = int(true_ben_mask.sum())
                summary['false_unknown_rate'] = float(fp_unknown / int(true_ben_mask.sum()))
            else:
                summary['n_benign'] = 0
                summary['false_unknown_rate'] = None
        else:
            summary['n_benign'] = None
            summary['false_unknown_rate'] = None

        if precision_recall_fscore_support is not None and 'true_label' in df_results.columns and df_results['true_label'].notnull().any():
            try:
                y_true = [str(x) for x in df_results['true_label']]
                y_pred = [str(x) if x is not None else 'NONE' for x in df_results['final_label']]
                pmacro = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
                pmicro = precision_recall_fscore_support(y_true, y_pred, average='micro', zero_division=0)
                summary['precision_macro'] = float(pmacro[0])
                summary['recall_macro'] = float(pmacro[1])
                summary['f1_macro'] = float(pmacro[2])
                summary['precision_micro'] = float(pmicro[0])
                summary['recall_micro'] = float(pmicro[1])
                summary['f1_micro'] = float(pmicro[2])
            except Exception as e:
                logger.debug('Metrics computation failed: %s', e)

        final_outputs.append(summary)

        ts = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
        out_csv = os.path.join(out_dir, f'merged_predictions_alpha_{alpha}_{ts}.csv')

        try:
            if 'pred_prob' not in df_results.columns:
                df_results['pred_prob'] = df_results['pred_prob_effective']
            df_results['final_label'] = df_results['final_label'].fillna('').astype(str)
            df_results.to_csv(out_csv, index=False)
            logger.info('Wrote merged CSV to %s', out_csv)
        except Exception as e:
            logger.warning('Failed to write merged CSV: %s', e)
        # log sample unknown rows for debugging
        try:
            unknown_sample = df_results.loc[mask_unknown_combined]
            if not unknown_sample.empty:
                dbg_path = os.path.join(out_dir, f'unknown_sample_alpha_{alpha}_{ts}.csv')
                unknown_sample.head(100).to_csv(dbg_path, index=False)
                logger.info("Wrote sample of unknown rows to %s (count=%d)", dbg_path, len(unknown_sample))
        except Exception:
            logger.exception("Failed to write unknown sample")
    summary_path = os.path.join(out_dir, f"zero_day_run_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.json")
    try:
        with open(summary_path, 'w', encoding='utf-8') as sf:
            json.dump(final_outputs, sf, ensure_ascii=False, indent=2)
        logger.info('Saved summary JSON: %s', summary_path)
    except Exception as e:
        logger.warning('Failed to write summary JSON: %s', e)

    logger.info('Finished. Results written to %s', out_dir)


if __name__ == '__main__':
    main()