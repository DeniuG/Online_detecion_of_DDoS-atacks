#!/usr/bin/env python3
"""
day3_online_no_drift_fixed.py  (updated)

Исправления и улучшения:
 - Поддержка новых полей Predictions: PredictionProbPredicted, PredictionProbAttack, PredictionProbaJson
 - Если PredictionProbAttack отсутствует — пытаемся вычислить prob_attack из proba json или fallback logic
 - compute_time_to_detect_from_wf использует prob_attack и корректно вычисляет PredIsAttack
 - batch SQLs обновлены
 - остальные устойчивые улучшения без изменения основной логики
"""
import os
import sys
import json
import time
import argparse
import logging
import tempfile
from datetime import datetime, timedelta
from dateutil.parser import parse as dateutil_parse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append('/app')
try:
    from db_client import read_query, execute
except Exception as e:
    raise RuntimeError("Cannot import db_client: %s" % e)

# optional streamer import
try:
    from streamer import stream_from_sql
except Exception:
    stream_from_sql = None

TS = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
OUT_DIR = "/experiments/online_no_drift"
try:
    os.makedirs(OUT_DIR, exist_ok=True)
except Exception:
    # if we cannot create the experiments dir (permissions), we'll fallback when writing
    logging.getLogger().warning("Cannot ensure OUT_DIR exists: %s (will fallback when writing files)", OUT_DIR)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("online_no_drift")

# глобальный порог используемый в нескольких местах
PROB_THRESHOLD = 0.5

def _safe_series_to_datetime(s):
    """
    Попытаться быстро привести Series к datetime:
    """
    try:
        res = pd.to_datetime(s, errors='coerce')
        if not isinstance(res, pd.Series):
            res = pd.Series(res, index=s.index if hasattr(s, 'index') else None)
        return res
    except Exception:
        parsed = []
        vals = s.tolist() if hasattr(s, "tolist") else list(s)
        for v in vals:
            parsed.append(parse_maybe_epoch(v))
        return pd.to_datetime(pd.Series(parsed), errors='coerce')


def _series_has_any_non_na(series):
    """
    Надёжно проверить, есть ли в series хотя бы одно "полезное" (non-NaT) значение.
    """
    try:
        s = series.dropna()
        if s.empty:
            return False
        for v in s.iloc[:100]:
            if not (v is None):
                if not pd.isna(v):
                    return True
        return False
    except Exception:
        try:
            for v in series:
                if v is None:
                    continue
                if not pd.isna(v):
                    return True
            return False
        except Exception:
            return False



# ---------------- DB wrappers ----------------
def _format_sql_literal_for_inlining(pv):
    try:
        if pv is None:
            return "NULL"
        if isinstance(pv, pd.Timestamp):
            pv = pv.to_pydatetime()
        if isinstance(pv, datetime):
            return "'" + pv.strftime("%Y-%m-%d %H:%M:%S") + "'"
        if isinstance(pv, (np.integer, np.floating, int, float)):
            return str(pv)
        if isinstance(pv, bool):
            return "1" if pv else "0"
        s = str(pv)
        return "'" + s.replace("'", "''") + "'"
    except Exception:
        s = str(pv)
        return "'" + s.replace("'", "''") + "'"

def safe_read(sql, params=None):
    try:
        if params is None:
            return read_query(sql)
        try:
            return read_query(sql, params)
        except TypeError:
            if not isinstance(params, (list, tuple)):
                params = (params,)
            s = sql
            for pv in params:
                repl = _format_sql_literal_for_inlining(pv)
                s = s.replace("?", repl, 1)
            return read_query(s)
    except Exception:
        logger.exception("safe_read failed")
        raise

def safe_execute(sql, params=None):
    try:
        if params is None:
            return execute(sql)
        try:
            return execute(sql, params)
        except TypeError:
            if not isinstance(params, (list, tuple)):
                params = (params,)
            s = sql
            for pv in params:
                repl = _format_sql_literal_for_inlining(pv)
                s = s.replace("?", repl, 1)
            return execute(s)
    except Exception:
        logger.exception("safe_execute failed")
        raise

# ---------------- utilities ----------------
def parse_maybe_epoch(val):
    try:
        if pd.isna(val):
            return pd.NaT
    except Exception:
        pass

    if val is None:
        return pd.NaT
    if isinstance(val, (pd.Timestamp, datetime)):
        return pd.to_datetime(val)
    try:
        if isinstance(val, (int, float, np.integer, np.floating)):
            v = float(val)
            if v > 1e12:
                return pd.to_datetime(int(v), unit='ms', errors='coerce')
            elif v > 1e9:
                return pd.to_datetime(int(v), unit='s', errors='coerce')
            else:
                return pd.to_datetime(v, unit='s', errors='coerce')
    except Exception:
        pass
    try:
        s = str(val).strip()
        if s == '':
            return pd.NaT
        if s.isdigit():
            v = int(s)
            if v > 1e12:
                return pd.to_datetime(v, unit='ms', errors='coerce')
            elif v > 1e9:
                return pd.to_datetime(v, unit='s', errors='coerce')
        return pd.to_datetime(s, errors='coerce')
    except Exception:
        return pd.NaT

def _write_csv_with_fallback(df, path):
    try:
        df.to_csv(path, index=False)
        logger.info("Saved CSV to %s", path)
        return path
    except PermissionError as e:
        fallback = os.path.join(tempfile.gettempdir(), os.path.basename(path))
        try:
            df.to_csv(fallback, index=False)
            logger.warning("Permission denied writing %s, saved instead to %s", path, fallback)
            return fallback
        except Exception:
            logger.exception("Failed to save CSV to fallback %s", fallback)
            raise
    except Exception:
        logger.exception("Failed to save CSV %s", path)
        raise


def _write_json_with_fallback(obj, path):
    try:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
        logger.info("Saved JSON to %s", path)
        return path
    except PermissionError:
        fallback = os.path.join(tempfile.gettempdir(), os.path.basename(path))
        try:
            with open(fallback, 'w', encoding='utf-8') as f:
                json.dump(obj, f, indent=2, ensure_ascii=False)
            logger.warning("Permission denied writing %s, saved JSON instead to %s", path, fallback)
            return fallback
        except Exception:
            logger.exception("Failed to save JSON to fallback %s", fallback)
            raise
    except Exception:
        logger.exception("Failed to save JSON %s", path)
        raise

# ---------------- fetch helpers ----------------
def fetch_wfs_by_ids_in_batches(wf_ids, chunk_size=500):
    if not wf_ids:
        return []
    out = []
    for i in range(0, len(wf_ids), chunk_size):
        chunk = wf_ids[i:i+chunk_size]
        ids_str = ",".join(str(int(x)) for x in chunk)
        sql = f"SELECT WindowFeaturesID, WindowStart, WindowEnd, Label FROM WindowFeaturesExtended WHERE WindowFeaturesID IN ({ids_str})"
        try:
            rows = safe_read(sql)
            if rows:
                out.extend(rows)
        except Exception as e:
            logger.warning("Chunk fetch failed for indices %d..%d: %s", i, i+len(chunk)-1, e)
    return out



def fetch_predictions_for_wfids_in_batches(wf_ids, chunk_size=500):
    """Fetch Predictions rows for wf_ids, chunked. Includes new prob columns if present."""
    if not wf_ids:
        return []
    out = []
    for i in range(0, len(wf_ids), chunk_size):
        chunk = wf_ids[i:i+chunk_size]
        ids_str = ",".join(str(int(x)) for x in chunk)
        # request additional columns where available
        sql = ("SELECT PredictionsID, WindowFeaturesID, Ts, PredictionLabel, PredictionProb, "
               "PredictionProbPredicted, PredictionProbAttack, PredictionProbaJson, Latency_ms "
               f"FROM Predictions WHERE WindowFeaturesID IN ({ids_str}) ORDER BY Ts ASC")
        try:
            rows = safe_read(sql)
            if rows:
                out.extend(rows)
        except Exception as e:
            logger.warning("Predictions chunk fetch failed for ids %d..%d: %s", i, i+len(chunk)-1, e)
            # fallback smaller chunks
            try:
                for j in range(0, len(chunk), 50):
                    small = chunk[j:j+50]
                    ids_s = ",".join(str(int(x)) for x in small)
                    sql2 = ("SELECT PredictionsID, WindowFeaturesID, Ts, PredictionLabel, PredictionProb, "
                            "PredictionProbPredicted, PredictionProbAttack, PredictionProbaJson, Latency_ms "
                            f"FROM Predictions WHERE WindowFeaturesID IN ({ids_s}) ORDER BY Ts ASC")
                    try:
                        r2 = safe_read(sql2)
                        if r2:
                            out.extend(r2)
                    except Exception:
                        logger.debug("Small chunk failed as well")
                        continue
            except Exception:
                continue
    return out

# ---------------- main loader ----------------
def load_predictions_and_windows(max_history_days=30):
    """
    Load predictions, clean Ts, and join with WindowFeaturesExtended.
    Returns merged DataFrame with columns from Predictions + WindowStart, WindowEnd, Label.
    """
    try:
        preds = safe_read("SELECT PredictionsID, WindowFeaturesID, Ts, PredictionLabel, PredictionProb, PredictionProbPredicted, PredictionProbAttack, PredictionProbaJson, Latency_ms FROM Predictions ORDER BY Ts ASC")
    except Exception:
        logger.exception("Failed to read Predictions")
        preds = []

    if not preds:
        logger.warning("No Predictions rows found.")
        return pd.DataFrame()

    if isinstance(preds[0], dict):
        dfp = pd.DataFrame(preds)
    else:
        # fallback: create with potential extra cols absent -> fill later
        dfp = pd.DataFrame(preds, columns=["PredictionsID","WindowFeaturesID","Ts","PredictionLabel","PredictionProb","PredictionProbPredicted","PredictionProbAttack","PredictionProbaJson","Latency_ms"])

    dfp['Ts_parsed'] = [parse_maybe_epoch(x) for x in dfp['Ts']]
    before = len(dfp)
    dfp = dfp[~dfp['Ts_parsed'].isna()].copy()
    dropped = before - len(dfp)
    if dropped:
        logger.info("Dropped %d prediction rows with invalid Ts", dropped)

    if 'WindowFeaturesID' in dfp.columns:
        dfp['WindowFeaturesID'] = pd.to_numeric(dfp['WindowFeaturesID'], errors='coerce').astype('Int64')
        dfp = dfp[~dfp['WindowFeaturesID'].isna()].copy()
        dfp['WindowFeaturesID'] = dfp['WindowFeaturesID'].astype(int)

    if dfp.empty:
        logger.warning("No valid Predictions after cleaning.")
        return pd.DataFrame()

    newest = dfp['Ts_parsed'].max()
    oldest_allowed = newest - pd.Timedelta(days=max_history_days)
    if dfp['Ts_parsed'].min() < oldest_allowed:
        removed = (dfp['Ts_parsed'] < oldest_allowed).sum()
        dfp = dfp[dfp['Ts_parsed'] >= oldest_allowed].copy()
        logger.info("Trimmed %d prediction rows older than %d days (max_history_days=%d).", removed, max_history_days, max_history_days)

    wf_ids = sorted(dfp['WindowFeaturesID'].unique().tolist())
    logger.info("Unique WindowFeaturesIDs in predictions: %d (min=%s max=%s)", len(wf_ids), wf_ids[0] if wf_ids else None, wf_ids[-1] if wf_ids else None)
    if wf_ids:
        logger.info("Earliest WFID present in Predictions: %s", wf_ids[0])

    min_ts = dfp['Ts_parsed'].min()
    max_ts = dfp['Ts_parsed'].max()
    margin = pd.Timedelta(minutes=5)
    dfw = pd.DataFrame()
    try:
        rows_by_range = safe_read(
            "SELECT WindowFeaturesID, WindowStart, WindowEnd, Label FROM WindowFeaturesExtended "
            "WHERE WindowStart BETWEEN ? AND ? ORDER BY WindowStart ASC",
            (min_ts - margin, max_ts + margin)
        )
        if rows_by_range:
            dfw = pd.DataFrame(rows_by_range) if isinstance(rows_by_range[0], dict) else pd.DataFrame(rows_by_range, columns=["WindowFeaturesID","WindowStart","WindowEnd","Label"])
            logger.info("Fetched %d WindowFeatures rows by time-range.", len(dfw))
    except Exception as e:
        logger.warning("Range fetch of WindowFeaturesExtended failed: %s", e)
        dfw = pd.DataFrame()

    need_ids = wf_ids.copy()
    if not dfw.empty and 'WindowFeaturesID' in dfw.columns:
        found = set(dfw['WindowFeaturesID'].astype(int).unique().tolist())
        need_ids = [i for i in wf_ids if i not in found]

    if need_ids:
        logger.info("Fetching %d WindowFeatures rows by batched IN() (chunk_size=500).", len(need_ids))
        rows_batch = fetch_wfs_by_ids_in_batches(need_ids, chunk_size=500)
        if rows_batch:
            dfb = pd.DataFrame(rows_batch) if isinstance(rows_batch[0], dict) else pd.DataFrame(rows_batch, columns=["WindowFeaturesID","WindowStart","WindowEnd","Label"])
            dfw = pd.concat([dfw, dfb], ignore_index=True, sort=False) if not dfw.empty else dfb

    if dfw.empty:
        logger.warning("No WindowFeaturesExtended rows found for wf ids. Predictions will be returned without window info.")
        dfp['WindowStart'] = pd.NaT
        dfp['WindowEnd'] = pd.NaT
        dfp['Label'] = None
        dfp = dfp.rename(columns={'Ts_parsed':'Ts'})
        return dfp

    dfw['WindowStart'] = [parse_maybe_epoch(x) for x in dfw['WindowStart']]
    dfw['WindowEnd'] = [parse_maybe_epoch(x) for x in dfw['WindowEnd']] if 'WindowEnd' in dfw.columns else pd.NaT
    if 'Label' in dfw.columns:
        dfw['Label'] = dfw['Label'].astype(object).where(~dfw['Label'].isnull(), None)
        dfw['Label'] = dfw['Label'].astype(str).str.strip().str.lower().replace({'nan': None, 'none': None, 'null': None})
        dfw.loc[dfw['Label'].isin(['none','nan','nan.0']), 'Label'] = None

    merged = dfp.merge(dfw, how='left', on='WindowFeaturesID', suffixes=('','_wf'))
    merged = merged.rename(columns={'Ts_parsed':'Ts'})

    # --- NORMALIZE LABELS / PREDICTIONS / PROBS ---
    if 'Label' in merged.columns:
        merged['Label'] = merged['Label'].astype(object).where(~merged['Label'].isnull(), None)
        merged['Label'] = merged['Label'].astype(str).str.strip().str.lower().replace({'nan': None, 'none': None, 'null': None})
        merged.loc[merged['Label'].isin(['none','nan','nan.0']), 'Label'] = None

    if 'PredictionLabel' in merged.columns:
        merged['PredictionLabel'] = merged['PredictionLabel'].astype(object).where(~merged['PredictionLabel'].isnull(), None)
        merged['PredictionLabel'] = merged['PredictionLabel'].astype(str).str.strip().str.lower().replace({'nan': None, 'none': None, 'null': None})
        merged.loc[merged['PredictionLabel'].isin(['none','nan','nan.0']), 'PredictionLabel'] = None

        def _normalize_pred_label(x):
            if x is None:
                return None
            xs = str(x).strip()
            try:
                if xs.replace('.', '', 1).isdigit():
                    xi = int(float(xs))
                    return str(xi)
            except Exception:
                pass
            return xs
        merged['PredictionLabel'] = [_normalize_pred_label(x) for x in merged['PredictionLabel']]

    # ensure numeric types where present
    if 'PredictionProb' in merged.columns:
        merged['PredictionProb'] = pd.to_numeric(merged['PredictionProb'], errors='coerce')
    if 'PredictionProbPredicted' in merged.columns:
        merged['PredictionProbPredicted'] = pd.to_numeric(merged['PredictionProbPredicted'], errors='coerce')
    if 'PredictionProbAttack' in merged.columns:
        merged['PredictionProbAttack'] = pd.to_numeric(merged['PredictionProbAttack'], errors='coerce')

    # unify proba json column to string if exists
    if 'PredictionProbaJson' in merged.columns:
        # leave as is (could be None or JSON string)
        merged['PredictionProbaJson'] = merged['PredictionProbaJson'].where(~merged['PredictionProbaJson'].isin(['', 'NULL', 'None']), None)

    # Compute prob_attack prioritizing PredictionProbAttack -> PredictionProbaJson -> fallback to PredictionProb
    def _compute_attack_from_row(row):
        # priority 1: explicit column (support both snake/camel)
        try:
            if 'PredictionProbAttack' in row and row.get('PredictionProbAttack') not in (None, pd.NA, ''):
                return float(row.get('PredictionProbAttack'))
        except Exception:
            pass
        try:
            if 'PredictionProb_attack' in row and row.get('PredictionProb_attack') not in (None, pd.NA, ''):
                return float(row.get('PredictionProb_attack'))
        except Exception:
            pass
        # priority 2: proba json
        pj = row.get('PredictionProbaJson', None)
        if pj is not None:
            try:
                if isinstance(pj, dict):
                    pdict = pj
                else:
                    pdict = json.loads(pj)
                # case-insensitive key search for 'benign'
                p_benign = None
                for k, v in pdict.items():
                    if str(k).strip().lower() == 'benign':
                        try:
                            p_benign = float(v)
                        except Exception:
                            p_benign = None
                        break
                # if benign key present -> attack = 1 - p_benign
                if p_benign is not None:
                    return max(0.0, min(1.0, 1.0 - p_benign))
                # else -> sum of non-benign probs
                s = 0.0
                for k, v in pdict.items():
                    if str(k).strip().lower() != 'benign':
                        try:
                            s += float(v)
                        except Exception:
                            pass
                return max(0.0, min(1.0, s))
            except Exception:
                pass
        # priority 3: PredictionProbPredicted + label context
        ppred = row.get('PredictionProbPredicted', None)
        pl = row.get('PredictionLabel', None)
        p_raw = row.get('PredictionProb', None)
        try:
            if ppred is not None and not pd.isna(ppred) and pl is not None:
                s = str(pl).strip().lower()
                if s == 'benign':
                    return max(0.0, min(1.0, 1.0 - float(ppred)))
                else:
                    return max(0.0, min(1.0, float(ppred)))
        except Exception:
            pass
        # fallback: use raw PredictionProb with auto-orientation inference handled elsewhere
        try:
            if p_raw is not None and not pd.isna(p_raw):
                return float(p_raw)
        except Exception:
            pass
        return pd.NA

    # compute column (vectorized apply)
    merged['PredictionProb_attack'] = merged.apply(_compute_attack_from_row, axis=1)

    # --- Compatibility alias: provide camelCase column expected by downstream code ---
    # coalesce existing PredictionProbAttack with computed PredictionProb_attack
    if 'PredictionProbAttack' not in merged.columns:
        merged['PredictionProbAttack'] = pd.Series([pd.NA] * len(merged))
    # convert to numeric where possible then fillna from computed
    try:
        merged['PredictionProbAttack'] = pd.to_numeric(merged['PredictionProbAttack'], errors='coerce')
    except Exception:
        pass
    merged['PredictionProbAttack'] = merged['PredictionProbAttack'].fillna(merged['PredictionProb_attack'])

    # binary normalization
    benign_aliases = set(['benign', 'normal', 'ok', '', None, 'none', 'nan'])
    def _norm_label_for_binary(x):
        if x is None:
            return None
        s = str(x).strip().lower()
        if s in benign_aliases:
            return 'benign'
        return s

    merged['Label_norm'] = merged['Label'].apply(_norm_label_for_binary)
    merged['PredictionLabel_norm'] = merged['PredictionLabel'].apply(lambda x: _norm_label_for_binary(x) if x is not None else None)

    # If still many NA in PredictionProb_attack, try auto-orientation based on PredictionProb (old behavior)
    na_attack_count = merged['PredictionProb_attack'].isna().sum() if 'PredictionProb_attack' in merged.columns else len(merged)
    if na_attack_count > 0:
        logger.debug("Rows with NA PredictionProb_attack: %d (out of %d). Attempting fallback orientation.", na_attack_count, len(merged))
        # old heuristic: mean comparisons using PredictionProb
        if 'PredictionProb' in merged.columns:
            mask_pred_benign = merged['PredictionLabel_norm'] == 'benign'
            mask_pred_attack = merged['PredictionLabel_norm'].notna() & (merged['PredictionLabel_norm'] != 'benign')
            mean_prob_if_label_benign = merged.loc[mask_pred_benign, 'PredictionProb'].dropna().mean() if mask_pred_benign.any() else None
            mean_prob_if_label_attack = merged.loc[mask_pred_attack, 'PredictionProb'].dropna().mean() if mask_pred_attack.any() else None
            logger.info("Fallback mean PredictionProb benign=%s attack=%s", mean_prob_if_label_benign, mean_prob_if_label_attack)
            prob_refers_to = 'attack'
            try:
                if mean_prob_if_label_benign is not None and mean_prob_if_label_attack is not None:
                    if mean_prob_if_label_benign - mean_prob_if_label_attack > 0.1:
                        prob_refers_to = 'benign'
                    else:
                        prob_refers_to = 'attack'
                elif mean_prob_if_label_benign is not None and mean_prob_if_label_attack is None:
                    prob_refers_to = 'benign' if mean_prob_if_label_benign > 0.6 else 'attack'
                elif mean_prob_if_label_attack is not None and mean_prob_if_label_benign is None:
                    prob_refers_to = 'attack' if mean_prob_if_label_attack > 0.5 else 'benign'
            except Exception:
                prob_refers_to = 'attack'

            logger.info("Auto-detected PredictionProb refers to: %s", prob_refers_to)

            def _compute_attack_from_rawprob(p):
                if pd.isna(p):
                    return pd.NA
                try:
                    p = float(p)
                except Exception:
                    return pd.NA
                if prob_refers_to == 'attack':
                    return min(max(p, 0.0), 1.0)
                else:
                    return min(max(1.0 - p, 0.0), 1.0)

            # fill missing PredictionProb_attack from PredictionProb via heuristic
            merged['PredictionProb_attack'] = merged['PredictionProb_attack'].fillna(merged['PredictionProb'].apply(_compute_attack_from_rawprob) if 'PredictionProb' in merged.columns else pd.Series([pd.NA]*len(merged)))
            # update camelCase alias as well
            merged['PredictionProbAttack'] = merged['PredictionProbAttack'].fillna(merged['PredictionProb_attack'])

    # Now compute resolved label from prob (threshold adjustable)
    def _label_from_prob(p_attack):
        if pd.isna(p_attack):
            return None
        return 'attack' if float(p_attack) >= PROB_THRESHOLD else 'benign'

    merged['_pred_by_prob_bool'] = merged['PredictionProb_attack'].apply(
        lambda x: True if (not pd.isna(x) and float(x) >= PROB_THRESHOLD) else (False if (not pd.isna(x)) else pd.NA))
    merged['_pred_by_label_bool'] = merged['PredictionLabel_norm'].apply(
        lambda x: False if (x is None or x == 'benign') else True)

    mask_both = merged['_pred_by_prob_bool'].notna() & merged['_pred_by_label_bool'].notna()
    inconsistency_rate = 0.0
    try:
        if mask_both.any():
            inconsistent = (merged.loc[mask_both, '_pred_by_prob_bool'] != merged.loc[mask_both, '_pred_by_label_bool'])
            inconsistency_rate = float(inconsistent.mean())
    except Exception:
        inconsistency_rate = 0.0

    logger.info(
        "Post-orientation consistency between textual PredictionLabel and prob-derived label: inconsistency=%.3f",
        inconsistency_rate)

    def _resolve_final(row):
        txt = row.get('PredictionLabel_norm', None)
        prob_lab = _label_from_prob(row.get('PredictionProb_attack', pd.NA))
        # prioritize available information:
        # - if prob available prefer prob when it disagrees, otherwise prefer textual if prob missing
        if txt is not None and (row.get('_pred_by_prob_bool') is pd.NA or pd.isna(row.get('_pred_by_prob_bool'))):
            return txt
        if txt is not None and (row.get('_pred_by_prob_bool') is not pd.NA and not pd.isna(row.get('_pred_by_prob_bool'))):
            try:
                if row['_pred_by_label_bool'] == row['_pred_by_prob_bool']:
                    return txt
                else:
                    return prob_lab
            except Exception:
                return prob_lab
        return prob_lab

    merged['PredictionLabel_resolved'] = merged.apply(_resolve_final, axis=1)

    def _to_bool_attack(x):
        if x is None:
            return pd.NA
        s = str(x).strip().lower()
        if s == 'benign':
            return False
        return True

    # PredIsAttack combines prob threshold and resolved textual label
    def _pred_is_attack_combined(row):
        # prefer prob
        try:
            p = row.get('PredictionProb_attack', None)
            if p is not None and not pd.isna(p):
                return bool(float(p) >= PROB_THRESHOLD)
        except Exception:
            pass
        # else fallback to resolved label
        try:
            rl = row.get('PredictionLabel_resolved', None)
            if rl is not None:
                return _to_bool_attack(rl)
        except Exception:
            pass
        return pd.NA

    merged['PredIsAttack'] = merged.apply(_pred_is_attack_combined, axis=1)

    merged.drop(columns=['_pred_by_prob_bool', '_pred_by_label_bool'], inplace=True, errors='ignore')

    logger.info(
        "PredictionLabel_resolved and PredIsAttack computed. Using prob_threshold=%.2f, inconsistency=%.3f",
        PROB_THRESHOLD, inconsistency_rate)

    # diagnostics
    try:
        dbg_head = merged[['WindowFeaturesID','WindowStart','Label','PredictionLabel','PredictionProb','PredictionProbPredicted','PredictionProbAttack']].head(200)
        _write_csv_with_fallback(dbg_head, os.path.join(OUT_DIR, f"merged_head_{TS}.csv"))
        vl = {}
        try:
            vl['label_counts'] = merged['Label'].fillna('__none__').value_counts().to_dict()
        except Exception:
            vl['label_counts'] = {}
        try:
            vl['pred_counts'] = merged['PredictionLabel'].fillna('__none__').value_counts().to_dict()
        except Exception:
            vl['pred_counts'] = {}
        _write_json_with_fallback(vl, os.path.join(OUT_DIR, f"merged_label_stats_{TS}.json"))
        logger.info("Saved merged diagnostic head and label stats to %s", OUT_DIR)
    except Exception:
        logger.debug("Diagnostic dump failed", exc_info=True)

    if 'PredictionLabel' in merged.columns and merged['PredictionLabel'].isna().all():
        logger.warning("All PredictionLabel values are missing after normalization (merged). Check that Predictions.PredictionLabel is populated and its type (string/numeric).")

    return merged

# ---------------- sliding windows ----------------
def sliding_window_metrics(merged_df, window_size_seconds=300, step_seconds=60):
    if merged_df is None or merged_df.empty:
        return pd.DataFrame()

    df = merged_df.copy()

    if 'WindowStart' in df.columns:
        try:
            df['WindowStart'] = _safe_series_to_datetime(df['WindowStart'])
        except Exception:
            logger.exception("Failed to parse WindowStart into datetimes; filling with NaT")
            df['WindowStart'] = pd.Series([pd.NaT] * len(df))

    if 'Ts' in df.columns:
        try:
            df['Ts'] = _safe_series_to_datetime(df['Ts'])
        except Exception:
            logger.exception("Failed to parse Ts into datetimes; filling with NaT")
            df['Ts'] = pd.Series([pd.NaT] * len(df))

    try:
        logger.info("Sliding-window diagnostics: merged rows=%d, unique_wfids=%d",
                    len(df), int(df['WindowFeaturesID'].nunique()) if 'WindowFeaturesID' in df.columns else 0)
    except Exception:
        logger.debug("Sliding-window diagnostics: unable to compute unique_wfids")

    ws_present = ('WindowStart' in df.columns) and _series_has_any_non_na(df['WindowStart'])
    ts_present = ('Ts' in df.columns) and _series_has_any_non_na(df['Ts'])

    ws_min = ws_max = ts_min = ts_max = None
    if ws_present:
        try:
            ws_min = df.loc[df['WindowStart'].notna(), 'WindowStart'].min()
            ws_max = df.loc[df['WindowStart'].notna(), 'WindowStart'].max()
        except Exception:
            ws_min = ws_max = None
    if ts_present:
        try:
            ts_min = df.loc[df['Ts'].notna(), 'Ts'].min()
            ts_max = df.loc[df['Ts'].notna(), 'Ts'].max()
        except Exception:
            ts_min = ts_max = None

    def _span(a, b):
        try:
            return (b - a)
        except Exception:
            return pd.Timedelta(0)

    use_col = None
    start = None
    end = None

    if ws_present and ws_min is not None and ws_max is not None and _span(ws_min, ws_max) >= pd.Timedelta(seconds=window_size_seconds):
        use_col = 'WindowStart'; start, end = ws_min, ws_max
        logger.info("Building sliding windows using WindowStart range: %s .. %s", start, end)
    elif ts_present and ts_min is not None and ts_max is not None and _span(ts_min, ts_max) >= pd.Timedelta(seconds=window_size_seconds):
        use_col = 'Ts'; start, end = ts_min, ts_max
        logger.info("Building sliding windows using Predictions Ts range: %s .. %s", start, end)
    else:
        cand_starts = [t for t in (ws_min, ts_min) if t is not None]
        cand_ends = [t for t in (ws_max, ts_max) if t is not None]
        if cand_starts and cand_ends:
            start, end = min(cand_starts), max(cand_ends)
            use_col = 'WindowStart' if ws_present else 'Ts'
            logger.info("Using union of time ranges: %s .. %s (axis=%s)", start, end, use_col)
        else:
            logger.warning("No valid time column available for sliding windows (WindowStart and Ts missing or all NaT).")
            return pd.DataFrame()

    if _span(start, end) < pd.Timedelta(seconds=window_size_seconds):
        end = start + pd.Timedelta(seconds=window_size_seconds)
        logger.warning("Time span smaller than window_size; expanded end to %s", end)

    max_span = pd.Timedelta(days=30)
    if (end - start) > max_span:
        logger.warning("Span > 30 days; trimming to most recent 30 days")
        start = end - max_span

    rows = []
    cur = start
    from sklearn.metrics import precision_score, recall_score, f1_score

    while cur <= end:
        wnd_end = cur + pd.Timedelta(seconds=window_size_seconds)
        mask_time = (df[use_col].notna()) & (df[use_col] >= cur) & (df[use_col] < wnd_end)
        sub = df.loc[mask_time]

        p_mc = r_mc = f_mc = None
        p_bin = r_bin = f_bin = None

        if len(sub) > 0:
            y_true_mc = sub['Label'].fillna('').astype(str).str.strip().str.lower().replace({'': None, 'nan': None}).fillna('__missing__')
            y_pred_mc = sub['PredictionLabel_resolved'].fillna('').astype(str).str.strip().str.lower().replace({'': None, 'nan': None}).fillna('__missing__')

            valid_mask_mc = ~((y_true_mc == '__missing__') & (y_pred_mc == '__missing__'))
            y_true_v_mc = y_true_mc[valid_mask_mc].values
            y_pred_v_mc = y_pred_mc[valid_mask_mc].values

            y_true_bin = sub['Label_norm'].apply(lambda x: 'attack' if (x is not None and x != 'benign') else 'benign')
            y_pred_bin = sub['PredIsAttack'].apply(lambda x: 'attack' if x is True else ('benign' if x is False else '__missing__'))

            valid_mask_bin = (y_pred_bin != '__missing__')
            y_true_v_bin = y_true_bin[valid_mask_bin].values
            y_pred_v_bin = y_pred_bin[valid_mask_bin].values

            if len(y_true_v_mc) > 0:
                try:
                    p_mc = precision_score(y_true_v_mc, y_pred_v_mc, average='macro', zero_division=0)
                    r_mc = recall_score(y_true_v_mc, y_pred_v_mc, average='macro', zero_division=0)
                    f_mc = f1_score(y_true_v_mc, y_pred_v_mc, average='macro', zero_division=0)
                except Exception as e:
                    logger.warning("Multiclass metric failure: %s", e)
                    p_mc = r_mc = f_mc = None

            if len(y_true_v_bin) > 0:
                try:
                    p_bin = precision_score(y_true_v_bin, y_pred_v_bin, average='binary', pos_label='attack', zero_division=0)
                    r_bin = recall_score(y_true_v_bin, y_pred_v_bin, average='binary', pos_label='attack', zero_division=0)
                    f_bin = f1_score(y_true_v_bin, y_pred_v_bin, average='binary', pos_label='attack', zero_division=0)
                except Exception as e:
                    logger.warning("Binary metric failure: %s", e)
                    p_bin = r_bin = f_bin = None

        rows.append({
            'window_start': cur,
            'window_end': wnd_end,
            'n': int(len(sub)),
            'precision_macro': float(p_mc) if p_mc is not None else None,
            'recall_macro': float(r_mc) if r_mc is not None else None,
            'f1_macro': float(f_mc) if f_mc is not None else None,
            'precision_binary_attack': float(p_bin) if p_bin is not None else None,
            'recall_binary_attack': float(r_bin) if r_bin is not None else None,
            'f1_binary_attack': float(f_bin) if f_bin is not None else None,
        })
        cur = cur + pd.Timedelta(seconds=step_seconds)

    df_rows = pd.DataFrame(rows)
    logger.info("Built %d sliding windows (axis=%s)", len(df_rows), use_col)
    return df_rows

def parse_maybe_datetime(x):
    if x is None:
        return None
    if isinstance(x, datetime):
        return x
    if isinstance(x, pd.Timestamp):
        try:
            return x.to_pydatetime()
        except Exception:
            try:
                return datetime.utcfromtimestamp(x.astype('O')/1.0)
            except Exception:
                return None
    if isinstance(x, (int, float, np.integer, np.floating)):
        try:
            vx = float(x)
        except Exception:
            return None
        if vx > 1e12:
            vx = vx / 1000.0
        try:
            dt = datetime.utcfromtimestamp(vx)
            if dt.year < 1970 or dt.year > 2100:
                return None
            return dt
        except Exception:
            return None
    if isinstance(x, str):
        s = x.strip()
        if s == "":
            return None
        try:
            return datetime.fromisoformat(s)
        except Exception:
            pass
        try:
            return dateutil_parse(s)
        except Exception:
            try:
                v = float(s)
                return parse_maybe_datetime(v)
            except Exception:
                return None
    return None

# -------------------- time-to-detect (episodes) --------------------
def compute_time_to_detect_from_wf(df_wf, predictions_df=None, max_gap_seconds=120, max_allowed_ttd_seconds=30*24*3600):
    """
    Robust TTD: df_wf contains ['WindowFeaturesID','WindowStart','WindowEnd','Label'].
    predictions_df may contain many shapes — мы нормализуем его и используем PredictionProb_attack / PredIsAttack.
    """
    out = []
    if df_wf is None or len(df_wf) == 0:
        return out
    df = df_wf.copy()
    df['WindowStart_dt'] = [parse_maybe_datetime(x) for x in df['WindowStart']]
    if 'WindowEnd' in df.columns:
        df['WindowEnd_dt'] = [parse_maybe_datetime(x) for x in df['WindowEnd']]
    else:
        df['WindowEnd_dt'] = pd.NaT
    df = df[df['WindowStart_dt'].notna()].sort_values('WindowStart_dt').reset_index(drop=True)
    if df.empty:
        return out
    def is_attack_label(l):
        if l is None:
            return False
        try:
            s = str(l).strip().lower()
            if s in ("", "benign", "normal", "ok"):
                return False
            return True
        except Exception:
            return False
    attack_mask = [is_attack_label(x) for x in df['Label']]
    attack_mask = pd.Series(attack_mask).fillna(False).astype(bool)
    # ----- Normalize predictions_df if passed -----
    preds_norm = None
    if predictions_df is not None and len(predictions_df) > 0:
        try:
            # If DataFrame-like, copy. If not, try to construct DataFrame.
            if not isinstance(predictions_df, pd.DataFrame):
                preds_norm = pd.DataFrame(predictions_df)
            else:
                preds_norm = predictions_df.copy()
            # If there are duplicated column names pandas warns; keep first occurrence for each logical name.
            if preds_norm.columns.duplicated().any():
                logger.warning("Predictions DataFrame has duplicated column names: %s. Keeping first occurrences.",
                               list(preds_norm.columns[preds_norm.columns.duplicated()]))
                # keep first occurrence of each column name
                seen = set()
                cols_to_keep = []
                for c in preds_norm.columns:
                    if c not in seen:
                        cols_to_keep.append(c)
                        seen.add(c)
                preds_norm = preds_norm.loc[:, cols_to_keep]
            # standardize column names to known set (case-insensitive)
            col_map = {}
            for c in preds_norm.columns:
                lc = c.strip().lower()
                if lc in ('predictionsid', 'predictions_id'):
                    col_map[c] = 'PredictionsID'
                elif lc in ('windowfeaturesid', 'window_features_id', 'wf_id', 'wf'):
                    col_map[c] = 'WindowFeaturesID'
                elif lc in ('ts', 'timestamp', 'time', 'ts_parsed'):
                    col_map[c] = 'Ts'
                elif lc in ('predictionlabel', 'pred_label', 'pred'):
                    col_map[c] = 'PredictionLabel'
                elif lc in ('predictionprob', 'probability', 'score'):
                    col_map[c] = 'PredictionProb'
                elif lc in ('predictionprobpredicted','predictionprobpredicted','predictedprob'):
                    col_map[c] = 'PredictionProbPredicted'
                elif lc in ('predictionprobatack','predictionprob_attack','probattack'):
                    col_map[c] = 'PredictionProbAttack'
                elif lc in ('predictionprobajson','predictionproba_json','predictionprobajson','predictionproba'):
                    col_map[c] = 'PredictionProbaJson'
                elif lc in ('predisattack','pred_is_attack','pred_isattack'):
                    col_map[c] = 'PredIsAttack'
                elif lc in ('predictionlabel_resolved','predictionlabelresolved'):
                    col_map[c] = 'PredictionLabel_resolved'
                elif lc in ('latency_ms','latency'):
                    col_map[c] = 'Latency_ms'
                else:
                    # leave other columns as-is
                    pass
            if col_map:
                preds_norm = preds_norm.rename(columns=col_map)
                # --- NEW: coalesce duplicate column names (if any) into single columns ---
                # reason: pandas can keep multiple identical column names -> preds_norm['Name'] may return DataFrame
            if preds_norm.columns.duplicated().any():
                logger.warning(
                    "Duplicate column names detected in predictions_df after renaming; coalescing duplicates (first non-null per row)."
                )
                # Build new dataframe with unique columns. For duplicated names, take first non-null per row (bfill across columns).
                new_cols = {}
                for name in pd.unique(preds_norm.columns):
                    sel = preds_norm.loc[:, name]
                    if isinstance(sel, pd.DataFrame):
                        coalesced = sel.bfill(axis=1).iloc[:, 0]
                    else:
                        coalesced = sel
                    coalesced.index = preds_norm.index
                    new_cols[name] = coalesced
                preds_norm = pd.DataFrame(new_cols, index=preds_norm.index)
            # Ensure WindowFeaturesID integer
            if 'WindowFeaturesID' in preds_norm.columns:
                preds_norm['WindowFeaturesID'] = pd.to_numeric(preds_norm['WindowFeaturesID'], errors='coerce').astype('Int64')
                preds_norm = preds_norm[~preds_norm['WindowFeaturesID'].isna()].copy()
                preds_norm['WindowFeaturesID'] = preds_norm['WindowFeaturesID'].astype(int)
            # Parse Ts robustly into Ts_dt (element-wise)
            if 'Ts' in preds_norm.columns:
                try:
                    preds_norm['Ts_dt'] = preds_norm['Ts'].apply(lambda x: parse_maybe_datetime(x))
                except Exception:
                    preds_norm['Ts_dt'] = pd.Series([parse_maybe_datetime(x) for x in list(preds_norm['Ts'].values)],
                                                    index=preds_norm.index)
            else:
                preds_norm['Ts_dt'] = pd.NaT
            # Normalize existing probability columns naming: ensure a canonical PredictionProb_attack exists
            if 'PredictionProb_attack' not in preds_norm.columns:
                # try to pull from camelCase if present
                if 'PredictionProbAttack' in preds_norm.columns:
                    try:
                        preds_norm['PredictionProb_attack'] = pd.to_numeric(preds_norm['PredictionProbAttack'], errors='coerce')
                    except Exception:
                        preds_norm['PredictionProb_attack'] = preds_norm['PredictionProbAttack']
                else:
                    preds_norm['PredictionProb_attack'] = pd.Series([pd.NA] * len(preds_norm))
            # Compute PredictionProb_attack column if values still missing
            def _row_prob_attack(row):
                # 1) explicit column variants
                try:
                    v = None
                    if 'PredictionProbAttack' in row and row.get('PredictionProbAttack') not in (None, pd.NA, ''):
                        v = float(row.get('PredictionProbAttack')); return max(0.0, min(1.0, v))
                except Exception:
                    pass
                try:
                    if 'PredictionProb_attack' in row and row.get('PredictionProb_attack') not in (None, pd.NA, ''):
                        v = float(row.get('PredictionProb_attack')); return max(0.0, min(1.0, v))
                except Exception:
                    pass
                # 2) proba json
                try:
                    if 'PredictionProbaJson' in row and row.get('PredictionProbaJson') not in (None, '', 'NULL'):
                        pj = row.get('PredictionProbaJson')
                        pdict = pj if isinstance(pj, dict) else json.loads(pj)
                        p_benign = None
                        for kk, vv in pdict.items():
                            if str(kk).strip().lower() == 'benign':
                                try:
                                    p_benign = float(vv); break
                                except Exception:
                                    p_benign = None
                        if p_benign is not None:
                            return max(0.0, min(1.0, 1.0 - p_benign))
                        s = 0.0
                        for kk, vv in pdict.items():
                            if str(kk).strip().lower() != 'benign':
                                try:
                                    s += float(vv)
                                except Exception:
                                    pass
                        return max(0.0, min(1.0, s))
                except Exception:
                    pass
                # 3) PredictionProbPredicted + textual context
                try:
                    if 'PredictionProbPredicted' in row and row.get('PredictionProbPredicted') not in (None, pd.NA):
                        pp = float(row.get('PredictionProbPredicted'))
                        txt = row.get('PredictionLabel_resolved') if 'PredictionLabel_resolved' in row else row.get('PredictionLabel', None)
                        if txt is not None and str(txt).strip().lower() == 'benign':
                            return max(0.0, min(1.0, 1.0 - pp))
                        else:
                            return max(0.0, min(1.0, pp))
                except Exception:
                    pass
                # 4) fallback to raw PredictionProb (note: orientation may be ambiguous; keep as-is)
                try:
                    if 'PredictionProb' in row and row.get('PredictionProb') not in (None, pd.NA):
                        return float(row.get('PredictionProb'))
                except Exception:
                    pass
                return pd.NA
            # apply element-wise safe fill only where Na
            if preds_norm['PredictionProb_attack'].isna().any():
                preds_norm['PredictionProb_attack'] = preds_norm.apply(lambda r: r['PredictionProb_attack'] if not pd.isna(r['PredictionProb_attack']) else _row_prob_attack(r), axis=1)
            # Also compute a boolean PredIsAttack if missing (use canonical PredictionProb_attack)
            if 'PredIsAttack' not in preds_norm.columns:
                def _compute_pred_is_attack(r):
                    try:
                        v = r.get('PredictionProb_attack', None)
                        if v is not None and not pd.isna(v):
                            return float(v) >= PROB_THRESHOLD
                    except Exception:
                        pass
                    # fallback to textual resolved label if present
                    try:
                        rl = r.get('PredictionLabel_resolved') if 'PredictionLabel_resolved' in r else r.get('PredictionLabel', None)
                        if rl is not None:
                            s = str(rl).strip().lower()
                            if s in ('', 'benign', 'normal', 'ok'):
                                return False
                            return True
                    except Exception:
                        pass
                    return pd.NA
                preds_norm['PredIsAttack'] = preds_norm.apply(_compute_pred_is_attack, axis=1)
            else:
                # ensure PredIsAttack is boolean or pd.NA
                try:
                    def to_bool_or_na(x):
                        if pd.isna(x): return pd.NA
                        s = str(x).strip().lower()
                        if s in ('1', 'true', 't', 'yes', 'y', 'attack'):
                            return True
                        if s in ('0', 'false', 'f', 'no', 'n', 'benign', 'normal', 'ok'):
                            return False
                        # попытка числовой интерпретации
                        try:
                            xf = float(x)
                            return bool(xf)
                        except Exception:
                            return pd.NA

                    preds_norm['PredIsAttack'] = preds_norm.get('PredIsAttack', pd.Series([pd.NA] * len(preds_norm),
                                                                                          index=preds_norm.index)).apply(
                        to_bool_or_na)
                except Exception:
                    pass
        except Exception:
            logger.exception("Failed to normalize predictions_df — proceeding with original predictions_df where possible")
            preds_norm = predictions_df if isinstance(predictions_df, pd.DataFrame) else pd.DataFrame(predictions_df)
    # ----- end normalize -----
    # --- build fast lookup by WindowFeaturesID for predictions (one-time) ---
    from collections import defaultdict
    preds_by_wfid = {}
    preds_global_time_index = pd.DataFrame()
    try:
        if preds_norm is not None and len(preds_norm) > 0:
            # ensure WindowFeaturesID normalized to int where possible
            if 'WindowFeaturesID' in preds_norm.columns:
                try:
                    preds_norm['WindowFeaturesID'] = pd.to_numeric(preds_norm['WindowFeaturesID'], errors='coerce').astype('Int64')
                    preds_norm = preds_norm[~preds_norm['WindowFeaturesID'].isna()].copy()
                    preds_norm['WindowFeaturesID'] = preds_norm['WindowFeaturesID'].astype(int)
                except Exception:
                    logger.debug("Failed to coerce preds_norm.WindowFeaturesID to int; continuing with original values")
            # ensure Ts_dt column exists and is parsed
            if 'Ts_dt' not in preds_norm.columns:
                try:
                    preds_norm['Ts_dt'] = preds_norm['Ts'].apply(lambda x: parse_maybe_datetime(x))
                except Exception:
                    preds_norm['Ts_dt'] = [parse_maybe_datetime(x) for x in preds_norm.get('Ts', pd.Series(dtype='object'))]
            # group by WfID
            try:
                if 'WindowFeaturesID' in preds_norm.columns:
                    grouped = preds_norm.groupby('WindowFeaturesID')
                    for wfid, grp in grouped:
                        g = grp.sort_values('Ts_dt', na_position='last').reset_index(drop=True)
                        preds_by_wfid[int(wfid)] = g
                # keep a global time-indexed df as fallback for time-based matching
                preds_global_time_index = preds_norm.sort_values('Ts_dt', na_position='last').reset_index(drop=True)
                logger.info("Built preds_by_wfid for %d WFIDs and global preds rows=%d", len(preds_by_wfid), len(preds_global_time_index))
            except Exception:
                logger.exception("Failed to build preds_by_wfid; continuing with preds_norm as global fallback")
                preds_by_wfid = {}
                preds_global_time_index = preds_norm.copy()
        else:
            preds_by_wfid = {}
            preds_global_time_index = pd.DataFrame()
    except Exception:
        logger.exception("Unexpected error while building preds lookup")
        preds_by_wfid = {}
        preds_global_time_index = pd.DataFrame()
    ep_id = 0
    i = 0
    n = len(df)
    # detection threshold (can lower for debugging)
    PROB_DETECT_THRESHOLD = 0.05
    while i < n:
        if not attack_mask.iloc[i]:
            i += 1
            continue
        start_idx = i
        start_ts = df.at[i, 'WindowStart_dt']
        last_ts = start_ts
        j = i + 1
        while j < n:
            if not attack_mask.iloc[j]:
                break
            curr_ts = df.at[j, 'WindowStart_dt']
            gap = (curr_ts - last_ts).total_seconds() if (curr_ts is not None and last_ts is not None) else 0
            if gap > max_gap_seconds:
                break
            last_ts = curr_ts
            j += 1
        ep_rows = df.iloc[start_idx:j]
        wf_start_id = int(ep_rows['WindowFeaturesID'].iloc[0])
        wf_end_id = int(ep_rows['WindowFeaturesID'].iloc[-1])
        ep_start_ts = ep_rows['WindowStart_dt'].iloc[0]
        ep_end_ts = ep_rows['WindowEnd_dt'].iloc[-1] if ep_rows['WindowEnd_dt'].notna().any() else ep_rows['WindowStart_dt'].iloc[-1]
        detection_ts = None
        detected = False
        # --- robust retrieval of predictions for this episode (using prebuilt index) ---
        try:
            wfids_list = []
            try:
                wfids_list = [int(x) for x in ep_rows['WindowFeaturesID'].astype(int).unique().tolist()]
            except Exception:
                # fallback: try raw unique
                try:
                    wfids_list = list(pd.unique(ep_rows['WindowFeaturesID']))
                except Exception:
                    wfids_list = []
            logger.debug("Episode wf range ids sample: %s", wfids_list[:6])
            preds_ep_parts = []
            for w in wfids_list:
                ppart = preds_by_wfid.get(int(w))
                if ppart is not None and not ppart.empty:
                    preds_ep_parts.append(ppart)
            if preds_ep_parts:
                preds_ep = pd.concat(preds_ep_parts, ignore_index=True, sort=False)
            else:
                preds_ep = pd.DataFrame()
            # If still empty, try matching by timestamp inside episode window (small margin)
            if preds_ep.empty and not preds_global_time_index.empty and ep_start_ts is not None and ep_end_ts is not None:
                try:
                    margin = pd.Timedelta(seconds=5)
                    tmask = (preds_global_time_index['Ts_dt'].notna()) & \
                            (preds_global_time_index['Ts_dt'] >= (ep_start_ts - margin)) & \
                            (preds_global_time_index['Ts_dt'] <= (ep_end_ts + margin))
                    preds_ep = preds_global_time_index.loc[tmask].copy()
                    logger.debug("Matched %d preds by time for wfids %s (margin=%s)", len(preds_ep), wfids_list[:6], margin)
                except Exception:
                    preds_ep = pd.DataFrame()
            # LAST RESORT: DB fetch, but only if wfids_list non-empty and we didn't get preds from other sources
            if preds_ep.empty and wfids_list:
                try:
                    wfids_sql = ",".join(str(int(x)) for x in wfids_list)
                    sql = ("SELECT PredictionsID, WindowFeaturesID, Ts, PredictionLabel, PredictionProb, "
                           "PredictionProbPredicted, PredictionProbAttack, PredictionProbaJson, Latency_ms "
                           f"FROM Predictions WHERE WindowFeaturesID IN ({wfids_sql}) ORDER BY Ts ASC")
                    rows = safe_read(sql)
                    if rows:
                        tmp = pd.DataFrame(rows) if isinstance(rows[0], dict) else pd.DataFrame(rows, columns=["PredictionsID","WindowFeaturesID","Ts","PredictionLabel","PredictionProb","PredictionProbPredicted","PredictionProbAttack","PredictionProbaJson","Latency_ms"])
                        try:
                            tmp['Ts_dt'] = tmp['Ts'].apply(lambda x: parse_maybe_datetime(x))
                        except Exception:
                            tmp['Ts_dt'] = [parse_maybe_datetime(x) for x in tmp['Ts'].values]
                        preds_ep = tmp
                        logger.info("DB fallback: fetched %d preds for wfids %s", len(tmp), wfids_list[:6])
                    else:
                        logger.debug("DB fallback returned no rows for wfids %s", wfids_list[:6])
                except Exception as e:
                    logger.exception("DB fallback fetch failed for wfids %s: %s", wfids_list[:6], e)
            # finally ensure sorted by Ts_dt
            if not preds_ep.empty and 'Ts_dt' in preds_ep.columns:
                preds_ep = preds_ep.sort_values('Ts_dt', na_position='last').reset_index(drop=True)
        except Exception:
            logger.exception("Failed to retrieve preds_ep for episode starting wf %s..%s", wf_start_id, wf_end_id)
            preds_ep = pd.DataFrame()
        # diagnostics: log sample heads so we can see why nothing matched
        try:
            if preds_ep.empty:
                logger.debug(
                    "No predictions found for episode wf_start_id=%s..%s (rows in preds_norm=%d). Sample preds_norm head: %s",
                    wf_start_id, wf_end_id, len(preds_norm),
                    preds_norm.head(5).to_dict(orient='records') if len(preds_norm) > 0 else "[]")
            else:
                logger.debug("Predictions for ep wf_start=%s: %s", wf_start_id,
                             preds_ep.head(5).to_dict(orient='records'))
        except Exception:
            pass
        # ensure Ts_dt exists and is sorted (for whatever source we used)
        if not preds_ep.empty:
            if 'Ts_dt' not in preds_ep.columns:
                try:
                    preds_ep['Ts_dt'] = preds_ep['Ts'].apply(lambda x: parse_maybe_datetime(x))
                except Exception:
                    preds_ep['Ts_dt'] = pd.Series([parse_maybe_datetime(x) for x in
                                                   list(preds_ep.get('Ts', pd.Series(dtype='object')).values)],
                                                  index=preds_ep.index)
            preds_ep = preds_ep.sort_values('Ts_dt', na_position='last').reset_index(drop=True)
            # iterate rows in chronological order and decide detection
            for _, prow in preds_ep.iterrows():
                # prefer explicit boolean flag
                try:
                    p_is_attack = prow.get('PredIsAttack', None)
                    if p_is_attack is not None and p_is_attack not in (pd.NA, ''):
                        if bool(p_is_attack):
                            pred_wfid = prow.get('WindowFeaturesID', None)
                            try:
                                pred_wfid = prow.get('WindowFeaturesID', None)
                                pred_ts = prow.get('Ts_dt', None)

                                # use prediction time if present, otherwise fall back to episode start
                                if pred_ts is not None and not pd.isna(pred_ts):
                                    detection_ts = parse_maybe_datetime(pred_ts)
                                else:
                                    # if prediction belongs to same WF and we don't have a Ts, assume detection no earlier than episode start
                                    detection_ts = ep_start_ts

                                # ensure detection_ts is at least episode start
                                if detection_ts is not None:
                                    detection_ts = parse_maybe_datetime(detection_ts)
                                    if detection_ts < ep_start_ts:
                                        detection_ts = ep_start_ts

                                if detection_ts is not None:
                                    detected = True
                                    logger.debug("Detected (improved timestamp logic) for ep starting wf %s at %s",
                                                 wf_start_id, detection_ts)
                                    break
                            except Exception:
                                pass
                                logger.debug("Detected by PredIsAttack for ep starting wf %s at %s", wf_start_id,
                                             detection_ts)
                                break
                            continue
                except Exception:
                    pass
                # fallback: resolved textual label
                try:
                    txt_res = prow.get(
                        'PredictionLabel_resolved') if 'PredictionLabel_resolved' in prow else prow.get(
                        'PredictionLabel', None)
                    if txt_res is not None and is_attack_label(txt_res):
                        pred_wfid = prow.get('WindowFeaturesID', None)
                        if pred_wfid is not None and int(pred_wfid) in wfids_list:
                            detection_ts = ep_start_ts
                        else:
                            detection_ts = prow.get('Ts_dt')
                        detection_ts = parse_maybe_datetime(detection_ts) if detection_ts is not None else None
                        if detection_ts is not None:
                            if detection_ts < ep_start_ts:
                                detection_ts = ep_start_ts
                            detected = True
                            logger.debug("Detected by textual label for ep starting wf %s at %s (label=%s)",
                                         wf_start_id, detection_ts, txt_res)
                            break
                except Exception:
                    pass
                # finally: probability-based detection
                prob_attack_val = None
                try:
                    if 'PredictionProb_attack' in prow and prow.get('PredictionProb_attack') not in (None, pd.NA):
                        prob_attack_val = float(prow.get('PredictionProb_attack'))
                    elif 'PredictionProbAttack' in prow and prow.get('PredictionProbAttack') not in (None, pd.NA):
                        prob_attack_val = float(prow.get('PredictionProbAttack'))
                except Exception:
                    prob_attack_val = None
                try:
                    if prob_attack_val is not None and (not pd.isna(prob_attack_val)) and float(
                            prob_attack_val) >= float(PROB_DETECT_THRESHOLD):
                        pred_wfid = prow.get('WindowFeaturesID', None)
                        if pred_wfid is not None and int(pred_wfid) in wfids_list:
                            detection_ts = ep_start_ts
                        else:
                            detection_ts = prow.get('Ts_dt')
                        detection_ts = parse_maybe_datetime(detection_ts) if detection_ts is not None else None
                        if detection_ts is not None:
                            if detection_ts < ep_start_ts:
                                detection_ts = ep_start_ts
                            detected = True
                            logger.debug("Detected by prob for ep starting wf %s at %s (prob=%s thr=%s)",
                                         wf_start_id, detection_ts, prob_attack_val, PROB_DETECT_THRESHOLD)
                            break
                except Exception:
                    pass
        # compute TTD if detected
        ttd = None
        if detected and detection_ts is not None:
            try:
                # Приводим к pandas.Timestamp, чтобы корректно работать с tz-aware / naive / numpy datetimes
                pd_det = pd.Timestamp(detection_ts)
                pd_start = pd.Timestamp(ep_start_ts)
                delta = (pd_det - pd_start)
                ttd_val = float(delta.total_seconds())
                # проверяем конечность и допустимый диапазон
                if np.isfinite(ttd_val) and 0 <= ttd_val <= float(max_allowed_ttd_seconds):
                    ttd = ttd_val
                else:
                    logger.debug("TTD out of allowed range for wf_start %s: %s (allowed 0..%s)", wf_start_id, ttd_val,
                                 max_allowed_ttd_seconds)
                    # Сохраняем факт детекции, но помечаем как "слишком поздно"
                    ttd = ttd_val if np.isfinite(ttd_val) else None
                    detected = True
                    detection_too_late = True
            except Exception:
                logger.exception("Failed to compute TTD for wf_start %s — marking as undetected", wf_start_id)
                detected = False
                ttd = None
        if detected and ttd is None:
            logger.warning("Episode wf_start=%s detected but time_to_detect_sec is None (detection_ts=%s, start_ts=%s)",
                           wf_start_id, detection_ts, ep_start_ts)
        out.append({
            'ep_id': ep_id,
            'wf_start_id': int(wf_start_id),
            'wf_end_id': int(wf_end_id),
            'start_ts': ep_start_ts,
            'end_ts': ep_end_ts,
            'labels_sample': list(ep_rows['Label'].dropna().astype(str).unique())[:5],
            'detected': bool(detected),
            'detection_ts': detection_ts,
            'time_to_detect_sec': ttd
        })
        ep_id += 1
        i = j
    return out

# ---------------- persist summary ----------------
def persist_summary(key, metrics):
    try:
        safe_execute("""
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
    except Exception:
        pass
    payload = {'ts': TS, 'key': key, 'metrics': metrics}
    try:
        safe_execute("INSERT INTO ModelVersions (ModelVersion, CreatedAt, Description, ConfigJson) VALUES (?, GETDATE(), ?, ?)",
                     (f"{key}_{TS}", f"{key} summary {TS}", json.dumps(payload, ensure_ascii=False)))
        logger.info("Persisted summary metrics as ModelVersions %s_%s", key, TS)
    except Exception:
        logger.exception("Failed to persist summary metrics")

# ---------------- orchestration ----------------
def analyze(run_stream_first=False, stream_args=None, force_start_wfid=None, use_windowfeatures_only=False):
    if run_stream_first and stream_from_sql is not None:
        try:
            stream_from_sql(**(stream_args or {}))
            logger.info("stream_from_sql returned.")
            time.sleep(2)
        except Exception:
            logger.exception("stream_from_sql failed")

    if use_windowfeatures_only:
        try:
            wf_rows = safe_read("SELECT WindowFeaturesID, WindowStart, WindowEnd, Label FROM WindowFeaturesExtended ORDER BY WindowStart ASC")
            if wf_rows:
                merged = pd.DataFrame(wf_rows) if isinstance(wf_rows[0], dict) else pd.DataFrame(wf_rows, columns=["WindowFeaturesID","WindowStart","WindowEnd","Label"])
                merged['Ts'] = [parse_maybe_epoch(x) for x in merged['WindowStart']]
            else:
                merged = pd.DataFrame()
        except Exception:
            logger.exception("Failed to fetch WindowFeaturesExtended in use-windowfeatures-only mode")
            merged = pd.DataFrame()
    else:
        try:
            merged = load_predictions_and_windows(max_history_days=30)
            if merged.empty:
                logger.error("No merged data (Predictions+WindowFeatures). If you want to analyze WindowFeatures only, use --use-windowfeatures-only.")
                return
            if force_start_wfid is not None:
                try:
                    merged['WindowFeaturesID'] = pd.to_numeric(merged['WindowFeaturesID'], errors='coerce').astype('Int64')
                    merged = merged[merged['WindowFeaturesID'] >= int(force_start_wfid)].copy()
                    logger.info("Filtered merged by WindowFeaturesID >= %s -> %d rows", force_start_wfid, len(merged))
                except Exception as e:
                    logger.warning("Failed to apply force_start_wfid filter on merged: %s", e)
        except Exception:
            logger.exception("load_predictions_and_windows failed")
            return

    if merged.empty:
        logger.error("No data to analyze (merged is empty).")
        return
    try:
        ts_min = pd.to_datetime(merged['Ts'], errors='coerce').min() if 'Ts' in merged.columns else None
        ts_max = pd.to_datetime(merged['Ts'], errors='coerce').max() if 'Ts' in merged.columns else None
        ws_min = pd.to_datetime(merged['WindowStart'],
                                errors='coerce').min() if 'WindowStart' in merged.columns else None
        ws_max = pd.to_datetime(merged['WindowStart'],
                                errors='coerce').max() if 'WindowStart' in merged.columns else None
        logger.info("Merged diagnostic: rows=%d, wf_min=%s wf_max=%s, ts_min=%s ts_max=%s",
                    len(merged),
                    merged['WindowFeaturesID'].min() if 'WindowFeaturesID' in merged.columns else None,
                    merged['WindowFeaturesID'].max() if 'WindowFeaturesID' in merged.columns else None,
                    ts_min, ts_max)
    except Exception:
        logger.debug("Merged diagnostic log failed")

    sw = sliding_window_metrics(merged, window_size_seconds=300, step_seconds=60)
    try:
        _write_csv_with_fallback(sw, os.path.join(OUT_DIR, "exp_results.csv"))
    except Exception:
        logger.exception("Failed save sliding-window CSV")

    try:
        if use_windowfeatures_only:
            df_wf = pd.DataFrame(merged[['WindowFeaturesID','WindowStart','WindowEnd','Label']].copy())
            episodes = compute_time_to_detect_from_wf(df_wf, predictions_df=None, max_gap_seconds=120)
        else:
            try:
                wf_rows = safe_read("SELECT WindowFeaturesID, WindowStart, WindowEnd, Label FROM WindowFeaturesExtended ORDER BY WindowStart ASC")
                if wf_rows:
                    df_wf = pd.DataFrame(wf_rows) if isinstance(wf_rows[0], dict) else pd.DataFrame(wf_rows, columns=["WindowFeaturesID","WindowStart","WindowEnd","Label"])
                else:
                    df_wf = pd.DataFrame()
            except Exception:
                logger.exception("Failed to fetch WindowFeaturesExtended for TTD; will try to derive from merged if possible.")
                df_wf = pd.DataFrame()
                if 'WindowFeaturesID' in merged.columns and 'WindowStart' in merged.columns and 'Label' in merged.columns:
                    df_wf = merged[['WindowFeaturesID','WindowStart','WindowEnd','Label']].drop_duplicates(subset=['WindowFeaturesID']).copy()
                    logger.info("Derived df_wf from merged (len=%d)", len(df_wf))

            preds_df = None
            try:
                # Prefer the canonical attack column name from merged if present
                pred_cols = []
                for c in ['PredictionsID', 'WindowFeaturesID', 'Ts', 'PredictionLabel', 'PredictionProb', 'PredictionProbPredicted', 'PredictionProbAttack', 'PredictionProbaJson', 'Latency_ms', 'PredictionProb_attack', 'PredIsAttack', 'PredictionLabel_resolved']:
                    if c in merged.columns:
                        pred_cols.append(c)
                if pred_cols:
                    preds_df = merged[[c for c in pred_cols if c in merged.columns]].copy()
                if preds_df is not None and 'Ts' in preds_df.columns:
                    preds_df['Ts'] = preds_df['Ts'].where(pd.notnull(preds_df['Ts']), None)
            except Exception:
                logger.exception("Failed to prepare preds_df from merged; continuing with preds_df=None")
                preds_df = None

            episodes = compute_time_to_detect_from_wf(df_wf, predictions_df=preds_df, max_gap_seconds=120)

    except Exception:
        logger.exception("Failed to load WindowFeaturesExtended for TTD")
        episodes = []

    if episodes:
        edf = pd.DataFrame(episodes)
        try:
            _write_csv_with_fallback(edf, os.path.join(OUT_DIR, f"time_to_detect_{TS}.csv"))
        except Exception:
            logger.exception("Failed to save episodes csv")
        logger.info("Saved episodes csv (n=%d)", len(edf))
        try:
            plt.figure(figsize=(max(6, len(edf)*0.6),4))
            vals = [e['time_to_detect_sec'] if e['time_to_detect_sec'] is not None else np.nan for e in episodes]
            x = range(len(vals))
            plt.bar(x, [v if not np.isnan(v) else 0 for v in vals])
            plt.xticks(x, [f"ep{e['ep_id']}" for e in episodes], rotation=45)
            plt.ylabel("TTD sec"); plt.title("Time-to-detect per episode")
            plt.tight_layout();
            png_path = os.path.join(OUT_DIR, f"time_to_detect_{TS}.png")
            try:
                plt.savefig(png_path); plt.close()
            except PermissionError:
                fallback_png = os.path.join(tempfile.gettempdir(), os.path.basename(png_path))
                plt.savefig(fallback_png); plt.close()
                logger.warning("Permission denied writing %s, saved PNG to %s", png_path, fallback_png)
        except Exception:
            logger.exception("Failed to create detection plot")
        detected_count = sum(1 for e in episodes if bool(e.get('detected')))

        # соберём только реально вычисленные TTD (не None), фильтруем NaN/Inf
        ttd_values = []
        for e in episodes:
            v = e.get('time_to_detect_sec')
            if v is None:
                continue
            try:
                fv = float(v)
            except Exception:
                continue
            if np.isfinite(fv):            # отбрасываем NaN и Inf
                ttd_values.append(fv)

        if detected_count > 0 and len(ttd_values) == 0:
            # логируем подозрительную ситуацию — есть детекции, но нет валидных TTD
            logger.warning(
                "Detected episodes: %d but no valid time_to_detect_sec values were recorded. mean_time_to_detect_sec will be set to None.",
                detected_count)

        # безопасный mean — если нет значений или mean не finite -> None
        mean_ttd = None
        if len(ttd_values) > 0:
            # положительные (ненулевые) значения
            ttd_positive = [v for v in ttd_values if v is not None and float(v) > 0.0 and np.isfinite(v)]
            if len(ttd_positive) > 0:
                mean_val = float(np.mean(ttd_positive))
            else:
                # если нет положительных — попробуем среднее по всем допустимым значениям (включая нули)
                valid = [v for v in ttd_values if v is not None and np.isfinite(v)]
                if len(valid) > 0:
                    mean_val = float(np.mean(valid))
                else:
                    mean_val = None
            if mean_val is not None and np.isfinite(mean_val):
                mean_ttd = mean_val
            else:
                mean_ttd = None

        detection_rate = float(detected_count) / len(episodes) if len(episodes) > 0 else 0.0

        stats = {
            'n_episodes': len(episodes),
            'detected_episodes': detected_count,
            'detection_rate': detection_rate,
            'mean_time_to_detect_sec': mean_ttd
        }
    else:
        stats = {'n_episodes': 0, 'detected_episodes': 0, 'detection_rate': 0.0, 'mean_time_to_detect_sec': None}

    summary = {'timestamp': TS, 'sliding_windows_rows': len(sw), 'episodes_count': stats.get('n_episodes'), **stats}
    try:
        _write_json_with_fallback({'timestamp': TS, 'agg': summary}, os.path.join(OUT_DIR, f"summary_{TS}.json"))
    except Exception:
        logger.exception("Failed to save summary JSON")
    logger.info("Saved summary JSON")

    try:
        persist_summary("online_no_drift", summary)
    except Exception:
        logger.exception("persist_summary failed")

# ---------------- CLI ----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stream", action="store_true", help="run streamer first")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--accel", type=float, default=1.0)
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--force-start-wfid", type=int, default=None, help="force analysis start WindowFeaturesID >= N")
    p.add_argument("--use-windowfeatures-only", action="store_true", help="ignore Predictions and analyze only WindowFeaturesExtended")
    args = p.parse_args()
    if args.stream and stream_from_sql:
        stream_from_sql(limit=args.limit, accel=args.accel, realtime=args.realtime)
        logger.info("stream_from_sql returned; waiting 2s for DB writes")
        time.sleep(2)
    analyze(run_stream_first=False, stream_args={'limit':args.limit,'accel':args.accel,'realtime':args.realtime},
            force_start_wfid=args.force_start_wfid, use_windowfeatures_only=args.use_windowfeatures_only)

if __name__ == "__main__":
    main()
