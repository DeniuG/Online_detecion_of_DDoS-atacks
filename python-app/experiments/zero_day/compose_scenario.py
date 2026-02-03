#!/usr/bin/env python3
"""
compose_scenario.py

Генератор сценариев тестовых наборов на основе базового CSV (windows).

Новые возможности/исправления:
 - предотвращение FutureWarning при добавлении float-шумов в int столбцы (промоутинг в float)
 - при сохранении .pkl можно указать --model-pickle или --feature-list:
     * если указано --model-pickle, пытаемся извлечь список feature names из pickle (feature_names / feature_columns / вложенный model.feature_names_in_)
     * если указано --feature-list, читаем из текстового файла одну колонку на строку
 - если ожидаемые фичи заданы, X_test в pickle будет строго соответствовать этому списку (в порядке). Лишние колонки отрезаются, отсутствующие добавляются заполненные нулями.
 - по-прежнему сохраняем 'raw' (полный датафрейм) в payload для отладки.
"""

import argparse
import json
import logging
import os
import pickle
from datetime import datetime
from typing import Optional, List, Dict

import numpy as np
import pandas as pd
import pandas.api.types as ptypes

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("compose_scenario")


def load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Baseline CSV not found: {path}")
    return pd.read_csv(path)


def ensure_out_dir(path: str):
    os.makedirs(path, exist_ok=True)


def pick_columns(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _ensure_scenario_tag_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure 'scenario_tag' exists and contains strings (no NaN)."""
    if 'scenario_tag' not in df.columns:
        df['scenario_tag'] = ''
    else:
        df['scenario_tag'] = df['scenario_tag'].astype(str).fillna('')
    return df


def _append_tag_to_rows(df: pd.DataFrame, idx, tag: str):
    """Append '|tag' to scenario_tag for selected rows (idx can be index array)."""
    if len(idx) == 0:
        return
    df.loc[idx, 'scenario_tag'] = df.loc[idx, 'scenario_tag'].astype(str).fillna('') + '|' + tag.lstrip('|')


def udp_spike_transform(df: pd.DataFrame, increase_pct: float, clip_max: float = 1.0) -> pd.DataFrame:
    df2 = df.copy()
    _ensure_scenario_tag_column(df2)
    factor = 1.0 + float(increase_pct) / 100.0
    udp_cols = [c for c in df2.columns if any(tok in c.lower() for tok in ("udp", "topudp", "top_udp", "udp_ratio", "udppercent"))]
    if not udp_cols:
        candidates = ['TopUdpRatio', 'UdpPacketRatio', 'TopUdpPct']
        udp_cols = [c for c in candidates if c in df2.columns]
    if not udp_cols:
        logger.warning("No UDP-like columns found; nothing will be changed for udp_spike.")
        return df2
    logger.info("Applying UDP spike to columns: %s, factor=%.3f", udp_cols, factor)
    for c in udp_cols:
        try:
            numeric = pd.to_numeric(df2[c], errors='coerce')
            df2[c] = numeric * factor
            try:
                max_val = float(np.nanmax(df2[c].to_numpy()))
            except Exception:
                max_val = None
            if max_val is not None and max_val <= 1.0 * factor * 1.01:
                df2[c] = df2[c].clip(upper=clip_max)
        except Exception:
            logger.debug("Could not transform column %s", c, exc_info=True)
    df2['scenario_tag'] = df2['scenario_tag'].astype(str).fillna('') + '|udp_spike'
    return df2


def short_flows_transform(df: pd.DataFrame, frac: float, flow_count_scale: float = 0.1, pps_scale: float = 2.0) -> pd.DataFrame:
    df2 = df.copy()
    _ensure_scenario_tag_column(df2)
    n = len(df2)
    k = int(np.round(n * float(frac)))
    if k <= 0:
        logger.info("short_flows: frac too small -> nothing to do")
        return df2
    rng = np.random.default_rng()
    idx = rng.choice(df2.index, size=k, replace=False)
    fc_candidates = [c for c in df2.columns if c.lower() in ("flowcount", "flow_count", "flows", "flows_count")]
    pps_candidates = [c for c in df2.columns if c.lower() in ("pps", "packets_per_sec", "packetspersec")]
    logger.info("Applying short_flows to %d rows; flow_cols=%s pps_cols=%s", k, fc_candidates, pps_candidates)
    for c in fc_candidates:
        try:
            vals = pd.to_numeric(df2.loc[idx, c], errors='coerce').fillna(0)
            df2.loc[idx, c] = (vals * flow_count_scale).astype(int)
        except Exception:
            logger.debug("Could not scale flow count column %s", c, exc_info=True)
    for c in pps_candidates:
        try:
            vals = pd.to_numeric(df2.loc[idx, c], errors='coerce').fillna(0.0)
            df2.loc[idx, c] = vals * pps_scale
        except Exception:
            logger.debug("Could not scale pps column %s", c, exc_info=True)
    _append_tag_to_rows(df2, idx, 'short_flows')
    return df2


def spoof_ips_transform(df: pd.DataFrame, frac: float, distinct_spoof_ips: int = 50) -> pd.DataFrame:
    df2 = df.copy()
    _ensure_scenario_tag_column(df2)
    n = len(df2)
    k = int(np.round(n * float(frac)))
    if k <= 0:
        logger.info("spoof_ips: frac too small -> nothing to do")
        return df2
    rng = np.random.default_rng()
    idx = rng.choice(df2.index, size=k, replace=False)
    ent_src = pick_columns(df2, ['EntropySrcIP', 'entropy_src_ip', 'entropy_src'])
    ent_dst = pick_columns(df2, ['EntropyDstIP', 'entropy_dst_ip', 'entropy_dst'])
    logger.info("Applying spoof_ips to %d rows; entropy columns: %s %s", k, ent_src, ent_dst)
    if ent_src:
        try:
            df2.loc[idx, ent_src] = pd.to_numeric(df2.loc[idx, ent_src], errors='coerce').fillna(0.0) * 0.2
        except Exception:
            logger.debug("Failed to reduce entropy src", exc_info=True)
    if ent_dst:
        try:
            df2.loc[idx, ent_dst] = pd.to_numeric(df2.loc[idx, ent_dst], errors='coerce').fillna(0.0) * 0.2
        except Exception:
            logger.debug("Failed to reduce entropy dst", exc_info=True)
    src_ip_col = pick_columns(df2, ['SourceIP', 'src_ip', 'srcip'])
    dst_ip_col = pick_columns(df2, ['DestIP', 'dst_ip', 'dstip'])
    if src_ip_col:
        spoof_ips = [f"10.0.{i // 256}.{i % 256}" for i in range(max(1, distinct_spoof_ips))]
        df2.loc[idx, src_ip_col] = rng.choice(spoof_ips, size=len(idx))
    if dst_ip_col:
        spoof_ips = [f"192.168.{i // 256}.{i % 256}" for i in range(max(1, distinct_spoof_ips))]
        df2.loc[idx, dst_ip_col] = rng.choice(spoof_ips, size=len(idx))
    _append_tag_to_rows(df2, idx, 'spoof_ips')
    return df2


def noise_transform(df: pd.DataFrame, frac: float, noise_std: float = 0.01, cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Add gaussian noise to numeric columns.

    Integer dtype columns among chosen cols are promoted to float BEFORE assigning floats
    to avoid dtype incompatibility warnings/errors.
    """
    df2 = df.copy()
    _ensure_scenario_tag_column(df2)
    n = len(df2)
    k = int(np.round(n * float(frac)))
    if k <= 0:
        return df2
    rng = np.random.default_rng()
    idx = rng.choice(df2.index, size=k, replace=False)
    if cols is None:
        cols = df2.select_dtypes(include=[np.number]).columns.tolist()
    logger.info("Applying gaussian noise to %d rows on %d cols", k, len(cols))

    # Promote integer columns in the chosen set to float to accept float assignments
    int_cols_to_promote = [c for c in cols if c in df2.columns and ptypes.is_integer_dtype(df2[c].dtype)]
    if int_cols_to_promote:
        logger.debug("Promoting int columns to float to accept noise: %s", int_cols_to_promote)
        for c in int_cols_to_promote:
            try:
                df2[c] = pd.to_numeric(df2[c], errors='coerce').astype(float)
            except Exception:
                logger.debug("Failed to promote column %s to float", c, exc_info=True)

    # Apply noise per-column ensuring sizes match
    for c in cols:
        if c not in df2.columns:
            continue
        try:
            vals = pd.to_numeric(df2.loc[idx, c], errors='coerce').fillna(0).astype(float)
            vmax = float(vals.max()) if vals.size > 0 else 1.0
            scale = noise_std * (vmax if vmax else 1.0)
            noise = rng.normal(loc=0.0, scale=scale, size=len(vals))
            df2.loc[idx, c] = vals + noise
        except Exception:
            logger.debug("Failed to add noise to column %s", c, exc_info=True)
            continue
    _append_tag_to_rows(df2, idx, 'noise')
    return df2


def mix_transform(df: pd.DataFrame, spec: Dict[str, float], seed: Optional[int] = None) -> pd.DataFrame:
    df2 = df.copy()
    if 'udp_spike' in spec:
        increase = spec.get('udp_spike_increase', 100 * float(spec.get('udp_spike', 0.0)))
        df2 = udp_spike_transform(df2, increase_pct=float(increase))
    if 'short_flows' in spec:
        df2 = short_flows_transform(df2,
                                    frac=float(spec['short_flows']),
                                    flow_count_scale=spec.get('flow_count_scale', 0.1),
                                    pps_scale=spec.get('pps_scale', 2.0))
    if 'spoof_ips' in spec:
        df2 = spoof_ips_transform(df2,
                                  frac=float(spec['spoof_ips']),
                                  distinct_spoof_ips=int(spec.get('distinct_spoof_ips', 50)))
    if 'noise' in spec:
        df2 = noise_transform(df2,
                              frac=float(spec['noise']),
                              noise_std=spec.get('noise_std', 0.01),
                              cols=spec.get('noise_cols'))
    return df2


def _load_features_from_model_pickle(path: str) -> Optional[List[str]]:
    """Try to read feature list from a model pickle file. Support common patterns."""
    if not os.path.exists(path):
        logger.warning("Model pickle not found at %s", path)
        return None
    try:
        with open(path, 'rb') as fh:
            obj = pickle.load(fh)
    except Exception as e:
        logger.warning("Failed to load model pickle %s: %s", path, e)
        return None

    # common keys
    if isinstance(obj, dict):
        for key in ('feature_names', 'feature_columns', 'features', 'feature_names_in_'):
            if key in obj and isinstance(obj[key], (list, tuple)):
                logger.info("Loaded feature list from pickle key '%s' (%d features).", key, len(obj[key]))
                return [str(x) for x in obj[key]]
        # maybe contained nested model
        if 'model' in obj:
            nested = obj['model']
            # try attributes
            fn = getattr(nested, 'feature_names_in_', None)
            if fn is not None:
                return [str(x) for x in fn]
            # sometimes saved metadata contains feature names under model metadata
            for key in ('feature_names', 'feature_columns'):
                if hasattr(nested, key):
                    try:
                        val = getattr(nested, key)
                        if isinstance(val, (list, tuple)):
                            return [str(x) for x in val]
                    except Exception:
                        pass
    else:
        # maybe obj is sklearn/xgb model
        fn = getattr(obj, 'feature_names_in_', None)
        if fn is not None:
            return [str(x) for x in fn]
        # maybe obj has attribute 'feature_names' etc.
        for key in ('feature_names', 'feature_columns'):
            val = getattr(obj, key, None)
            if isinstance(val, (list, tuple)):
                return [str(x) for x in val]

    logger.info("Could not extract feature list from model pickle %s", path)
    return None


def _load_features_from_txt(path: str) -> Optional[List[str]]:
    if not os.path.exists(path):
        logger.warning("Feature list file not found: %s", path)
        return None
    try:
        with open(path, 'r', encoding='utf-8') as fh:
            lines = [ln.strip() for ln in fh.readlines() if ln.strip()]
            return lines
    except Exception as e:
        logger.warning("Failed to read feature list file %s: %s", path, e)
        return None


def _is_index_like(col_vals: np.ndarray) -> bool:
    """Detect simple index-like column (0..n-1 or 1..n)."""
    try:
        n = col_vals.size
        if n == 0:
            return False
        rng0 = np.arange(n)
        rng1 = rng0 + 1
        # compare after safe cast to integer where reasonable
        if np.array_equal(col_vals, rng0) or np.array_equal(col_vals.astype(int), rng0):
            return True
        if np.array_equal(col_vals, rng1) or np.array_equal(col_vals.astype(int), rng1):
            return True
    except Exception:
        return False
    return False


def _prepare_X_test_strict(X_feats: pd.DataFrame, expected_features: List[str]) -> pd.DataFrame:
    """
    Return DataFrame with exactly expected_features (in order).
    Drop extras, add missing with zeros.
    Coerce columns to numeric/bool where possible, fillna(0).
    """
    # normalize names
    X = X_feats.copy()
    X.columns = [str(c).strip() for c in X.columns]

    # Drop name-based unneeded columns (unnamed, index-like)
    name_index_candidates = [c for c in X.columns if str(c).lower().startswith('unnamed') or str(c).lower() in ('index', 'idx')]
    if name_index_candidates:
        logger.info("Dropping name-based index columns: %s", name_index_candidates)
        X = X.drop(columns=name_index_candidates, errors='ignore')

    # detect index-like numeric columns and drop them
    index_like_cols = []
    for c in X.columns.tolist():
        try:
            arr = X[c].to_numpy()
            if np.issubdtype(arr.dtype, np.number) and _is_index_like(arr):
                index_like_cols.append(c)
        except Exception:
            continue
    if index_like_cols:
        logger.info("Dropping index-like numeric columns: %s", index_like_cols)
        X = X.drop(columns=index_like_cols, errors='ignore')

    # Now create result with exactly expected_features
    expected = [str(c).strip() for c in expected_features]
    # drop extras
    extras = [c for c in X.columns if c not in expected]
    if extras:
        logger.info("Dropping extra columns not in expected features: %s", extras)
        X = X.drop(columns=extras, errors='ignore')

    # add missing
    missing = [c for c in expected if c not in X.columns]
    if missing:
        logger.info("Adding missing expected columns (filled with zeros): %s", missing)
        for c in missing:
            X[c] = 0

    # reorder
    X = X.reindex(columns=expected)

    # coerce numeric/bool where possible and fillna
    for c in X.columns:
        if pd.api.types.is_bool_dtype(X[c].dtype):
            continue
        if not pd.api.types.is_numeric_dtype(X[c].dtype):
            try:
                X[c] = pd.to_numeric(X[c], errors='coerce')
            except Exception:
                X[c] = 0
    X = X.fillna(0)
    return X


def _save_pickle_compatible(out_pkl_path: str, df: pd.DataFrame, scenario: str, ts: str, protocol: int, expected_features: Optional[List[str]] = None):
    """
    Save a pickle with numeric-only 'X_test' (safe for XGBoost) and keep original table as 'raw'.
    If expected_features provided, ensure X_test exactly matches that list (order preserved).
    """
    df_copy = df.copy()
    df_copy.columns = [str(c).strip() for c in df_copy.columns]

    # Remove explicit metadata columns from features
    meta_candidates = ['label', 'scenario_tag']
    present_meta = [c for c in meta_candidates if c in df_copy.columns]
    if present_meta:
        logger.info("Removing metadata columns for X_test: %s", present_meta)
    X_feats = df_copy.drop(columns=present_meta, errors='ignore')

    # If expected_features given, enforce strict alignment (drop extras, add missing)
    if expected_features:
        X_test_numeric = _prepare_X_test_strict(X_feats, expected_features)
        feature_cols = list(expected_features)
    else:
        # Default behaviour: drop typical index-like and non-numeric columns
        name_index_candidates = [c for c in X_feats.columns if str(c).lower().startswith('unnamed') or str(c).lower() in ('index', 'idx')]
        if name_index_candidates:
            logger.info("Dropping name-based index columns: %s", name_index_candidates)
            X_feats = X_feats.drop(columns=name_index_candidates, errors='ignore')

        # keep numeric and boolean only
        feature_cols = X_feats.select_dtypes(include=[np.number, 'bool']).columns.tolist()
        dropped_non_numeric = [c for c in X_feats.columns if c not in feature_cols]
        if dropped_non_numeric:
            logger.info("Dropped non-numeric columns from X_test: %s", dropped_non_numeric)
        X_test_numeric = X_feats[feature_cols].copy().fillna(0)

        # detect and drop index-like numeric columns
        n = len(X_test_numeric)
        index_like_cols = []
        if n > 0 and not X_test_numeric.empty:
            rng0 = np.arange(n)
            rng1 = rng0 + 1
            for c in feature_cols:
                if c not in X_test_numeric.columns:
                    continue
                try:
                    colvals = X_test_numeric[c].to_numpy()
                    if _is_index_like(colvals):
                        index_like_cols.append(c)
                except Exception:
                    continue
        if index_like_cols:
            index_like_cols = list(dict.fromkeys(index_like_cols))
            logger.info("Dropping index-like numeric columns from X_test: %s", index_like_cols)
            X_test_numeric = X_test_numeric.drop(columns=index_like_cols, errors='ignore')
            feature_cols = [c for c in feature_cols if c not in index_like_cols]

    # Final sanity: ensure dataframe columns are strings and fillna
    X_test_numeric.columns = [str(c).strip() for c in X_test_numeric.columns]
    X_test_numeric = X_test_numeric.fillna(0)

    payload = {
        'X_test': X_test_numeric,
        'raw': df_copy,                # full table for inspection/debug
        'scenario': scenario,
        'created_at': ts,
        'feature_columns': feature_cols,
        'n_rows': len(X_test_numeric),
    }

    os.makedirs(os.path.dirname(out_pkl_path) or '.', exist_ok=True)
    with open(out_pkl_path, 'wb') as fh:
        pickle.dump(payload, fh, protocol=protocol)
    logger.info("Saved compatibility pickle to %s (protocol=%d). X_test shape=%s", out_pkl_path, int(protocol), X_test_numeric.shape)


def generate_and_save(baseline_path: str, out_dir: str, out_name: str, scenario: str, n_samples: Optional[int], seed: Optional[int], params: Dict, expected_features: Optional[List[str]] = None):
    df = load_csv(baseline_path)
    logger.info("Loaded baseline: %s rows, %s cols", len(df), len(df.columns))
    if n_samples is not None and n_samples > 0 and n_samples < len(df):
        df = df.sample(n=n_samples, random_state=seed).reset_index(drop=True)
        logger.info("Sampled %d rows from baseline (seed=%s)", n_samples, seed)
    # dispatch
    if scenario == 'udp_spike':
        out_df = udp_spike_transform(df, increase_pct=float(params.get('udp_increase', 100)))
    elif scenario == 'short_flows':
        out_df = short_flows_transform(df, frac=float(params.get('short_frac', 0.1)), flow_count_scale=float(params.get('flow_scale', 0.1)), pps_scale=float(params.get('pps_scale', 2.0)))
    elif scenario == 'spoof_ips':
        out_df = spoof_ips_transform(df, frac=float(params.get('spoof_frac', 0.05)), distinct_spoof_ips=int(params.get('distinct_spoof_ips', 50)))
    elif scenario == 'noise':
        out_df = noise_transform(df, frac=float(params.get('noise_frac', 0.05)), noise_std=float(params.get('noise_std', 0.01)))
    elif scenario == 'mix':
        spec = params.get('mix_spec')
        if isinstance(spec, str):
            try:
                spec = json.loads(spec)
            except Exception:
                logger.error('mix_spec JSON parse failed; using empty spec')
                spec = {}
        elif spec is None:
            spec = {}
        out_df = mix_transform(df, spec, seed=seed)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    ensure_out_dir(out_dir)
    ts = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
    out_path = os.path.join(out_dir, out_name or f'scenario_{scenario}_{ts}.csv')
    out_df.to_csv(out_path, index=False)
    logger.info("Saved scenario to %s (rows=%d)", out_path, len(out_df))

    saved_pkl_path = None
    if params.get('save_pkl'):
        pkl_protocol = params.get('pkl_protocol')
        if pkl_protocol is None:
            pkl_protocol = pickle.HIGHEST_PROTOCOL
        out_pkl_path = os.path.splitext(out_path)[0] + '.pkl'
        try:
            _save_pickle_compatible(out_pkl_path, out_df, scenario, ts, protocol=int(pkl_protocol), expected_features=expected_features)
            saved_pkl_path = out_pkl_path
        except Exception as e:
            logger.error("Failed to save pickle: %s", e, exc_info=True)
            saved_pkl_path = None
    if params.get('drop_labels'):
        if 'label' in out_df.columns:
            out_df = out_df.drop(columns=['label'])
            logger.info("Dropped 'label' column from scenario (drop_labels=True).")
    return out_path, saved_pkl_path


def build_argparser():
    p = argparse.ArgumentParser(description='Compose test scenario CSVs from baseline')
    p.add_argument('--baseline', required=True, help='Path to baseline CSV (windows)')
    p.add_argument('--out-dir', required=True, help='Output directory for generated scenario')
    p.add_argument('--out-name', default=None, help='Output filename (eg scenario_udp.csv). If omitted will be auto-generated')
    p.add_argument('--scenario', choices=['udp_spike', 'short_flows', 'spoof_ips', 'mix', 'noise'], required=True)
    p.add_argument('--n-samples', type=int, default=None, help='If set, sample this many rows from baseline before transform')
    p.add_argument('--seed', type=int, default=42)
    # scenario-specific
    p.add_argument('--udp-increase', type=float, default=150.0, help='Increase UDP-related ratios by this percent (udp_spike)')
    p.add_argument('--short-frac', type=float, default=0.1, help='Fraction of rows to convert to short flows')
    p.add_argument('--flow-scale', type=float, default=0.1, help='Scale for FlowCount in short_flows')
    p.add_argument('--pps-scale', type=float, default=2.0, help='Scale for Pps in short_flows')
    p.add_argument('--spoof-frac', type=float, default=0.05, help='Fraction of rows to spoof IPs')
    p.add_argument('--distinct-spoof-ips', type=int, default=50, help='Number of distinct spoof IPs to use')
    p.add_argument('--noise-frac', type=float, default=0.05)
    p.add_argument('--noise-std', type=float, default=0.01)
    p.add_argument('--mix-spec', type=str, default=None, help='JSON spec for mix scenario, e.g. "{\"udp_spike\":0.2,\"short_flows\":0.1,\"udp_spike_increase\":150 }"')
    # pickle / feature alignment options
    p.add_argument('--save-pkl', action='store_true', help='If set, also save the generated DataFrame as a .pkl next to CSV (compatible dict with X_test)')
    p.add_argument('--pkl-protocol', type=int, default=None, help='Pickle protocol to use (default: highest available)')
    p.add_argument('--model-pickle', type=str, default=None, help='Optional: path to model pickle to extract expected feature list (feature_names/feature_columns)')
    p.add_argument('--feature-list', type=str, default=None, help='Optional: path to text file with expected features (one per line). If provided, X_test in pkl will be aligned exactly to this list.')
    p.add_argument('--drop-labels', action='store_true', help='If set, remove "label" column from saved CSV/PKL (simulate no ground-truth)')
    return p


def main():
    parser = build_argparser()
    args = parser.parse_args()
    params = {
        'udp_increase': args.udp_increase,
        'short_frac': args.short_frac,
        'flow_scale': args.flow_scale,
        'pps_scale': args.pps_scale,
        'spoof_frac': args.spoof_frac,
        'distinct_spoof_ips': args.distinct_spoof_ips,
        'noise_frac': args.noise_frac,
        'noise_std': args.noise_std,
        'mix_spec': args.mix_spec,
        'save_pkl': args.save_pkl,
        'pkl_protocol': args.pkl_protocol,
        'drop_labels': args.drop_labels,
    }

    expected_features = None
    # precedence: feature-list file -> model-pickle
    if args.feature_list:
        expected_features = _load_features_from_txt(args.feature_list)
        if expected_features:
            logger.info("Using expected features from file: %s (count=%d)", args.feature_list, len(expected_features))
    elif args.model_pickle:
        expected_features = _load_features_from_model_pickle(args.model_pickle)
        if expected_features:
            logger.info("Using expected features extracted from model pickle: %s (count=%d)", args.model_pickle, len(expected_features))

    out_path, pkl_path = generate_and_save(args.baseline, args.out_dir, args.out_name, args.scenario, args.n_samples, args.seed, params, expected_features=expected_features)
    print(out_path)
    if pkl_path:
        print(pkl_path)


if __name__ == '__main__':
    main()
