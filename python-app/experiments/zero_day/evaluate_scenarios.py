#!/usr/bin/env python3
"""
evaluate_scenarios.py

Собирает метрики по сгенерированным сценариям и результатам inference_conformal_improved.
Вычисляет: unknown_count, false_unknown_rate (on true benign), precision/recall/f1 (macro/micro),
avg detection times (если есть), сохраняет comparison CSV и per-scenario JSONs,
и опционально вставляет записи в БД через db_client.execute.

Пример:
python evaluate_scenarios.py \
  --merged-dir /experiments/zero_day/results \
  --summary-dir /experiments/zero_day/results \
  --model-pickle /data_py/xgb_zero_excluded_v1.pkl \
  --output-dir /experiments/zero_day/eval \
  --db-insert
"""
import argparse, os, json, glob, logging
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
import pickle
import sys
sys.path.append('/app')
import db_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("evaluate_scenarios")

def load_model_label_encoder(model_pkl):
    if not model_pkl or not os.path.exists(model_pkl):
        logger.warning("Model pickle not provided or missing: %s", model_pkl)
        return None
    try:
        obj = pickle.load(open(model_pkl,'rb'))
        # common patterns
        if isinstance(obj, dict):
            if 'label_encoder' in obj:
                return obj['label_encoder']
            if 'model' in obj and hasattr(obj['model'], 'classes_'):
                return None  # we'll use model.classes_ if needed
            if 'label_enc' in obj:
                return obj['label_enc']
        if hasattr(obj, 'classes_'):
            # no encoder but classes_ exist
            class_names = getattr(obj, 'classes_', None)
            return None
    except Exception as e:
        logger.warning("Failed to load label encoder from model pickle: %s", e)
    return None

def safe_read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        try:
            return pd.read_csv(path, encoding='utf-8', engine='python')
        except Exception as e:
            logger.error("Cannot read CSV %s: %s", path, e)
            return None

def detect_time_columns(df):
    start_cols = [c for c in df.columns if c.lower() in ('start_ts','window_start','start_time','ts','window_start_ts')]
    detect_cols = [c for c in df.columns if c.lower() in ('detection_ts','detection_time','detection_ts_utc','prediction_ts','pred_ts','alert_ts')]
    return start_cols[0] if start_cols else None, detect_cols[0] if detect_cols else None

def compute_metrics(df, label_col='true_label', final_col='final_label'):
    out = {}
    n = len(df)
    out['n_rows'] = int(n)
    if final_col not in df.columns:
        df[final_col] = None
    final_norm = df[final_col].astype(str).str.lower().replace({'none':'', 'nan':''})
    out['unknown_count'] = int((final_norm == 'unknown').sum())
    out['unknown_rate'] = float(out['unknown_count'] / max(1, n))
    # false unknown: true benign but final==unknown
    if label_col in df.columns and df[label_col].notnull().any():
        true_ben = df[label_col].astype(str).str.lower() == 'benign'
        out['n_benign'] = int(true_ben.sum())
        if true_ben.sum() > 0:
            out['false_unknown_rate'] = float(((final_norm == 'unknown') & true_ben).sum() / max(1, true_ben.sum()))
        else:
            out['false_unknown_rate'] = None
    else:
        out['n_benign'] = None
        out['false_unknown_rate'] = None

    # metrics: A) treat unknown as class, B) exclude unknown
    try:
        if label_col in df.columns and df[label_col].notnull().any():
            y_true = df[label_col].astype(str).fillna('').tolist()
            y_pred_all = final_norm.fillna('').tolist()
            # macro/micro including unknown
            pm = precision_recall_fscore_support(y_true, y_pred_all, average='macro', zero_division=0)
            pmicro = precision_recall_fscore_support(y_true, y_pred_all, average='micro', zero_division=0)
            out.update({
                'precision_macro': float(pm[0]), 'recall_macro': float(pm[1]), 'f1_macro': float(pm[2]),
                'precision_micro': float(pmicro[0]), 'recall_micro': float(pmicro[1]), 'f1_micro': float(pmicro[2])
            })
            # exclude unknowns
            mask_known = final_norm != 'unknown'
            if mask_known.sum() > 0:
                pm2 = precision_recall_fscore_support(np.array(y_true)[mask_known.values], np.array(final_norm)[mask_known.values], average='macro', zero_division=0)
                out.update({
                    'precision_macro_ex_unknown': float(pm2[0]), 'recall_macro_ex_unknown': float(pm2[1]), 'f1_macro_ex_unknown': float(pm2[2])
                })
            else:
                out.update({'precision_macro_ex_unknown': None, 'recall_macro_ex_unknown': None, 'f1_macro_ex_unknown': None})
        else:
            out.update({k: None for k in ['precision_macro','recall_macro','f1_macro','precision_micro','recall_micro','f1_micro','precision_macro_ex_unknown','recall_macro_ex_unknown','f1_macro_ex_unknown']})
    except Exception as e:
        logger.warning("Metrics computation failed: %s", e)
        out.update({k: None for k in ['precision_macro','recall_macro','f1_macro','precision_micro','recall_micro','f1_micro','precision_macro_ex_unknown','recall_macro_ex_unknown','f1_macro_ex_unknown']})

    return out

def compute_detection_times(df):
    start_col, detect_col = detect_time_columns(df)
    if not start_col or not detect_col:
        return {'avg_detection_time_sec': None, 'median_detection_time_sec': None}
    try:
        s = pd.to_datetime(df[start_col], errors='coerce')
        d = pd.to_datetime(df[detect_col], errors='coerce')
        diff = (d - s).dt.total_seconds()
        diff = diff.dropna()
        if len(diff) == 0:
            return {'avg_detection_time_sec': None, 'median_detection_time_sec': None}
        return {'avg_detection_time_sec': float(diff.mean()), 'median_detection_time_sec': float(diff.median())}
    except Exception as e:
        logger.warning("Failed compute detection times: %s", e)
        return {'avg_detection_time_sec': None, 'median_detection_time_sec': None}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--merged-dir', required=True, help='директория с merged_predictions_*.csv')
    p.add_argument('--summary-dir', required=True, help='директория с zero_day_run_*.json (можно тот же)')
    p.add_argument('--model-pickle', required=False, help='model pickle to decode labels')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--db-insert', action='store_true')
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    label_enc = load_model_label_encoder(args.model_pickle)

    merged_files = sorted(glob.glob(os.path.join(args.merged_dir, 'merged_predictions*.csv')))
    summary_files = sorted(glob.glob(os.path.join(args.summary_dir, 'zero_day_run_*.json')))

    logger.info("Found %d merged CSV(s), %d summary JSON(s)", len(merged_files), len(summary_files))
    overall_rows = []

    for mf in merged_files:
        logger.info("Processing %s", mf)
        df = safe_read_csv(mf)
        if df is None:
            continue
        # try to find matching summary json by timestamp alpha in filename
        fname = os.path.basename(mf)
        # extract alpha from filename
        alpha = None
        import re
        m = re.search(r'alpha_([0-9.]+)', fname)
        if m:
            alpha = float(m.group(1))
        # try to detect scenario name from path or csv header scenario_tag or out file name
        scenario = None
        if 'scenario' in df.columns:
            scenario = df['scenario'].iloc[0] if len(df) else None
        if scenario is None:
            # best-effort from filename
            scenario = fname.split('scenario_')[-1].split('_')[0] if 'scenario_' in fname else 'unknown_scenario'
        # normalize columns
        for c in ['final_label','predicted','prediction']:
            if c in df.columns:
                pass
        if 'final_label' not in df.columns and 'FinalLabel' in df.columns:
            df['final_label'] = df['FinalLabel']
        if 'true_label' not in df.columns and 'label' in df.columns:
            df['true_label'] = df['label']

        metrics = compute_metrics(df, label_col='true_label', final_col='final_label')
        det = compute_detection_times(df)
        metrics.update(det)
        metrics['file'] = mf
        metrics['alpha'] = alpha
        metrics['scenario'] = scenario
        overall_rows.append(metrics)

        # save per-scenario JSON
        out_json = os.path.join(args.output_dir, f"metrics_{os.path.splitext(os.path.basename(mf))[0]}.json")
        with open(out_json, 'w', encoding='utf-8') as fh:
            json.dump(metrics, fh, ensure_ascii=False, indent=2)
        logger.info("Wrote metrics JSON %s", out_json)

        # optional DB insert
        if args.db_insert:
            try:
                row_json = json.dumps(metrics, ensure_ascii=False)
                now = datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')
                sql = "INSERT INTO ScenarioEvaluations (ModelVersion, ScenarioName, Alpha, MetricsJson, CreatedAt) VALUES (?, ?, ?, ?, ?)"
                db_client.execute(sql, [( 'unknown_model', scenario, metrics.get('alpha'), row_json, now )])
                logger.info("Inserted metrics to DB for scenario %s", scenario)
            except Exception as e:
                logger.warning("DB insert failed: %s", e)

    # write comparison table
    if overall_rows:
        df_compare = pd.DataFrame(overall_rows)
        cmp_path = os.path.join(args.output_dir, "comparison_baseline_vs_scenarios.csv")
        df_compare.to_csv(cmp_path, index=False)
        logger.info("Wrote comparison CSV: %s", cmp_path)
    else:
        logger.warning("No merged files processed; nothing to write.")

if __name__ == '__main__':
    main()
