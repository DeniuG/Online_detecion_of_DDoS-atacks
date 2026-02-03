#!/usr/bin/env python3
"""
automated_streamer.py

Автоматизация отправки окон в /process_window + warmup для создания колонок Predictions.
Requirements: db_client.read_query available, requests.

Usage:
  python automated_streamer.py --api http://127.0.0.1:1/process_window --limit 1000
  python automated_streamer.py --daemon --interval 300  # run in loop every 5 min
"""
import argparse
import json
import time
import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from online_helpers import _normalize_predict_result
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from db_client import read_query

API_URL_DEFAULT = "http://127.0.0.1:8001/process_window"
WARMUP_WFID = 999999999  # уникальный wf_id для warmup, чтобы не мешать реальным данным
WARMUP_PAYLOAD = {
    "wf_id": WARMUP_WFID,
    "window_start": datetime.datetime.utcnow().isoformat(),
    "window_end": (datetime.datetime.utcnow() + datetime.timedelta(seconds=60)).isoformat(),
    "flow_count": 0,
    "pps": 0.0,
    "bps": 0.0,
    "entropy_srcip": 0.0,
    "entropy_dstip": 0.0,
    "top_udp_ratio": 0.0,
    "syn_ratio": 0.0,
    "label": None
}

def make_session(retries=3, backoff_factor=0.5, status_forcelist=(500,502,503,504)):
    s = requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
        allowed_methods=frozenset(["GET","POST","PUT","DELETE","HEAD","OPTIONS"]),
        raise_on_status=False
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=10, pool_maxsize=10)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s

def _send_one(session, api_url, window, timeout=(5,30), max_attempts=3):
    last_exc = None
    for attempt in range(1, max_attempts+1):
        try:
            r = session.post(api_url, json=window, timeout=timeout)
            if r.status_code >= 500:
                # transient server error -> retry
                last_exc = Exception(f"server {r.status_code}: {r.text[:200]}")
                time.sleep(0.5 * (2 ** (attempt-1)))
                continue
            return r
        except requests.RequestException as e:
            last_exc = e
            time.sleep(0.5 * (2 ** (attempt-1)))
    raise last_exc or Exception("unknown send error")

def ensure_prediction_columns_exist_via_db():
    """
    Проверяет через INFORMATION_SCHEMA, есть ли колонки в Predictions.
    Возвращает True если все три колонки есть.
    """
    sql = """
    SELECT COLUMN_NAME FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_NAME = 'Predictions' AND COLUMN_NAME IN
      ('PredictionProbPredicted','PredictionProbAttack','PredictionProbaJson')
    """
    try:
        rows = read_query(sql)
        if not rows:
            return False
        # depending on db_client may return list of dicts or tuples
        names = set()
        for r in rows:
            if isinstance(r, dict):
                names.add(next(iter(r.values())))
            else:
                names.add(r[0])
        return {'PredictionProbPredicted','PredictionProbAttack','PredictionProbaJson'}.issubset(names)
    except Exception as e:
        print("[WARN] cannot check DB columns:", e)
        return False

def ensure_columns_by_warmup(api_url, session, timeout=(5,30)):
    """
    Отправляет один warmup-запрос — online_processor при вставке вызовет _ensure_prediction_columns()
    """
    try:
        print("Warmup: отправляю тестовый /process_window чтобы инициировать создание колонок (если нужно)...")
        r = _send_one(session, api_url, WARMUP_PAYLOAD, timeout=timeout, max_attempts=3)
        ok = (r.status_code == 200)
        print("Warmup response:", r.status_code, r.text[:400] if r is not None else "<no resp>")
        return ok
    except Exception as e:
        print("[WARN] Warmup failed:", e)
        return False

def load_windows(limit=1000):
    sql = f"SELECT TOP ({limit}) * FROM WindowFeatures ORDER BY WindowStart DESC"
    rows = read_query(sql)
    return rows

def prepare_window_from_row(row):
    # works with dict rows or tuples
    if isinstance(row, dict):
        wf_id = row.get("WindowFeaturesID") or row.get("WindowFeaturesId") or row.get("wf_id")
        wstart = row.get("WindowStart")
        wend = row.get("WindowEnd")
        flow_count = row.get("FlowCount") or 0
        pps = row.get("Pps") or 0.0
        bps = row.get("Bps") or 0.0
        esip = row.get("EntropySrcIP") or row.get("entropy_srcip") or 0.0
        edip = row.get("EntropyDstIP") or row.get("entropy_dstip") or 0.0
        topudp = row.get("TopUdpRatio") or row.get("top_udpratio") or 0.0
        syn = row.get("SynRatio") or row.get("synratio") or 0.0
        label = row.get("Label") if "Label" in row or "label" in row else None
    else:
        # tuple fallback (as before), but ensure defaults
        wf_id = row[0] if len(row)>0 else None
        wstart = row[1] if len(row)>1 else None
        wend = row[2] if len(row)>2 else None
        flow_count = row[3] if len(row)>3 else 0
        pps = row[4] if len(row)>4 else 0.0
        bps = row[5] if len(row)>5 else 0.0
        esip = row[6] if len(row)>6 else 0.0
        edip = row[7] if len(row)>7 else 0.0
        topudp = row[8] if len(row)>8 else 0.0
        syn = row[9] if len(row)>9 else 0.0
        label = row[10] if len(row)>10 else None

    def iso_or_none(x):
        try:
            if hasattr(x, "isoformat"):
                # make timezone-free explicitly acceptable; if server requires "Z", append later
                return x.isoformat()
            return str(x) if x is not None else None
        except Exception:
            return None

    # Ensure **all required keys are present** (Pydantic will reject missing ones)
    return {
        "wf_id": int(wf_id) if wf_id is not None else None,
        "window_start": iso_or_none(wstart),
        "window_end": iso_or_none(wend),
        "flow_count": int(flow_count or 0),
        "pps": float(pps or 0.0),
        "bps": float(bps or 0.0),                    # <-- обязательно
        "entropy_srcip": float(esip or 0.0),         # <-- обязательно
        "entropy_dstip": float(edip or 0.0),         # <-- обязательно
        "top_udp_ratio": float(topudp or 0.0),
        "syn_ratio": float(syn or 0.0),
        "label": label or None,
    }


    # format datetimes to iso if possible
    def iso_or_none(x):
        try:
            if hasattr(x, "isoformat"):
                return x.isoformat()
            return str(x) if x is not None else None
        except Exception:
            return None

    return {
        "wf_id": int(wf_id) if wf_id is not None else None,
        "window_start": iso_or_none(wstart),
        "window_end": iso_or_none(wend),
        "flow_count": int(flow_count or 0),
        "pps": float(pps or 0),
        "bps": float(bps or 0),
        "entropy_srcip": float(esip or 0),
        "entropy_dstip": float(edip or 0),
        "top_udp_ratio": float(topudp or 0),
        "syn_ratio": float(syn or 0),
        "label": label or None,
    }

def stream_rows(api_url, rows, concurrency=1, timeout=(5,30), retries=3, backoff=0.5, accel=1.0):
    session = make_session(retries=retries, backoff_factor=backoff)
    if concurrency and concurrency > 1:
        print(f"[INFO] отправляем параллельно concurrency={concurrency} (retries={retries})")
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures = {}
            for r in rows:
                w = prepare_window_from_row(r)
                # schedule
                fut = ex.submit(_send_one, session, api_url, w, timeout, max_attempts=retries)
                futures[fut] = w.get("wf_id")
            for fut in as_completed(futures):
                wf = futures[fut]
                try:
                    resp = fut.result()
                    try:
                        data = resp.json()
                    except Exception:
                        data = {}
                    label = data.get("prediction") or data.get("final_label") or data.get("Prediction") or None
                    prob = data.get("prediction_probability") or data.get("PredictionProb") or None
                    print(f"{wf}: {label} ({prob}) -> {resp.status_code}")
                except Exception as e:
                    print(f"{wf}: send failed: {e}")
    else:
        session = make_session(retries=retries, backoff_factor=backoff)
        for r in rows:
            w = prepare_window_from_row(r)
            try:
                resp = _send_one(session, api_url, w, timeout, max_attempts=retries)
                try:
                    data = resp.json()
                except Exception:
                    data = {}
                label = data.get("prediction") or data.get("final_label") or data.get("Prediction") or None
                prob = data.get("prediction_probability") or data.get("PredictionProb") or None
                print(f"{w.get('wf_id')}: {label} ({prob}) -> {resp.status_code}")
            except Exception as e:
                print(f"{w.get('wf_id')}: send failed: {e}")
            time.sleep(0.01 / accel)

def main_loop(api_url, limit, concurrency, timeout, retries, backoff, accel, daemon, interval):
    session = make_session(retries=retries, backoff_factor=backoff)
    # warmup: if DB columns absent, do warmup POST which will trigger alter table in online_processor
    cols_ok = ensure_prediction_columns_exist_via_db()
    if not cols_ok:
        print("[INFO] prediction columns not detected in DB -> performing warmup POST")
        ok = ensure_columns_by_warmup(api_url, session, timeout=(5,timeout))
        # wait a moment then re-check
        time.sleep(1.5)
        cols_ok = ensure_prediction_columns_exist_via_db()
        print("[INFO] columns after warmup present:", cols_ok)
    else:
        print("[INFO] prediction columns already present")

    # primary streaming loop
    while True:
        rows = load_windows(limit=limit)
        if not rows:
            print("[WARN] No windows fetched from DB, sleeping")
        else:
            print(f"[INFO] Loaded {len(rows)} windows -> streaming to {api_url}")
            stream_rows(api_url, rows, concurrency=concurrency, timeout=(5,timeout), retries=retries, backoff=backoff, accel=accel)
            # after streaming, double-check columns again
            cols_ok = ensure_prediction_columns_exist_via_db()
            print("[INFO] prediction columns present:", cols_ok)

        if not daemon:
            break
        print(f"[INFO] sleeping {interval}s before next poll")
        time.sleep(interval)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default=API_URL_DEFAULT)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--backoff", type=float, default=0.5)
    parser.add_argument("--accel", type=float, default=1.0)
    parser.add_argument("--daemon", action="store_true", help="run in loop")
    parser.add_argument("--interval", type=int, default=300, help="poll interval seconds when daemon mode")
    args = parser.parse_args()

    main_loop(api_url=args.api, limit=args.limit, concurrency=args.concurrency,
              timeout=args.timeout, retries=args.retries, backoff=args.backoff,
              accel=args.accel, daemon=args.daemon, interval=args.interval)
