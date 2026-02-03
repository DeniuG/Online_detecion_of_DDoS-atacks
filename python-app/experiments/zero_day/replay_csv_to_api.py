#!/usr/bin/env python3
"""
replay_csv_to_api.py
Простейший реплейер CSV (zero_day_test.csv) в /process_window.
Не трогает БД, просто POST JSON на API.
"""
import argparse
import time
import json
import pandas as pd
import requests

def detect_id_col(df):
    for c in ("WindowFeaturesID", "wf_id", "wf", "WindowFeatures_Id", "id"):
        if c in df.columns:
            return c
    return df.columns[0]

def make_window_dict(row, id_col):
    # normalize field names that online_processor expects
    return {
        "wf_id": int(row.get(id_col)) if pd.notna(row.get(id_col)) else None,
        "window_start": row.get("WindowStart") if "WindowStart" in row.index else (row.get("window_start") if "window_start" in row.index else None),
        "window_end": row.get("WindowEnd") if "WindowEnd" in row.index else (row.get("window_end") if "window_end" in row.index else None),
        "flow_count": int(row.get("FlowCount")) if "FlowCount" in row.index and not pd.isna(row.get("FlowCount")) else 0,
        "pps": float(row.get("Pps")) if "Pps" in row.index and not pd.isna(row.get("Pps")) else 0.0,
        "bps": float(row.get("Bps")) if "Bps" in row.index and not pd.isna(row.get("Bps")) else 0.0,
        "entropy_srcip": float(row.get("EntropySrcIP")) if "EntropySrcIP" in row.index and not pd.isna(row.get("EntropySrcIP")) else 0.0,
        "entropy_dstip": float(row.get("EntropyDstIP")) if "EntropyDstIP" in row.index and not pd.isna(row.get("EntropyDstIP")) else 0.0,
        "top_udp_ratio": float(row.get("TopUdpRatio")) if "TopUdpRatio" in row.index and not pd.isna(row.get("TopUdpRatio")) else None,
        "syn_ratio": float(row.get("SynRatio")) if "SynRatio" in row.index and not pd.isna(row.get("SynRatio")) else None,
        "label": str(row.get("label")) if "label" in row.index and not pd.isna(row.get("label")) else None
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="zero_day_test.csv path")
    parser.add_argument("--api", default="http://localhost:8000/process_window", help="API URL")
    parser.add_argument("--delay", type=float, default=0.0, help="delay between requests in seconds (0 = as fast as possible)")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    id_col = detect_id_col(df)
    sess = requests.Session()
    print(f"Loaded {len(df)} rows, using id column '{id_col}'. Posting to {args.api}")

    for idx, r in df.iterrows():
        window = make_window_dict(r, id_col)
        try:
            resp = sess.post(args.api, json=window, timeout=30)
            print(f"{window.get('wf_id')}: {resp.status_code}")
        except Exception as e:
            print(f"{window.get('wf_id')}: ERROR {e}")
        if args.delay:
            time.sleep(args.delay)

if __name__ == "__main__":
    main()
