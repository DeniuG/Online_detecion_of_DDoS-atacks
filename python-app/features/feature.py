# window_features_ext.py
import os
import sys
import time
import random
import string
import pandas as pd
import numpy as np
from datetime import timedelta, datetime
from db_client import read_query, execute

os.makedirs("/data_py", exist_ok=True)

# ---------------- Config ----------------
OUTPUT_TABLE = "WindowFeaturesExtended"
ROLLING_WINDOW = 5
BATCH_SIZE_INSERT = 1000
INSERT_BATCH = 5000
EDA_DIR = "/eda"
os.makedirs(EDA_DIR, exist_ok=True)

# columns expected by downstream model (kept for reference / ordering)
final_cols = [
    "WindowFeaturesID", "WindowStart", "WindowEnd",
    "FlowCount", "Pps", "Bps",
    "EntropySrcIP", "EntropyDstIP", "TopUdpRatio", "SynRatio", "Label",
    "UdpPacketRatio", "TcpPacketRatio",
    "DistinctSrcPorts", "DistinctDstPorts", "DistinctSrcIPs", "DistinctDstIPs",
    "FlagsSynCount", "FlagsAckCount", "FlagsRstCount",
    "RollingMeanBps", "RollingStdBps",
    "LogFlowCount", "LogBps", "LogPps",
    "bytes_per_pkt",
    "FlowCount_z",
    "FlowCount_roll_max", "FlowCount_roll_median",
    "Bps_roll_pct_10", "Bps_roll_pct_50", "Bps_roll_pct_90",
    "Pps_roll_pct_10", "Pps_roll_pct_50", "Pps_roll_pct_90",
    "FracToTopDstPort", "FracToPort111", "DstPortEntropy",
    "TopDstPortCount", "TotalDstPortFlows",
    "DistinctDstPort_ratio", "DistinctSrcIP_ratio",
    "FlagsSynFrac", "FlagsAckFrac", "FlagsRstFrac",
    "LabelConfirmed"
]

# ---------------- Utilities ----------------
def _fmt_dt_for_sql(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

def ensure_native_tuple(row):
    out = []
    for v in row:
        if isinstance(v, (np.integer, np.int64, np.int32)):
            out.append(int(v))
        elif isinstance(v, (np.floating, np.float64, np.float32)):
            out.append(float(v))
        elif pd.isna(v):
            out.append(None)
        else:
            out.append(v)
    return tuple(out)

# ---------------- Table management ----------------
def create_output_table():
    # Создаём таблицу если не существует (WindowFeaturesID связан с основной таблицей)
    create_sql = f"""
    IF OBJECT_ID('dbo.{OUTPUT_TABLE}', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.{OUTPUT_TABLE} (
            WindowFeaturesID INT PRIMARY KEY,
            WindowStart DATETIME NOT NULL,
            WindowEnd DATETIME NOT NULL
        );
    END;
    """
    execute(create_sql)

    # список дополнительных колонок и их типов; добавляем отсутствующие
    add_cols = {
        "FlowCount": "INT", "Pps": "FLOAT", "Bps": "FLOAT",
        "EntropySrcIP": "FLOAT", "EntropyDstIP": "FLOAT", "TopUdpRatio": "FLOAT", "SynRatio": "FLOAT",
        "Label": "NVARCHAR(50)",
        "UdpPacketRatio": "FLOAT", "TcpPacketRatio": "FLOAT",
        "DistinctSrcPorts": "INT", "DistinctDstPorts": "INT", "DistinctSrcIPs": "INT", "DistinctDstIPs": "INT",
        "FlagsSynCount": "INT", "FlagsAckCount": "INT", "FlagsRstCount": "INT",
        "RollingMeanBps": "FLOAT", "RollingStdBps": "FLOAT",
        "LogFlowCount": "FLOAT", "LogBps": "FLOAT", "LogPps": "FLOAT",
        "bytes_per_pkt": "FLOAT",
        "FlowCount_z": "FLOAT",
        "FlowCount_roll_max": "FLOAT", "FlowCount_roll_median": "FLOAT",
        "Bps_roll_pct_10": "FLOAT", "Bps_roll_pct_50": "FLOAT", "Bps_roll_pct_90": "FLOAT",
        "Pps_roll_pct_10": "FLOAT", "Pps_roll_pct_50": "FLOAT", "Pps_roll_pct_90": "FLOAT",
        "FracToTopDstPort": "FLOAT", "FracToPort111": "FLOAT", "DstPortEntropy": "FLOAT",
        "TopDstPortCount": "INT", "TotalDstPortFlows": "INT",
        "DistinctDstPort_ratio": "FLOAT", "DistinctSrcIP_ratio": "FLOAT",
        "FlagsSynFrac": "FLOAT", "FlagsAckFrac": "FLOAT", "FlagsRstFrac": "FLOAT",
        "LabelConfirmed": "NVARCHAR(50) NULL"
    }

    for col, col_type in add_cols.items():
        sql = f"""
        IF COL_LENGTH('dbo.{OUTPUT_TABLE}', '{col}') IS NULL
        BEGIN
            ALTER TABLE dbo.{OUTPUT_TABLE} ADD [{col}] {col_type} NULL;
        END;
        """
        execute(sql)

# ---------------- Loading base windows ----------------
def load_windowfeatures():
    q = """
    SELECT WindowFeaturesID, WindowStart, WindowEnd, FlowCount, Pps, Bps,
           EntropySrcIP, EntropyDstIP, TopUdpRatio, SynRatio, Label
    FROM WindowFeatures
    ORDER BY WindowStart
    """
    rows = read_query(q)
    cols = ["WindowFeaturesID", "WindowStart", "WindowEnd", "FlowCount", "Pps", "Bps",
            "EntropySrcIP", "EntropyDstIP", "TopUdpRatio", "SynRatio", "Label"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    # ensure columns and types
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df["WindowStart"] = pd.to_datetime(df["WindowStart"], errors="coerce")
    df["WindowEnd"] = pd.to_datetime(df["WindowEnd"], errors="coerce")
    return df[cols]

# ---------------- Aggregates from Flows ----------------
def load_proto_and_flag_counts():
    q = """
    SELECT 
        WindowFeaturesID,
        SUM(CASE WHEN LTRIM(RTRIM(Protocol)) IN ('17','UDP','udp') THEN 1 ELSE 0 END) AS UDPCount,
        SUM(CASE WHEN LTRIM(RTRIM(Protocol)) IN ('6','TCP','tcp') THEN 1 ELSE 0 END) AS TCPCount,
        SUM(CASE WHEN (ISNULL(Flags,0) & 2) != 0 THEN 1 ELSE 0 END) AS SynFlags,
        SUM(CASE WHEN (ISNULL(Flags,0) & 16) != 0 THEN 1 ELSE 0 END) AS AckFlags,
        SUM(CASE WHEN (ISNULL(Flags,0) & 4) != 0 THEN 1 ELSE 0 END) AS RstFlags,
        COUNT(*) AS TotalFlows,
        COUNT(DISTINCT SrcPort) AS DistinctSrcPorts,
        COUNT(DISTINCT DstPort) AS DistinctDstPorts,
        COUNT(DISTINCT SrcIP) AS DistinctSrcIPs,
        COUNT(DISTINCT DstIP) AS DistinctDstIPs
    FROM Flows
    WHERE WindowFeaturesID IS NOT NULL
    GROUP BY WindowFeaturesID
    """
    rows = read_query(q)
    if not rows:
        return pd.DataFrame(columns=[
            "WindowFeaturesID","UDPCount","TCPCount","SynFlags","AckFlags","RstFlags",
            "TotalFlows","DistinctSrcPorts","DistinctDstPorts","DistinctSrcIPs","DistinctDstIPs"
        ])
    df = pd.DataFrame(rows)
    df["WindowFeaturesID"] = df["WindowFeaturesID"].astype(int)
    int_cols = ["UDPCount","TCPCount","SynFlags","AckFlags","RstFlags","TotalFlows","DistinctSrcPorts","DistinctDstPorts","DistinctSrcIPs","DistinctDstIPs"]
    for c in int_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
    return df

def load_dst_port_stats_staging(df_windows=None, insert_chunk=500):
    # build list of WFIDs to process
    if df_windows is not None and "WindowFeaturesID" in df_windows.columns:
        all_ids = sorted(int(x) for x in df_windows["WindowFeaturesID"].dropna().unique().tolist())
    else:
        rows = read_query("SELECT DISTINCT WindowFeaturesID FROM WindowFeatures WHERE WindowFeaturesID IS NOT NULL")
        all_ids = sorted(int(r["WindowFeaturesID"]) for r in rows) if rows else []

    if not all_ids:
        return pd.DataFrame(columns=["WindowFeaturesID","TopDstPortCount","ToPort111","DstPortEntropy","TotalDstPortFlows"])

    # create small temp table with ids (unique name)
    suffix = ''.join(random.choices(string.ascii_lowercase + string.digits, k=6))
    tmp_table = f"_tmp_wf_ids_{suffix}"
    full_tmp = f"dbo.{tmp_table}"
    execute(f"CREATE TABLE {full_tmp} (WindowFeaturesID INT NOT NULL PRIMARY KEY);")

    # insert ids in batches (VALUES style)
    for i in range(0, len(all_ids), insert_chunk):
        chunk = all_ids[i:i+insert_chunk]
        vals = ",".join(f"({int(x)})" for x in chunk)
        execute(f"INSERT INTO {full_tmp} (WindowFeaturesID) VALUES {vals};")

    # Aggregation over staging table (single query)
    sql_agg = f"""
    WITH cnt AS (
        SELECT f.WindowFeaturesID, f.DstPort, COUNT(*) AS cnt
        FROM Flows f
        JOIN {full_tmp} t ON f.WindowFeaturesID = t.WindowFeaturesID
        WHERE f.DstPort IS NOT NULL
        GROUP BY f.WindowFeaturesID, f.DstPort
    ),
    totals AS (
        SELECT WindowFeaturesID, SUM(cnt) AS tot
        FROM cnt
        GROUP BY WindowFeaturesID
    ),
    top1 AS (
        SELECT WindowFeaturesID, MAX(cnt) AS TopDstPortCount
        FROM cnt
        GROUP BY WindowFeaturesID
    ),
    port111 AS (
        SELECT f.WindowFeaturesID, SUM(CASE WHEN TRY_CAST(f.DstPort AS VARCHAR(32)) IN ('111','1110','1111') THEN 1 ELSE 0 END) AS ToPort111
        FROM Flows f
        JOIN {full_tmp} t ON f.WindowFeaturesID = t.WindowFeaturesID
        GROUP BY f.WindowFeaturesID
    ),
    entropy AS (
        SELECT c.WindowFeaturesID,
               SUM( - (CAST(c.cnt AS FLOAT)/t.tot) * LOG(NULLIF(CAST(c.cnt AS FLOAT)/t.tot, 0)) ) AS DstPortEntropy
        FROM cnt c
        JOIN totals t ON c.WindowFeaturesID = t.WindowFeaturesID
        GROUP BY c.WindowFeaturesID
    )
    SELECT
        t.WindowFeaturesID,
        ISNULL(top1.TopDstPortCount, 0) AS TopDstPortCount,
        ISNULL(port111.ToPort111, 0) AS ToPort111,
        ISNULL(entropy.DstPortEntropy, 0.0) AS DstPortEntropy,
        ISNULL(t.tot, 0) AS TotalDstPortFlows
    FROM totals t
    LEFT JOIN top1 ON top1.WindowFeaturesID = t.WindowFeaturesID
    LEFT JOIN port111 ON port111.WindowFeaturesID = t.WindowFeaturesID
    LEFT JOIN entropy ON entropy.WindowFeaturesID = t.WindowFeaturesID
    ORDER BY t.WindowFeaturesID
    """
    rows = read_query(sql_agg)
    execute(f"DROP TABLE {full_tmp};")  # remove staging table

    if not rows:
        return pd.DataFrame(columns=["WindowFeaturesID","TopDstPortCount","ToPort111","DstPortEntropy","TotalDstPortFlows"])

    df_res = pd.DataFrame(rows)
    df_res["WindowFeaturesID"] = df_res["WindowFeaturesID"].astype(int)
    df_res["TopDstPortCount"] = pd.to_numeric(df_res["TopDstPortCount"], errors="coerce").fillna(0).astype(int)
    df_res["ToPort111"] = pd.to_numeric(df_res["ToPort111"], errors="coerce").fillna(0).astype(int)
    df_res["DstPortEntropy"] = pd.to_numeric(df_res["DstPortEntropy"], errors="coerce").fillna(0.0)
    df_res["TotalDstPortFlows"] = pd.to_numeric(df_res["TotalDstPortFlows"], errors="coerce").fillna(0).astype(int)
    return df_res

# ---------------- Feature engineering ----------------
def compute_features(df):
    # Ensure base numerics
    for c in ["FlowCount", "Pps", "Bps", "EntropySrcIP", "EntropyDstIP", "TopUdpRatio", "SynRatio"]:
        df[c] = pd.to_numeric(df.get(c, 0.0), errors="coerce").fillna(0.0)

    df["FlowCount"] = df["FlowCount"].astype(float)
    # FlowCount z-score
    fc_mean = df["FlowCount"].mean() if not df["FlowCount"].isna().all() else 0.0
    fc_std = df["FlowCount"].std(ddof=0)
    if pd.isna(fc_std) or fc_std == 0:
        fc_std = 1.0
    df["FlowCount_z"] = (df["FlowCount"] - fc_mean) / fc_std

    # logs
    df["LogFlowCount"] = np.log1p(df["FlowCount"].clip(lower=0))
    df["LogBps"] = np.log1p(df["Bps"].clip(lower=0))
    df["LogPps"] = np.log1p(df["Pps"].clip(lower=0))

    # bytes per packet (Bps / Pps)
    df["bytes_per_pkt"] = 0.0
    mask = (df["Pps"] > 0) & (df["Bps"] >= 0)
    df.loc[mask, "bytes_per_pkt"] = df.loc[mask, "Bps"] / df.loc[mask, "Pps"]

    # sort by time for rolling
    df = df.sort_values("WindowStart").reset_index(drop=True)

    # Rolling stats for Bps and Pps and FlowCount
    # Map rolling outputs to expected final column names
    df["RollingMeanBps"] = df["Bps"].rolling(window=ROLLING_WINDOW, min_periods=1).mean().fillna(0.0)
    df["RollingStdBps"] = df["Bps"].rolling(window=ROLLING_WINDOW, min_periods=1).std().fillna(0.0)

    df["FlowCount_roll_max"] = df["FlowCount"].rolling(window=ROLLING_WINDOW, min_periods=1).max().fillna(0.0)
    df["FlowCount_roll_median"] = df["FlowCount"].rolling(window=ROLLING_WINDOW, min_periods=1).median().fillna(0.0)

    # percentiles for Bps and Pps
    df["Bps_roll_pct_10"] = df["Bps"].rolling(window=ROLLING_WINDOW, min_periods=1).apply(lambda x: np.percentile(x, 10) if len(x) else 0.0).fillna(0.0)
    df["Bps_roll_pct_50"] = df["Bps"].rolling(window=ROLLING_WINDOW, min_periods=1).apply(lambda x: np.percentile(x, 50) if len(x) else 0.0).fillna(0.0)
    df["Bps_roll_pct_90"] = df["Bps"].rolling(window=ROLLING_WINDOW, min_periods=1).apply(lambda x: np.percentile(x, 90) if len(x) else 0.0).fillna(0.0)

    df["Pps_roll_pct_10"] = df["Pps"].rolling(window=ROLLING_WINDOW, min_periods=1).apply(lambda x: np.percentile(x, 10) if len(x) else 0.0).fillna(0.0)
    df["Pps_roll_pct_50"] = df["Pps"].rolling(window=ROLLING_WINDOW, min_periods=1).apply(lambda x: np.percentile(x, 50) if len(x) else 0.0).fillna(0.0)
    df["Pps_roll_pct_90"] = df["Pps"].rolling(window=ROLLING_WINDOW, min_periods=1).apply(lambda x: np.percentile(x, 90) if len(x) else 0.0).fillna(0.0)

    # ratios and derived
    df["EntropyRatio"] = df["EntropySrcIP"] / df["EntropyDstIP"].replace(0, 1e-9)
    df["Pps_Bps_ratio"] = df["Pps"] / df["Bps"].replace(0, 1e-9)
    df["Syn_per_pps"] = df["SynRatio"] / df["Pps"].replace(0, 1e-9)

    # Distinct ratios
    df["DistinctDstPort_ratio"] = df.apply(lambda r: r.get("DistinctDstPorts", 0) / (r.get("FlowCount", 0) + 1e-9), axis=1)
    df["DistinctSrcIP_ratio"] = df.apply(lambda r: r.get("DistinctSrcIPs", 0) / (r.get("FlowCount", 0) + 1e-9), axis=1)

    # flags fractions (expect SynFlags/AckFlags/RstFlags present after merge)
    df["FlagsSynFrac"] = df.apply(lambda r: (r.get("SynFlags", 0) / r.get("TotalFlows", 1)) if r.get("TotalFlows", 0) > 0 else 0.0, axis=1)
    df["FlagsAckFrac"] = df.apply(lambda r: (r.get("AckFlags", 0) / r.get("TotalFlows", 1)) if r.get("TotalFlows", 0) > 0 else 0.0, axis=1)
    df["FlagsRstFrac"] = df.apply(lambda r: (r.get("RstFlags", 0) / r.get("TotalFlows", 1)) if r.get("TotalFlows", 0) > 0 else 0.0, axis=1)

    # FracToTopDstPort / FracToPort111 if present
    df["FracToTopDstPort"] = df.apply(lambda r: (r.get("TopDstPortCount", 0) / (r.get("TotalDstPortFlows", 0) + 1e-9)) if r.get("TotalDstPortFlows", 0) > 0 else 0.0, axis=1)
    df["FracToPort111"] = df.apply(lambda r: (r.get("ToPort111", 0) / (r.get("TotalDstPortFlows", 0) + 1e-9)) if r.get("TotalDstPortFlows", 0) > 0 else 0.0, axis=1)

    # cleanup infinities / NaNs
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df

# ---------------- Merge and prepare ----------------
def merge_proto_and_ports_and_flags(df):
    df_proto = load_proto_and_flag_counts()
    df_port = load_dst_port_stats_staging(df, insert_chunk=300)

    if not df_proto.empty:
        df = df.merge(df_proto, how="left", on="WindowFeaturesID")
    else:
        # ensure proto fields exist with defaults
        for c in ["UDPCount","TCPCount","SynFlags","AckFlags","RstFlags","TotalFlows","DistinctSrcPorts","DistinctDstPorts","DistinctSrcIPs","DistinctDstIPs"]:
            df[c] = df.get(c, 0)

    if not df_port.empty:
        df = df.merge(df_port, how="left", on="WindowFeaturesID")
    else:
        for c in ["TopDstPortCount","ToPort111","DstPortEntropy","TotalDstPortFlows"]:
            df[c] = df.get(c, 0)

    # canonical names for flag counts
    df["FlagsSynCount"] = df.get("SynFlags", 0)
    df["FlagsAckCount"] = df.get("AckFlags", 0)
    df["FlagsRstCount"] = df.get("RstFlags", 0)

    # packet ratios
    df["UdpPacketRatio"] = df.apply(lambda r: (r.get("UDPCount", 0) / r.get("TotalFlows", 1)) if r.get("TotalFlows", 0) > 0 else 0.0, axis=1)
    df["TcpPacketRatio"] = df.apply(lambda r: (r.get("TCPCount", 0) / r.get("TotalFlows", 1)) if r.get("TotalFlows", 0) > 0 else 0.0, axis=1)

    # ensure integer columns are integer typed where reasonable
    int_cols = ["DistinctSrcPorts","DistinctDstPorts","DistinctSrcIPs","DistinctDstIPs","TopDstPortCount","TotalDstPortFlows"]
    for c in int_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    # float columns
    if "DstPortEntropy" in df.columns:
        df["DstPortEntropy"] = pd.to_numeric(df["DstPortEntropy"], errors="coerce").fillna(0.0)

    return df

# ---------------- Prepare rows and upsert ----------------
def prepare_rows_params(df, cols):
    rows = []
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r.get(c, None)
            # convert pandas timestamps to python datetimes for pyodbc
            if isinstance(v, (pd.Timestamp,)):
                vals.append(v.to_pydatetime())
            else:
                vals.append(None if pd.isna(v) else v)
        rows.append(tuple(vals))
    return rows

def upsert_to_sql(df):
    """
    Simple upsert implemented as: DELETE WHERE id IN (...) + INSERT batch.
    Uses executemany via db_client.execute which supports batch lists.
    """
    print("Writing extended features to SQL (batched)...")
    insert_cols_escaped = [f"[{c}]" for c in final_cols]
    placeholders = ", ".join(["?"] * len(final_cols))
    insert_sql = f"""
    INSERT INTO dbo.{OUTPUT_TABLE} ({','.join(insert_cols_escaped)}) VALUES ({placeholders})
    """

    total_rows = len(df)
    for start in range(0, total_rows, BATCH_SIZE_INSERT):
        batch = df.iloc[start:start + BATCH_SIZE_INSERT]
        if batch.empty:
            continue
        ids = [int(x) for x in batch["WindowFeaturesID"].tolist() if not pd.isna(x)]
        if not ids:
            continue
        del_placeholders = ",".join(["?"] * len(ids))
        del_sql = f"DELETE FROM dbo.{OUTPUT_TABLE} WHERE [WindowFeaturesID] IN ({del_placeholders})"
        execute(del_sql, ids)

        params = prepare_rows_params(batch, final_cols)
        execute(insert_sql, params)
    print("Upsert completed.")

# ---------------- Main ----------------
def main():
    t0 = time.time()
    print("Loading WindowFeatures...")
    df = load_windowfeatures()
    if df.empty:
        print("No WindowFeatures rows found. Exiting.")
        return
    print(f"Loaded {len(df)} windows")

    print("Merging protocol/flag counts and dst-port stats...")
    df = merge_proto_and_ports_and_flags(df)

    print("Computing derived features...")
    df = compute_features(df)

    # ensure final columns exist
    for c in final_cols:
        if c not in df.columns:
            df[c] = None

    df_final = df[final_cols].copy()

    create_output_table()
    upsert_to_sql(df_final)

    print("Done. Time elapsed: {:.1f}s. Rows processed: {}".format(time.time() - t0, len(df_final)))
    print("Sample:", df_final.head(3).to_dict(orient='records'))

if __name__ == "__main__":
    main()
