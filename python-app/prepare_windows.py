import json
from datetime import datetime
import pandas as pd
from db_client import read_query

def fetch_recent_windows(limit=1000):
    q = f"""
    SELECT 
        WindowFeaturesID,
        WindowStart,
        WindowEnd,
        FlowCount,
        Pps,
        Bps,
        EntropySrcIP,
        EntropyDstIP,
        TopUdpRatio,
        SynRatio,
        UdpPacketRatio,
        TcpPacketRatio,
        DistinctSrcPorts,
        DistinctDstPorts,
        FlagsSynCount,
        FlagsAckCount,
        FlagsRstCount,
        RollingMeanBps,
        RollingStdBps,
        LogFlowCount,
        LogBps,
        LogPps,
        Label
    FROM dbo.WindowFeaturesExtended
    ORDER BY WindowStart DESC
    OFFSET 0 ROWS FETCH NEXT {int(limit)} ROWS ONLY
    """
    rows = read_query(q)
    if not rows:
        print("Нет данных в WindowFeaturesExtended")
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["WindowStart"] = pd.to_datetime(df["WindowStart"], errors="coerce")
    df["WindowEnd"] = pd.to_datetime(df["WindowEnd"], errors="coerce")
    print(f"Загружено {len(df)} строк из WindowFeaturesExtended")
    return df

def window_to_json(row):
    # Нормализуем/безопасно читаем значения
    def fnum(x, d=4):
        try:
            return round(float(x), d)
        except Exception:
            return 0.0
    def finit(x):
        try:
            return int(x)
        except Exception:
            return 0

    data = {
        "window_start": row["WindowStart"].isoformat() if pd.notna(row["WindowStart"]) else None,
        "window_end": row["WindowEnd"].isoformat() if pd.notna(row["WindowEnd"]) else None,
        "flow_count": finit(row.get("FlowCount", 0)),
        "pps": fnum(row.get("Pps", 0.0)),
        "bps": fnum(row.get("Bps", 0.0)),
        "entropy_srcip": fnum(row.get("EntropySrcIP", 0.0)),
        "entropy_dstip": fnum(row.get("EntropyDstIP", 0.0)),
        "top_udp_ratio": fnum(row.get("TopUdpRatio", 0.0)),
        "syn_ratio": fnum(row.get("SynRatio", 0.0)),
        "udp_packet_ratio": fnum(row.get("UdpPacketRatio", 0.0)),
        "tcp_packet_ratio": fnum(row.get("TcpPacketRatio", 0.0)),
        "distinct_src_ports": finit(row.get("DistinctSrcPorts", 0)),
        "distinct_dst_ports": finit(row.get("DistinctDstPorts", 0)),
        "flags_syn_count": finit(row.get("FlagsSynCount", 0)),
        "flags_ack_count": finit(row.get("FlagsAckCount", 0)),
        "flags_rst_count": finit(row.get("FlagsRstCount", 0)),
        "rolling_mean_bps": fnum(row.get("RollingMeanBps", 0.0)),
        "rolling_std_bps": fnum(row.get("RollingStdBps", 0.0)),
        "log_flow_count": fnum(row.get("LogFlowCount", 0.0)),
        "log_bps": fnum(row.get("LogBps", 0.0)),
        "log_pps": fnum(row.get("LogPps", 0.0)),
        "label": row.get("Label", "Unknown")
    }
    return json.dumps(data, ensure_ascii=False)

def validate_json_payload(payload: str):
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError as e:
        return False, f"JSON Decode Error: {e}"

    required_fields = ["window_start", "window_end", "flow_count", "pps", "bps", "entropy_srcip", "entropy_dstip"]
    for f in required_fields:
        if f not in obj or obj[f] is None:
            return False, f"Missing required field or null: {f}"

    # Validate datetimes
    try:
        datetime.fromisoformat(obj["window_start"])
        datetime.fromisoformat(obj["window_end"])
    except Exception:
        return False, "Invalid datetime format"

    # Numeric checks
    numeric_fields = ["flow_count", "pps", "bps", "entropy_srcip", "entropy_dstip", "udp_packet_ratio", "tcp_packet_ratio"]
    for nf in numeric_fields:
        try:
            float(obj.get(nf, 0))
        except Exception:
            return False, f"Invalid numeric value: {nf}"

    return True, "OK"

if __name__ == "__main__":
    df = fetch_recent_windows(limit=500)
    if df.empty:
        exit(0)
    df = df.drop_duplicates(subset=["WindowStart", "WindowEnd"])
    print("Конвертация окон в JSON и валидация...")
    for _, row in df.iterrows():
        js = window_to_json(row)
        ok, msg = validate_json_payload(js)
        if not ok:
            print("Ошибка валидации:", msg)
        else:
            print(js[:200], "...")