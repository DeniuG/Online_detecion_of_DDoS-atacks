import pandas as pd
import numpy as np
import math
import uuid
import time
from datetime import timedelta, datetime
from tqdm import tqdm
from scipy.stats import entropy as scipy_entropy
from sqlalchemy import create_engine
from db_client import connect, read_query, execute

CHUNK_HOURS = 1
INSERT_BATCH = 5000
FLOWS_TABLE = "Flows"
WF_TABLE = "WindowFeatures"
HAS_FLAGS = True
WINDOW_SECONDS = 0.25

ENGINE = create_engine(
    "mssql+pyodbc://",
    creator=connect,
    connect_args={"timeout": 60, "ConnectionTimeout": 60}
)


def numpy_entropy_from_counts(counts):
    counts = np.array(counts, dtype=float)
    total = counts.sum()
    if total <= 0:
        return 0.0
    return float(scipy_entropy(counts, base=2))


def ensure_native_tuple(row):
    conv = []
    for v in row:
        if isinstance(v, (np.integer, np.int64, np.int32)):
            conv.append(int(v))
        elif isinstance(v, (np.floating, np.float64, np.float32)):
            conv.append(float(v))
        else:
            conv.append(v)
    return tuple(conv)


def get_min_max_timestamp():
    rows = read_query(f"SELECT MIN(Ts) AS MinTs, MAX(Ts) AS MaxTs FROM {FLOWS_TABLE}")
    if not rows or rows[0]["MinTs"] is None:
        raise ValueError("Flows table is empty or Ts not found.")
    min_ts = pd.to_datetime(rows[0]["MinTs"])
    max_ts = pd.to_datetime(rows[0]["MaxTs"])
    return min_ts.to_pydatetime(), max_ts.to_pydatetime()


def get_max_wfid():
    rows = read_query(f"SELECT MAX(WindowFeaturesID) AS MaxWFID FROM {WF_TABLE}")
    if not rows or rows[0]["MaxWFID"] is None:
        return 0
    return int(rows[0]["MaxWFID"])


def sql_aggregated_query(has_flags=True, window_ms=None):
    if window_ms is None:
        window_ms = int(WINDOW_SECONDS * 1000)
    if window_ms <= 0:
        raise ValueError("window_ms must be > 0")

    syn_count = "0 AS SynCount"
    if has_flags:
        syn_count = """
            SUM(
                CASE WHEN LTRIM(RTRIM(Protocol)) = '6' AND (Flags & 2) = 2 THEN 1 ELSE 0 END
            ) AS SynCount
        """

    base_date = '2018-11-01'
    return f"""
        SELECT 
            WindowStart,
            SrcIP, DstIP, Protocol, Label AS LabelVal,
            COUNT(1) AS FlowRows,
            SUM(ISNULL(Packets, 0)) AS PacketsSum,
            SUM(ISNULL(Bytes, 0)) AS BytesSum,
            {syn_count}
        FROM (
            SELECT
                DATEADD(
                    millisecond,
                    CONVERT(BIGINT,
                        (DATEDIFF_BIG(millisecond, '{base_date}', f.[Ts]) / {int(window_ms)}) * {int(window_ms)}
                    ),
                    '{base_date}'
                ) AS WindowStart,
                f.SrcIP,
                f.DstIP,
                f.Protocol,
                f.Label,
                f.Packets,
                f.Bytes,
                f.Flags
            FROM {FLOWS_TABLE} AS f
            WHERE f.[Ts] >= ? AND f.[Ts] < ?
        ) AS Sub
        GROUP BY 
            WindowStart, SrcIP, DstIP, Protocol, Label
    """


def _ts_to_millis_from_pd(ts):
    return int(pd.to_datetime(ts).value // 10**6)


def _millis_to_dt(ms):
    return datetime.utcfromtimestamp(ms / 1000.0)


def _fmt_dt_for_sql(dt):
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def bulk_insert_wf_temp_and_commit(rows):
    """
    Вставляет коллекцию окон в временную таблицу, затем:
     - вставляет новые строки в WindowFeatures (без WindowFeaturesID),
     - возвращает сопоставление (WindowFeaturesID, WindowStart, WindowEnd) для ВСЕХ окон в temp.
    Возвращаемый список содержит кортежы (int id, datetime start, datetime end).
    """
    if not rows:
        return []

    temp_name = f"Temp_WF_Insert_{uuid.uuid4().hex}"
    # Создаём временную (временную, но постоянную в схеме) таблицу с уникальным именем
    create_sql = f"""
        CREATE TABLE {temp_name} (
            WindowStart DATETIME2(6) NOT NULL,
            WindowEnd DATETIME2(6) NOT NULL,
            FlowCount INT NULL,
            Pps FLOAT NULL,
            Bps FLOAT NULL,
            EntropySrcIP FLOAT NULL,
            EntropyDstIP FLOAT NULL,
            TopUdpRatio FLOAT NULL,
            SynRatio FLOAT NULL,
            Label NVARCHAR(50) NULL
        )
    """
    execute(create_sql)

    insert_temp_sql = f"""
        INSERT INTO {temp_name}
        (WindowStart, WindowEnd, FlowCount, Pps, Bps, EntropySrcIP, EntropyDstIP, TopUdpRatio, SynRatio, Label)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    cleaned = [ensure_native_tuple(r) for r in rows]
    execute(insert_temp_sql, cleaned)

    # Вставляем только тех, у кого ещё нет записей в WF с такими границами
    insert_wf_sql = f"""
        INSERT INTO {WF_TABLE} (WindowStart, WindowEnd, FlowCount, Pps, Bps, EntropySrcIP, EntropyDstIP, TopUdpRatio, SynRatio, Label)
        SELECT t.WindowStart, t.WindowEnd, t.FlowCount, t.Pps, t.Bps, t.EntropySrcIP, t.EntropyDstIP, t.TopUdpRatio, t.SynRatio, t.Label
        FROM {temp_name} t
        WHERE NOT EXISTS (
            SELECT 1 FROM {WF_TABLE} wf
            WHERE wf.WindowStart = t.WindowStart AND wf.WindowEnd = t.WindowEnd
        )
    """
    execute(insert_wf_sql)

    # Получаем сопоставление id <-> окна (как для новых, так и для уже существовавших)
    map_rows = read_query(f"""
        SELECT wf.WindowFeaturesID AS WFID, wf.WindowStart AS WS, wf.WindowEnd AS WE
        FROM {WF_TABLE} wf
        INNER JOIN {temp_name} t
          ON wf.WindowStart = t.WindowStart AND wf.WindowEnd = t.WindowEnd
    """)

    # Удаляем временную таблицу
    execute(f"DROP TABLE {temp_name}")

    mapped = []
    for r in map_rows:
        mapped.append((int(r["WFID"]), pd.to_datetime(r["WS"]).to_pydatetime(), pd.to_datetime(r["WE"]).to_pydatetime()))
    return mapped


def update_flows_with_temp_table(window_data):
    """
    Принимает список кортежей (WindowFeaturesID, WindowStart, WindowEnd),
    создаёт временную таблицу-мэппер и делает set-based UPDATE для Flows.
    """
    if not window_data:
        return

    temp_table = f"Temp_WindowUpdate_{uuid.uuid4().hex}"
    execute(f"""
        CREATE TABLE {temp_table} (
            WindowFeaturesID INT NOT NULL,
            WindowStart DATETIME2(6) NOT NULL,
            WindowEnd DATETIME2(6) NOT NULL
        )
    """)

    insert_sql = f"INSERT INTO {temp_table} (WindowFeaturesID, WindowStart, WindowEnd) VALUES (?, ?, ?)"
    cleaned = [ensure_native_tuple(w) for w in window_data]
    execute(insert_sql, cleaned)

    # Индексы ускоряют обновление на больших объёмах
    try:
        execute(f"CREATE INDEX IX_{temp_table}_WindowStart ON {temp_table} (WindowStart)")
        execute(f"CREATE INDEX IX_{temp_table}_WindowEnd ON {temp_table} (WindowEnd)")
    except Exception:
        pass

    update_sql = f"""
        UPDATE f
        SET f.WindowFeaturesID = t.WindowFeaturesID
        FROM {FLOWS_TABLE} f
        INNER JOIN {temp_table} t
            ON f.Ts >= t.WindowStart AND f.Ts < t.WindowEnd
        WHERE (f.WindowFeaturesID = 0 OR f.WindowFeaturesID IS NULL)
    """
    t0 = time.time()
    execute(update_sql)
    print(f"[DBG] set-based update_flows_with_temp_table done in {time.time() - t0:.2f}s")

    execute(f"DROP TABLE {temp_table}")


def process_chunk_and_write(chunk_start, chunk_end, _current_wfid_placeholder=None):
    """
    Обрабатывает один временной чанк:
     - читает агрегатные строки из Flows,
     - аккумулирует метрики по aligned window,
     - создаёт записи в WindowFeatures (через временную таблицу),
     - получает сопоставленные WindowFeaturesID и обновляет Flows.
    Возвращает обновлённый max WindowFeaturesID (опционально, может использоваться как контроль).
    """
    window_ms = int(WINDOW_SECONDS * 1000)
    query = sql_aggregated_query(HAS_FLAGS, window_ms=window_ms)
    print(f"[DBG] process_chunk_and_write START for {chunk_start} -> {chunk_end}")
    t0_chunk = time.time()

    window_results = {}
    conn = ENGINE.raw_connection()
    cursor = conn.cursor()
    cursor.execute(query, (chunk_start, chunk_end))
    cols = [c[0] for c in cursor.description]

    # Читаем порционно, переводим в DataFrame и аккумулируем
    while True:
        rows = cursor.fetchmany(100000)
        if not rows:
            break
        df = pd.DataFrame.from_records(rows, columns=cols)
        if df.empty:
            continue

        df["WindowStart"] = pd.to_datetime(df["WindowStart"], errors="coerce").dt.floor(f"{window_ms}ms")
        df.dropna(subset=["WindowStart"], inplace=True)
        df["Protocol"] = df["Protocol"].astype(str).str.strip().replace({"6": 6, "17": 17}).fillna(0).astype(int)
        if "SynCount" not in df.columns:
            df["SynCount"] = 0

        for ws, g in df.groupby("WindowStart", sort=True):
            key_ms = _ts_to_millis_from_pd(ws)
            acc = window_results.get(key_ms, {
                "total_flows": 0, "total_packets": 0, "total_bytes": 0,
                "srcip_counts": {}, "dstip_counts": {}, "udp_flows": 0,
                "tcp_flows": 0, "syn_flows": 0, "label_counts": {}
            })
            acc["total_flows"] += int(g["FlowRows"].sum())
            acc["total_packets"] += int(g["PacketsSum"].sum())
            acc["total_bytes"] += int(g["BytesSum"].sum())

            udp_mask = g["Protocol"] == 17
            tcp_mask = g["Protocol"] == 6
            syn_mask = (g["Protocol"] == 6) & (g["SynCount"] > 0)

            acc["udp_flows"] += int(g.loc[udp_mask, "FlowRows"].sum())
            acc["tcp_flows"] += int(g.loc[tcp_mask, "FlowRows"].sum())
            acc["syn_flows"] += int(g.loc[syn_mask, "FlowRows"].sum())

            for srcip, cnt in zip(g["SrcIP"], g["FlowRows"]):
                if pd.notna(srcip):
                    acc["srcip_counts"][str(srcip)] = acc["srcip_counts"].get(str(srcip), 0) + int(cnt)

            for dstip, cnt in zip(g["DstIP"], g["FlowRows"]):
                if pd.notna(dstip):
                    acc["dstip_counts"][str(dstip)] = acc["dstip_counts"].get(str(dstip), 0) + int(cnt)

            for lab, cnt in zip(g["LabelVal"], g["FlowRows"]):
                if pd.notna(lab):
                    acc["label_counts"][str(lab)] = acc["label_counts"].get(str(lab), 0) + int(cnt)

            window_results[key_ms] = acc

    cursor.close()
    conn.commit()
    conn.close()

    # Выравнивание: добавим пустые окна внутри чанка, чтобы сетка была непрерывной
    base_date_str = '2018-11-01'
    base_ms = _ts_to_millis_from_pd(pd.to_datetime(base_date_str))
    chunk_start_ms = _ts_to_millis_from_pd(pd.to_datetime(chunk_start))
    chunk_end_ms = _ts_to_millis_from_pd(pd.to_datetime(chunk_end))

    offset_from_base = (chunk_start_ms - base_ms) % window_ms
    first_window_ms = chunk_start_ms - offset_from_base
    if first_window_ms < chunk_start_ms:
        first_window_ms += window_ms

    for ms in range(first_window_ms, chunk_end_ms, window_ms):
        if ms not in window_results:
            window_results[ms] = {
                "total_flows": 0, "total_packets": 0, "total_bytes": 0,
                "srcip_counts": {}, "dstip_counts": {}, "udp_flows": 0,
                "tcp_flows": 0, "syn_flows": 0, "label_counts": {}
            }

    sorted_windows = sorted(window_results.items(), key=lambda x: x[0])
    if not sorted_windows:
        print("[DBG] No windows found in chunk.")
        return get_max_wfid()

    # Получаем уже существующие окна в диапазоне, чтобы не дублировать вставки
    min_ws_ms = sorted_windows[0][0]
    max_ws_ms = sorted_windows[-1][0] + window_ms
    min_ws_dt = _millis_to_dt(min_ws_ms)
    max_ws_dt = _millis_to_dt(max_ws_ms)
    min_str = _fmt_dt_for_sql(min_ws_dt)
    max_str = _fmt_dt_for_sql(max_ws_dt)

    existing_rows = read_query(
        f"SELECT WindowStart FROM {WF_TABLE} "
        f"WHERE WindowStart >= '{min_str}' AND WindowStart < '{max_str}'"
    )
    existing_set = set()
    for r in existing_rows:
        try:
            existing_set.add(_ts_to_millis_from_pd(r["WindowStart"]))
        except Exception:
            pass

    # Формируем список строк для вставки (только новые)
    all_new_temp_rows = []
    for window_ms_key, acc in sorted_windows:
        if window_ms_key in existing_set:
            continue
        window_start_dt = _millis_to_dt(window_ms_key)
        window_end_dt = _millis_to_dt(window_ms_key + window_ms)

        total_flows = acc["total_flows"]
        total_packets = acc["total_packets"]
        total_bytes = acc["total_bytes"]

        Pps = total_packets / WINDOW_SECONDS if WINDOW_SECONDS > 0 else 0.0
        Bps = total_bytes / WINDOW_SECONDS if WINDOW_SECONDS > 0 else 0.0
        EntropySrcIP = numpy_entropy_from_counts(list(acc["srcip_counts"].values())) if acc["srcip_counts"] else 0.0
        EntropyDstIP = numpy_entropy_from_counts(list(acc["dstip_counts"].values())) if acc["dstip_counts"] else 0.0
        TopUdpRatio = acc["udp_flows"] / total_flows if total_flows > 0 else 0.0
        SynRatio = acc["syn_flows"] / acc["tcp_flows"] if acc["tcp_flows"] > 0 else 0.0
        Label = max(acc["label_counts"].items(), key=lambda x: x[1])[0] if acc["label_counts"] else None

        all_new_temp_rows.append((
            window_start_dt, window_end_dt, int(total_flows),
            float(Pps), float(Bps), float(EntropySrcIP), float(EntropyDstIP),
            float(TopUdpRatio), float(SynRatio), Label
        ))

    # Вставляем пакетами, получаем соответствия id -> window и обновляем Flows
    inserted_total = 0
    map_all = []  # будет содержать (WFID, WindowStart, WindowEnd)
    for start in range(0, len(all_new_temp_rows), INSERT_BATCH):
        batch = all_new_temp_rows[start:start + INSERT_BATCH]
        if not batch:
            continue
        mapped = bulk_insert_wf_temp_and_commit(batch)
        map_all.extend(mapped)
        inserted_total += len(batch)
        # После каждой пачки делаем обновление Flows (чтобы не накапливать большой объем маппинга)
        # Собираем данные для update_flows_with_temp_table: (wfid, ws, we)
        update_data = [(int(m[0]), m[1], m[2]) for m in mapped]
        if update_data:
            update_flows_with_temp_table(update_data)

    # В редком случае могли существовать окна, которые мы не вставляли, но они попадают в mapping
    # Соберём финальный список маппинга для всего диапазона (новые + существующие) и убедимся, что Flows обновлены
    # Получаем все WindowFeatures в диапазоне, чтобы гарантировать полное покрытие
    all_wf_rows = read_query(
        f"SELECT WindowFeaturesID AS WFID, WindowStart AS WS, WindowEnd AS WE FROM {WF_TABLE} "
        f"WHERE WindowStart >= '{min_str}' AND WindowStart < '{max_str}'"
    )
    final_map = []
    for r in all_wf_rows:
        try:
            final_map.append((int(r["WFID"]), pd.to_datetime(r["WS"]).to_pydatetime(), pd.to_datetime(r["WE"]).to_pydatetime()))
        except Exception:
            pass

    # Обновляем Flows для всех окон (добавим предохранитель: только для данного чанка интервала)
    update_flows_with_temp_table(final_map)

    print(f"[DBG] Finished chunk in {time.time() - t0_chunk:.2f}s: "
          f"attempted_new_windows={len(all_new_temp_rows)}, windows_present_in_db={len(all_wf_rows)}, "
          f"insert_batches={math.ceil(max(1, len(all_new_temp_rows))/INSERT_BATCH)}")
    return get_max_wfid()


def check_data_integrity():
    print("Checking data integrity...")
    rows = read_query(f"""
        SELECT 
            COUNT(*) AS total,
            SUM(CASE WHEN Ts IS NULL THEN 1 ELSE 0 END) AS null_ts,
            SUM(CASE WHEN Packets < 0 OR Bytes < 0 THEN 1 ELSE 0 END) AS invalid_values,
            COUNT(DISTINCT Protocol) AS unique_protocols
        FROM {FLOWS_TABLE}
    """)
    r = rows[0]
    print(f"Total: {r['total']:,}, Null Ts: {r['null_ts']}, Invalid: {r['invalid_values']}, Unique Protocols: {r['unique_protocols']}")
    unique = read_query(f"SELECT DISTINCT Protocol FROM {FLOWS_TABLE}")
    print("Unique Protocol values:", [u["Protocol"] for u in unique])


def main():
    print("Starting feature aggregation process...")
    try:
        min_ts, max_ts = get_min_max_timestamp()
        max_ts = max_ts + timedelta(microseconds=1)
        print(f"Data range: {min_ts} → {max_ts}")
    except Exception as e:
        print(f"Error getting min/max timestamp: {e}")
        return

    current_wfid = get_max_wfid()
    print(f"Starting WindowFeaturesID from: {current_wfid}")

    base = min_ts.replace(minute=0, second=0, microsecond=0)
    delta = timedelta(hours=CHUNK_HOURS)
    total_chunks = math.ceil((max_ts - base).total_seconds() / delta.total_seconds())
    print(f"Total chunks to consider (from {base}): {total_chunks}")

    pbar = tqdm(total=total_chunks, desc="Processing chunks")
    check_data_integrity()

    for i in range(total_chunks):
        chunk_start = base + i * delta
        chunk_end = min(chunk_start + delta, max_ts)
        if chunk_start >= chunk_end:
            pbar.update(1)
            continue

        print(f"\nChunk #{i+1}/{total_chunks}: Processing {chunk_start} → {chunk_end} ...")
        start_str = _fmt_dt_for_sql(chunk_start)
        end_str = _fmt_dt_for_sql(chunk_end)

        unassigned = read_query(f"""
            SELECT COUNT(*) AS c FROM {FLOWS_TABLE}
            WHERE [Ts] >= '{start_str}' AND [Ts] < '{end_str}'
              AND (WindowFeaturesID = 0 OR WindowFeaturesID IS NULL)
        """)[0]["c"]

        if unassigned == 0:
            print(f"  Skipping chunk #{i+1}: no unassigned flows")
            pbar.update(1)
            continue

        try:
            before_wfid = current_wfid
            current_wfid = process_chunk_and_write(chunk_start, chunk_end, current_wfid)
            print(f"  Finished chunk #{i+1}. New max WFID: {current_wfid} (delta {current_wfid - before_wfid})")
        except Exception as e:
            print(f"[ERROR] Error processing chunk #{i+1} ({chunk_start}→{chunk_end}): {e}")
        finally:
            pbar.update(1)

    pbar.close()
    print("Done.")


if __name__ == "__main__":
    main()
