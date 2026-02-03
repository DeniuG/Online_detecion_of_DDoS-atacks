import os
import re
import numpy as np
import pandas as pd

from db_client import read_query, execute

# --- Конфигурация ---
CSV_FILE = "/data/03-11.csv"   # путь к CSV
CHUNK_SIZE = 400_000
TARGET_TABLE = "dbo.Flows"
BATCH_SIZE = 10_000

# TCP флаги по битовым маскам
TCP_FLAGS = {
    0x01: "FIN",
    0x02: "SYN",
    0x04: "RST",
    0x08: "PSH",
    0x10: "ACK",
    0x20: "URG",
    0x40: "ECE",
    0x80: "CWR"
}

# Канонические соответствия имён колонок CSV -> ожидаемые имена
CANONICAL_COLS = {
    "flowid": "Flow ID",
    "timestamp": "Timestamp",
    "sourceip": "Source IP",
    "destinationip": "Destination IP",
    "protocol": "Protocol",
    "sourceport": "Source Port",
    "destinationport": "Destination Port",
    "totalfwdpackets": "Total Fwd Packets",
    "totalbackwardpackets": "Total Backward Packets",
    "flowduration": "Flow Duration",
    "totallengthoffwdpackets": "Total Length of Fwd Packets",
    "totallengthofbwdpackets": "Total Length of Bwd Packets",
    "fwdheaderlength": "Fwd Header Length",
    "simillarhttp": "SimillarHTTP",
    "label": "Label",
    "flags": "Flags",
    "tcp.flags": "Flags",
    "tcp_flags": "Flags",
    "flags_dec": "Flags",
    "flagsdecimal": "Flags",
}

def normalize_name(name: str) -> str:
    if name is None:
        return ""
    s = str(name).replace("\ufeff", "").replace("\xa0", " ").strip().lower()
    s = re.sub(r'[^a-z0-9]', '', s)
    return s

def build_canonical_map():
    m = {k: v for k, v in CANONICAL_COLS.items()}
    # добавляем вариации
    extras = {
        normalize_name("total lenngth of fwd packets"): "Total Length of Fwd Packets",
        normalize_name("flow duration"): "Flow Duration",
        normalize_name("fwd header length.1"): "Fwd Header Length",
    }
    m.update(extras)
    return m

CANONICAL_MAP = build_canonical_map()

def fix_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        col: CANONICAL_MAP.get(normalize_name(col),
                               str(col).replace("\ufeff", "").replace("\xa0", " ").strip())
        for col in df.columns
    }
    df = df.rename(columns=rename)
    return df.loc[:, ~df.columns.duplicated()]

def find_col(df: pd.DataFrame, target: str):
    if not target:
        return None
    target_norm = normalize_name(target)
    for c in df.columns:
        if normalize_name(c) == target_norm:
            return c
    for c in df.columns:
        if target_norm in normalize_name(c):
            return c
    return None

def safe_num(df: pd.DataFrame, col_name: str):
    col = find_col(df, col_name)
    if col is None:
        return pd.Series([np.nan] * len(df), index=df.index)
    return pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")

def parse_flag_value(val):
    """Парсит значение флагов в 8-битную маску."""
    if val is None:
        return 0
    s = str(val).strip()
    if s == "":
        return 0
    # Попытка int (поддерживает 0x... благодаря base=0 в int)
    try:
        v = int(s, 0)
        return int(v & 0xFF)
    except Exception:
        pass
    up = s.upper()
    parts = re.split(r'[,\|\s;/\+]+', up)
    mask = 0
    for p in parts:
        if not p:
            continue
        if "FIN" in p or p == "F": mask |= 0x01
        if "SYN" in p or p == "S": mask |= 0x02
        if "RST" in p or p == "R": mask |= 0x04
        if "PSH" in p or p == "P": mask |= 0x08
        if "ACK" in p or p == "A": mask |= 0x10
        if "URG" in p or p == "U": mask |= 0x20
        if "ECE" in p or p == "E": mask |= 0x40
        if "CWR" in p or p == "C" or "CWE" in p: mask |= 0x80
        # комбинированные короткие записи, например "FSAP"
        if len(p) > 1 and all(ch in "FSRAPUECWA" for ch in p):
            if "F" in p: mask |= 0x01
            if "S" in p: mask |= 0x02
            if "R" in p: mask |= 0x04
            if "P" in p: mask |= 0x08
            if "A" in p: mask |= 0x10
            if "U" in p: mask |= 0x20
            if "E" in p: mask |= 0x40
            if "C" in p: mask |= 0x80
    return mask

def is_likely_bitmask_series(s: pd.Series, sample_n: int = 500) -> bool:
    s = s.dropna().astype(str).str.strip()
    if s.empty:
        return False
    sample = s.head(sample_n).unique()
    # hex-представления
    if any(re.search(r'0x[0-9a-fA-F]+', v) for v in sample if v):
        return True
    # числовые значения >1 или более двух уникальных значений (не только 0/1)
    nums = [v for v in sample if re.match(r'^[+-]?\d+$', v)]
    for n in nums:
        try:
            if int(n) > 1:
                return True
        except Exception:
            pass
    uniq = set([u for u in sample if u != ""])
    if len(uniq) > 2 and not uniq.issubset({"0", "1"}):
        return True
    # комбинированные буквенные строки
    if any(re.search(r'[FSRAPUEC]{1,}', v) and len(v) > 1 for v in sample if v):
        return True
    return False

def choose_flag_column(chunk: pd.DataFrame):
    """Выбирает наиболее подходящий столбец для флагов."""
    candidates = [c for c in chunk.columns if 'flag' in normalize_name(c) or ('tcp' in normalize_name(c) and 'flag' in normalize_name(c))]
    for extra in ["flags", "tcp.flags", "tcp_flags", "flags_dec", "flagsdecimal"]:
        col = find_col(chunk, extra)
        if col and col not in candidates:
            candidates.append(col)
    # попробовать кандидатов на предмет битовой маски
    for c in candidates:
        try:
            if is_likely_bitmask_series(chunk[c]):
                return c
        except Exception:
            continue
    # fallback: точный 'Flags'
    exact = [c for c in chunk.columns if normalize_name(c) == "flags"]
    return exact[0] if exact else None

def normalize_chunk(chunk: pd.DataFrame, window_features_id: int = 0):
    """Преобразует загруженный чанк в таблицу соответствующую столбцам Flows."""
    chunk = fix_columns(chunk)
    chunk = chunk.dropna(how="all")
    if chunk.empty:
        return pd.DataFrame()

    # Время
    ts_col = find_col(chunk, "Timestamp")
    chunk["Timestamp"] = pd.to_datetime(chunk[ts_col], errors="coerce") if ts_col else pd.NaT

    out = pd.DataFrame(index=chunk.index)
    out["WindowFeaturesID"] = window_features_id
    out["Ts"] = chunk["Timestamp"]
    out["SrcIP"] = chunk[find_col(chunk, "Source IP")].astype(str).str.strip()
    out["DstIP"] = chunk[find_col(chunk, "Destination IP")].astype(str).str.strip()
    # Protocol в исходном коде был числовым; оставим как строку, если исходные значения строковые
    proto_col = find_col(chunk, "Protocol")
    out["Protocol"] = chunk[proto_col].astype(str).str.strip() if proto_col else np.nan
    out["SrcPort"] = safe_num(chunk, "Source Port")
    out["DstPort"] = safe_num(chunk, "Destination Port")
    out["Packets"] = safe_num(chunk, "Total Fwd Packets").fillna(0) + safe_num(chunk, "Total Backward Packets").fillna(0)
    out["Duration_ms"] = safe_num(chunk, "Flow Duration")
    out["Label"] = chunk[find_col(chunk, "Label")].astype(str).fillna("Unknown")
    out["Bytes"] = safe_num(chunk, "Total Length of Fwd Packets").fillna(0) + safe_num(chunk, "Total Length of Bwd Packets").fillna(0)

    # Flags
    flags_col = choose_flag_column(chunk)
    if flags_col:
        raw = chunk[flags_col].fillna("")
        # если столбец выглядит как булев/0-1, попробуем собрать из отдельных счётчиков
        sample_nums = pd.to_numeric(chunk[flags_col].dropna().astype(str).str.strip(), errors="coerce")
        unique_nums = set(sample_nums.dropna().unique()) if not sample_nums.empty else set()
        if unique_nums and unique_nums.issubset({0,1}) and any(find_col(chunk, name) for name in [
            "FIN Flag Count","SYN Flag Count","RST Flag Count","PSH Flag Count","ACK Flag Count","URG Flag Count",
            "Fwd PSH Flags","Bwd PSH Flags","Fwd URG Flags","Bwd URG Flags","ECE Flag Count","CWR Flag Count"
        ]):
            # собрать по отдельным счётчикам
            def get_flag_series(names):
                for n in names:
                    c = find_col(chunk, n)
                    if c:
                        return safe_num(chunk, c).fillna(0)
                return pd.Series(0, index=chunk.index)

            fin = (get_flag_series(["FIN Flag Count"]) > 0).astype(int)
            syn = (get_flag_series(["SYN Flag Count"]) > 0).astype(int)
            rst = (get_flag_series(["RST Flag Count"]) > 0).astype(int)
            psh = ((get_flag_series(["PSH Flag Count"]) + get_flag_series(["Fwd PSH Flags"]) + get_flag_series(["Bwd PSH Flags"])) > 0).astype(int)
            ack = (get_flag_series(["ACK Flag Count"]) > 0).astype(int)
            urg = ((get_flag_series(["URG Flag Count"]) + get_flag_series(["Fwd URG Flags"]) + get_flag_series(["Bwd URG Flags"])) > 0).astype(int)
            ece = (get_flag_series(["ECE Flag Count"]) > 0).astype(int)
            cwr = (get_flag_series(["CWE Flag Count", "CWR Flag Count"]) > 0).astype(int)

            out["Flags"] = (fin * 0x01 + syn * 0x02 + rst * 0x04 + psh * 0x08 +
                            ack * 0x10 + urg * 0x20 + ece * 0x40 + cwr * 0x80).astype("int16")
        else:
            out["Flags"] = raw.apply(parse_flag_value).astype("int16")
    else:
        # Если столбец с флагами отсутствует — пробуем собрать из отдельных счётчиков
        def get_flag_series(names):
            for n in names:
                c = find_col(chunk, n)
                if c:
                    return safe_num(chunk, c).fillna(0)
            return pd.Series(0, index=chunk.index)

        fin = (get_flag_series(["FIN Flag Count"]) > 0).astype(int)
        syn = (get_flag_series(["SYN Flag Count"]) > 0).astype(int)
        rst = (get_flag_series(["RST Flag Count"]) > 0).astype(int)
        psh = ((get_flag_series(["PSH Flag Count"]) + get_flag_series(["Fwd PSH Flags"]) + get_flag_series(["Bwd PSH Flags"])) > 0).astype(int)
        ack = (get_flag_series(["ACK Flag Count"]) > 0).astype(int)
        urg = ((get_flag_series(["URG Flag Count"]) + get_flag_series(["Fwd URG Flags"]) + get_flag_series(["Bwd URG Flags"])) > 0).astype(int)
        ece = (get_flag_series(["ECE Flag Count"]) > 0).astype(int)
        cwr = (get_flag_series(["CWE Flag Count", "CWR Flag Count"]) > 0).astype(int)

        out["Flags"] = (fin * 0x01 + syn * 0x02 + rst * 0x04 + psh * 0x08 +
                        ack * 0x10 + urg * 0x20 + ece * 0x40 + cwr * 0x80).astype("int16")

    # Упорядочим колонки в том виде, в каком ожидает таблица Flows (без FlowID — оно создаётся в БД)
    ordered_cols = [
        "WindowFeaturesID", "Ts", "SrcIP", "DstIP",
        "Protocol", "SrcPort", "DstPort", "Packets",
        "Duration_ms", "Label", "Bytes", "Flags"
    ]
    for c in ordered_cols:
        if c not in out.columns:
            out[c] = np.nan

    return out[ordered_cols]

def batch_insert_csv():
    """Читает CSV чанками, нормализует и загружает в таблицу Flows."""
    if not os.path.exists(CSV_FILE):
        print(f"Файл не найден: {CSV_FILE}")
        return

    total_inserted = 0
    reader = pd.read_csv(CSV_FILE, chunksize=CHUNK_SIZE, low_memory=False, encoding="utf-8", on_bad_lines="skip")

    insert_sql = f"""
    INSERT INTO {TARGET_TABLE}
    (WindowFeaturesID, Ts, SrcIP, DstIP, Protocol,
     SrcPort, DstPort, Packets, Duration_ms, Label, Bytes, Flags)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    for idx, chunk in enumerate(reader, start=1):
        print(f"Обрабатывается чанк #{idx} ({len(chunk)} строк)...")
        df = normalize_chunk(chunk, window_features_id=0)
        if df.empty:
            print("Чанк пуст — пропуск.")
            continue

        # Подготовка параметров для executemany — конвертация NaN -> None
        params = []
        for row in df.itertuples(index=False, name=None):
            row_converted = tuple((None if (isinstance(v, float) and np.isnan(v)) else v) for v in row)
            params.append(row_converted)

        # Разбиваем на партии для экономии памяти и размера транзакции
        for start in range(0, len(params), BATCH_SIZE):
            batch = params[start:start + BATCH_SIZE]
            execute(insert_sql, batch)
            total_inserted += len(batch)
        print(f"Вставлено из чанка #{idx}: {len(params)}. Всего: {total_inserted}")

    print(f"Готово. Всего вставлено: {total_inserted}")

if __name__ == "__main__":
    batch_insert_csv()