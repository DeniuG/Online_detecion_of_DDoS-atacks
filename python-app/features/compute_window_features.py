# features/compute_window_features.py
import logging
from typing import List, Tuple, Optional, Iterable, Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)

# Количество фич: набор заданный пользователем, но по умолчанию
# ВНИМАНИЕ: Label и LabelConfirmed НЕ включаются в X (чтобы избежать leakage).
DEFAULT_FEATURE_NAMES = [
    # базовые измерения (из WindowFeatures)
    "FlowCount", "Pps", "Bps", "EntropySrcIP", "EntropyDstIP", "TopUdpRatio", "SynRatio",
    # лейблы / подтверждения (по умолчанию не возвращаются как числовые фичи)
    "Label", "LabelConfirmed",
    # packet ratios / proto counts
    "UdpPacketRatio", "TcpPacketRatio", "UDPCount", "TCPCount", "TotalFlows",
    # distinct counts
    "DistinctSrcPorts", "DistinctDstPorts", "DistinctSrcIPs", "DistinctDstIPs",
    # flag counts
    "FlagsSynCount", "FlagsAckCount", "FlagsRstCount",
    # rolling / aggregate stats
    "RollingMeanBps", "RollingStdBps",
    # logs
    "LogFlowCount", "LogBps", "LogPps",
    "bytes_per_pkt",
    # zscore and rolling flow stats
    "FlowCount_z", "FlowCount_roll_max", "FlowCount_roll_median",
    # percentiles for Bps
    "Bps_roll_pct_10", "Bps_roll_pct_50", "Bps_roll_pct_90",
    # percentiles for Pps
    "Pps_roll_pct_10", "Pps_roll_pct_50", "Pps_roll_pct_90",
    # dst-port related
    "FracToTopDstPort", "FracToPort111", "DstPortEntropy", "TopDstPortCount", "TotalDstPortFlows",
    # ratios derived
    "DistinctDstPort_ratio", "DistinctSrcIP_ratio",
    "FlagsSynFrac", "FlagsAckFrac", "FlagsRstFrac",
    # additional derived ratios
    "EntropyRatio", "Pps_Bps_ratio", "Syn_per_pps",
    "ToPort111"
]

# feature names to RETURN in X (убираем метки)
FEATURE_NAMES_RETURN = [f for f in DEFAULT_FEATURE_NAMES if f not in ("Label", "LabelConfirmed")]

ROLLING_WINDOW = 5  # по умолчанию, можно переопределить


def _normalize_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    Нормализует имена колонок, добавляет отсутствующие колонки.
    Защищается от попадания числовых/агрегированных значений в Label: если Label имеет numeric dtype
    — мы его аннулируем (set None) и логируем примеры.
    """
    df = df.copy()

    # strip и lower для устойчивости; но сохраним оригинальные имена в мап
    orig_cols = list(df.columns)
    df.columns = [c.strip() for c in df.columns]

    # унифицируем разные регистры/варианты
    rename_map = {}
    lower_map = {c.lower(): c for c in df.columns}
    # label variants
    if 'label' in lower_map:
        rename_map[lower_map['label']] = 'Label'
    if 'labelconfirmed' in lower_map:
        rename_map[lower_map['labelconfirmed']] = 'LabelConfirmed'
    if 'label_confirmed' in lower_map:
        rename_map[lower_map['label_confirmed']] = 'LabelConfirmed'
    # wf id
    if 'wf_id' in lower_map and 'WindowFeaturesID' not in df.columns:
        rename_map[lower_map['wf_id']] = 'WindowFeaturesID'
    # windowstart/windowend
    if 'windowstart' in lower_map and 'WindowStart' not in df.columns:
        rename_map[lower_map['windowstart']] = 'WindowStart'
    if 'windowend' in lower_map and 'WindowEnd' not in df.columns:
        rename_map[lower_map['windowend']] = 'WindowEnd'

    if rename_map:
        df.rename(columns=rename_map, inplace=True)

    # now standard fill/creation like раньше (используем ваш код)
    # canonical id
    if "WindowFeaturesID" in df.columns:
        df["WindowFeaturesID"] = df["WindowFeaturesID"]
    elif "wf_id" in df.columns:
        df["WindowFeaturesID"] = df["wf_id"]
    else:
        df["WindowFeaturesID"] = pd.Series([None] * len(df), index=df.index)

    # timestamps
    if "WindowStart" in df.columns:
        df["WindowStart"] = pd.to_datetime(df["WindowStart"], errors="coerce")
    else:
        df["WindowStart"] = pd.Series([pd.NaT] * len(df), index=df.index)
    if "WindowEnd" in df.columns:
        df["WindowEnd"] = pd.to_datetime(df["WindowEnd"], errors="coerce")
    else:
        df["WindowEnd"] = pd.Series([pd.NaT] * len(df), index=df.index)

    # numeric first_available (воспользуйтесь вашей helper реализацией)
    def first_available(series_names, default=0.0):
        for nm in series_names:
            if nm in df.columns:
                return pd.to_numeric(df[nm], errors="coerce").fillna(default)
        return pd.Series([default] * len(df), index=df.index)

    df["FlowCount"] = first_available(["FlowCount", "flow_count"], 0.0).astype(float)
    df["Pps"] = first_available(["Pps", "pps"], 0.0).astype(float)
    df["Bps"] = first_available(["Bps", "bps"], 0.0).astype(float)
    df["EntropySrcIP"] = first_available(["EntropySrcIP", "entropy_srcip"], 0.0).astype(float)
    df["EntropyDstIP"] = first_available(["EntropyDstIP", "entropy_dstip"], 0.0).astype(float)
    df["TopUdpRatio"] = first_available(["TopUdpRatio", "top_udp_ratio"], 0.0).astype(float)
    df["SynRatio"] = first_available(["SynRatio", "syn_ratio"], 0.0).astype(float)

    # optional ints...
    # (здесь вставьте ваш код для optional_ints)
    # ...

    # DstPortEntropy
    df["DstPortEntropy"] = pd.to_numeric(first_available(["DstPortEntropy", "dst_port_entropy"], 0.0), errors="coerce").fillna(0.0).astype(float)

    # --- Label handling: если Label отсутствует — создать; если numeric — аннулировать и логировать ---
    if "Label" not in df.columns:
        df["Label"] = pd.Series([None] * len(df), index=df.index)
    else:
        # Если dtype numeric — это явный признак, что Label был агрегирован/перезаписан.
        if pd.api.types.is_numeric_dtype(df["Label"]):
            # логируем примеры — покажем up to 10 offending rows (wf_id + neighboring поля)
            try:
                sample = df.loc[df["Label"].notna(), ["WindowFeaturesID", "Label", "FlowCount", "Pps", "Bps"]].head(10)
                logger.error("Detected numeric values in Label column (likely aggregation bug). "
                             "Setting these labels to None. Examples:\n%s", sample.to_dict(orient="records"))
                # optional: сохранить в файл для оффлайн анализа
                sample.to_csv("/tmp/bad_label_samples.csv", index=False)
            except Exception as e:
                logger.exception("While logging numeric Label samples: %s", e)
            # Обнуляем
            df.loc[:, "Label"] = None
        else:
            # приведём пустые в None, инициализируем строками
            df["Label"] = df["Label"].where(df["Label"].notna(), None).astype(object)

    # LabelConfirmed similar
    if "LabelConfirmed" not in df.columns:
        df["LabelConfirmed"] = pd.Series([None] * len(df), index=df.index)
    else:
        if pd.api.types.is_numeric_dtype(df["LabelConfirmed"]):
            # логируем и обнуляем
            try:
                sample = df.loc[df["LabelConfirmed"].notna(), ["WindowFeaturesID", "LabelConfirmed", "FlowCount"]].head(10)
                logger.error("Detected numeric in LabelConfirmed; setting to None. Examples: %s", sample.to_dict(orient="records"))
                sample.to_csv("/tmp/bad_labelconfirmed_samples.csv", index=False)
            except Exception:
                pass
            df.loc[:, "LabelConfirmed"] = None
        else:
            df["LabelConfirmed"] = df["LabelConfirmed"].where(df["LabelConfirmed"].notna(), None)

    return df


def _aggregate_per_window(df: pd.DataFrame) -> pd.DataFrame:
    """
    Агрегация строк внутри batch'а по WindowFeaturesID.
    - для счетчиков: суммируем
    - для rate/entropy: усредняем
    - для distinct-counts: берём максимум
    - для остальных (не Label/LabelConfirmed): first()
    - Label: mode / first non-null (со логированием конфликтов по WFID)
    - LabelConfirmed: boolean OR / numeric-sum > 0 / fallback True
    Возвращает агрегированный DataFrame с колонкой WindowFeaturesID.
    """
    # быстрый путь: если все уникальны — ничего не трогаем
    if df["WindowFeaturesID"].is_unique:
        return df.reset_index(drop=True)

    # заранее определить наборы колонок (безопасно — проверяем наличие)
    sum_cols = [
        "FlowCount", "UDPCount", "TCPCount", "TotalFlows",
        "TopDstPortCount", "TotalDstPortFlows", "ToPort111",
        "SynFlags", "AckFlags", "RstFlags"
    ]
    mean_cols = ["Pps", "Bps", "EntropySrcIP", "EntropyDstIP", "TopUdpRatio", "SynRatio", "DstPortEntropy"]
    max_cols = ["DistinctSrcPorts", "DistinctDstPorts", "DistinctSrcIPs", "DistinctDstIPs"]

    # строим agg_map только для тех колонок, которые действительно есть в df
    agg_map = {}
    for c in sum_cols:
        if c in df.columns:
            agg_map[c] = "sum"
    for c in mean_cols:
        if c in df.columns:
            agg_map[c] = "mean"
    for c in max_cols:
        if c in df.columns:
            agg_map[c] = "max"

    # гарантируем агрегацию FlowCount, WindowStart/WindowEnd если они есть
    if "FlowCount" in df.columns:
        agg_map["FlowCount"] = agg_map.get("FlowCount", "sum")
    if "WindowStart" in df.columns:
        agg_map["WindowStart"] = "min"
    if "WindowEnd" in df.columns:
        agg_map["WindowEnd"] = "max"

    # Для остальных колонок (кроме WindowFeaturesID, Label, LabelConfirmed) используем first()
    protected_cols = {"WindowFeaturesID", "Label", "LabelConfirmed"}
    for col in df.columns:
        if col in protected_cols:
            continue
        if col not in agg_map:
            agg_map[col] = "first"

    # Выполняем groupby один раз — сорт=False сохраняет порядок появления ключей
    grouped = df.groupby("WindowFeaturesID", dropna=False, sort=False).agg(agg_map).reset_index()

    logger.debug("Grouped shape: %s, agg_keys_count=%d", grouped.shape, len(agg_map))

    # --- агрегируем Label индивидуально, чтобы корректно логировать WFID при конфликте ---
    def aggregate_label_for_group(wf_id, series: pd.Series):
        # series — значения Label внутри группы (оригинальный порядок)
        non_null = series.dropna().astype(str)
        if non_null.empty:
            return None
        unique_vals = non_null.unique()
        if len(unique_vals) == 1:
            return unique_vals[0]
        # несколько разных меток — выбираем mode (если есть), иначе первый non-null
        modes = non_null.mode()
        if not modes.empty:
            chosen = modes.iloc[0]
            logger.warning("Multiple labels for WindowFeaturesID=%s; choosing mode '%s' from %s",
                           wf_id, chosen, list(unique_vals)[:10])
            return chosen
        # fallback
        logger.warning("Multiple labels (no mode) for WindowFeaturesID=%s; choosing first '%s' from %s",
                       wf_id, non_null.iloc[0], list(unique_vals)[:10])
        return non_null.iloc[0]

    labels_map = {}
    if "Label" in df.columns:
        for wf, grp in df.groupby("WindowFeaturesID", dropna=False, sort=False):
            labels_map[wf] = aggregate_label_for_group(wf, grp["Label"])
    else:
        # если колонки нет — создаём пустые (None)
        for wf in grouped["WindowFeaturesID"].values:
            labels_map[wf] = None

    labels_series = pd.Series(labels_map, name="Label").reset_index()
    labels_series.columns = ["WindowFeaturesID", "Label"]

    # --- агрегируем LabelConfirmed (логика: boolean OR / numeric sum > 0 / fallback True) ---
    def aggregate_label_confirmed_for_group(wf_id, series: pd.Series):
        non_null = series.dropna()
        if non_null.empty:
            return None
        # если все логические — OR
        if non_null.map(lambda x: isinstance(x, (bool))).all():
            result = bool(non_null.any())
            return result
        # пробуем привести к числам и проверить сумму
        try:
            nums = pd.to_numeric(non_null, errors="coerce").fillna(0)
            return bool(nums.sum() > 0)
        except Exception:
            # conservative fallback: если есть хоть одно ненулевое/ненулевое-like значение — True
            return True

    labels_conf_map = {}
    if "LabelConfirmed" in df.columns:
        for wf, grp in df.groupby("WindowFeaturesID", dropna=False, sort=False):
            labels_conf_map[wf] = aggregate_label_confirmed_for_group(wf, grp["LabelConfirmed"])
    else:
        for wf in grouped["WindowFeaturesID"].values:
            labels_conf_map[wf] = None

    labels_conf_series = pd.Series(labels_conf_map, name="LabelConfirmed").reset_index()
    labels_conf_series.columns = ["WindowFeaturesID", "LabelConfirmed"]

    # Merge обратно в grouped (левый merge сохранит порядок grouped)
    grouped = grouped.merge(labels_series, on="WindowFeaturesID", how="left")
    grouped = grouped.merge(labels_conf_series, on="WindowFeaturesID", how="left")

    # Небольшая проверка: если Label стал числовым где-то неожиданно, залогировать примеры
    if "Label" in grouped.columns:
        if pd.api.types.is_numeric_dtype(grouped["Label"]):
            # логируем небольшой сэмпл — чтобы не спамить логи
            sample = grouped.loc[~grouped["Label"].isna(), ["WindowFeaturesID", "Label"]].head(20)
            logger.error("Post-aggregation: Label has numeric dtype unexpectedly. Sample: %s", sample.to_dict(orient="records"))

    return grouped


def compute_features_vectorized(
    batch_windows: Iterable[Dict[str, Any]],
    feature_names: Optional[List[str]] = None,
    rolling_window: int = ROLLING_WINDOW
) -> Tuple[List[Optional[int]], np.ndarray, List[str], List[Optional[str]], List[Optional[bool]]]:
    """
    Принимает список dict или DataFrame, возвращает:
       (wf_ids, X, feature_names_used, labels, labels_confirmed)

    - X НЕ содержит утечки меток (Label / LabelConfirmed) — они возвращаются отдельно.
    - Если внутри batch'а есть несколько записей для одного WindowFeaturesID, они аккуратно агрегируются.
    - feature_names по умолчанию: FEATURE_NAMES_RETURN (DEFAULT_FEATURE_NAMES без Label/LabelConfirmed).
    """
    if isinstance(batch_windows, pd.DataFrame):
        df = batch_windows.copy()
    else:
        df = pd.DataFrame(batch_windows)

    if df.empty:
        feat_order = feature_names if feature_names is not None else FEATURE_NAMES_RETURN
        return [], np.zeros((0, len(feat_order)), dtype=np.float32), list(feat_order), [], []

    df = _normalize_frame(df)

    def _label_looks_numeric(x):
        if x is None:
            return False
        if isinstance(x, (int, float)):
            return True
        if isinstance(x, str):
            # строковые числа вида '28', '28.0' или ' 28 ' -> numeric
            s = x.strip()
            try:
                float(s)
                return True
            except Exception:
                return False
        return False

    if df["Label"].apply(_label_looks_numeric).any():
        bad = df[df["Label"].apply(_label_looks_numeric)].head(20)
        logger.error("Found string-numeric Label values in incoming batch — treating as corrupted. Examples: %s",
                     bad[["WindowFeaturesID", "Label", "FlowCount", "Pps", "Bps"]].to_dict(orient="records"))
        # set offending to None
        df.loc[df["Label"].apply(_label_looks_numeric), "Label"] = None
    # если есть WindowStart — сортируем для корректных rolling
    if "WindowStart" in df.columns and not df["WindowStart"].isna().all():
        df = df.sort_values("WindowStart").reset_index(drop=True)

    # агрегируем возможные дубликаты по WindowFeaturesID
    df = _aggregate_per_window(df)

    # После агрегации работаем по уникальным окнам (строки в df)
    flow = df["FlowCount"].to_numpy(dtype=float)
    pps = df["Pps"].to_numpy(dtype=float)
    bps = df["Bps"].to_numpy(dtype=float)

    # базовые derived
    LogFlowCount = np.log1p(np.clip(flow, a_min=0.0, a_max=None))
    LogBps = np.log1p(np.clip(bps, a_min=0.0, a_max=None))
    LogPps = np.log1p(np.clip(pps, a_min=0.0, a_max=None))
    bytes_per_pkt = np.zeros_like(bps, dtype=float)
    np.divide(bps, pps, where=(pps > 0), out=bytes_per_pkt)

    # rolling stats
    s_bps = df["Bps"]
    rolling_mean_bps = s_bps.rolling(window=rolling_window, min_periods=1).mean().fillna(0.0).to_numpy(dtype=float)
    rolling_std_bps = s_bps.rolling(window=rolling_window, min_periods=1).std().fillna(0.0).to_numpy(dtype=float)

    s_flow = df["FlowCount"]
    flow_roll_max = s_flow.rolling(window=rolling_window, min_periods=1).max().fillna(0.0).to_numpy(dtype=float)
    flow_roll_median = s_flow.rolling(window=rolling_window, min_periods=1).median().fillna(0.0).to_numpy(dtype=float)

    # percentiles for Bps and Pps
    def _rolling_pct(s: pd.Series, q: float):
        return s.rolling(window=rolling_window, min_periods=1).apply(lambda x: float(np.percentile(x, q)) if len(x) else 0.0).fillna(0.0).to_numpy(dtype=float)

    bps_pct_10 = _rolling_pct(df["Bps"], 10.0)
    bps_pct_50 = _rolling_pct(df["Bps"], 50.0)
    bps_pct_90 = _rolling_pct(df["Bps"], 90.0)

    pps_pct_10 = _rolling_pct(df["Pps"], 10.0)
    pps_pct_50 = _rolling_pct(df["Pps"], 50.0)
    pps_pct_90 = _rolling_pct(df["Pps"], 90.0)

    # ratios and derived safe
    entropy_src = df["EntropySrcIP"].to_numpy(dtype=float)
    entropy_dst = df["EntropyDstIP"].to_numpy(dtype=float)
    EntropyRatio = np.zeros_like(entropy_src, dtype=float)
    np.divide(entropy_src, entropy_dst, where=(entropy_dst != 0.0), out=EntropyRatio)

    Pps_Bps_ratio = np.zeros_like(pps, dtype=float)
    np.divide(pps, bps, where=(bps != 0.0), out=Pps_Bps_ratio)

    syn_ratio_arr = df["SynRatio"].to_numpy(dtype=float)
    Syn_per_pps = np.zeros_like(syn_ratio_arr, dtype=float)
    np.divide(syn_ratio_arr, pps, where=(pps != 0.0), out=Syn_per_pps)

    # z-score for FlowCount (global mean/std)
    fc_mean = np.nanmean(flow) if len(flow) > 0 else 0.0
    fc_std = np.nanstd(flow, ddof=0) if len(flow) > 0 else 0.0
    if fc_std == 0 or np.isnan(fc_std):
        fc_std = 1.0
    FlowCount_z = (flow - fc_mean) / fc_std

    # helper to extract arrays
    def arr(col, dtype=float):
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy(dtype=dtype)
        return np.zeros_like(flow, dtype=dtype)

    UDPCount = arr("UDPCount", dtype=float).astype(int)
    TCPCount = arr("TCPCount", dtype=float).astype(int)
    TotalFlows = arr("TotalFlows", dtype=float).astype(int)
    DistinctSrcPorts = arr("DistinctSrcPorts", dtype=float).astype(int)
    DistinctDstPorts = arr("DistinctDstPorts", dtype=float).astype(int)
    DistinctSrcIPs = arr("DistinctSrcIPs", dtype=float).astype(int)
    DistinctDstIPs = arr("DistinctDstIPs", dtype=float).astype(int)
    SynFlags = arr("SynFlags", dtype=float).astype(int)
    AckFlags = arr("AckFlags", dtype=float).astype(int)
    RstFlags = arr("RstFlags", dtype=float).astype(int)

    FlagsSynCount = SynFlags
    FlagsAckCount = AckFlags
    FlagsRstCount = RstFlags

    FlagsSynFrac = np.zeros_like(SynFlags, dtype=float)
    np.divide(SynFlags, TotalFlows, where=(TotalFlows > 0), out=FlagsSynFrac)

    FlagsAckFrac = np.zeros_like(AckFlags, dtype=float)
    np.divide(AckFlags, TotalFlows, where=(TotalFlows > 0), out=FlagsAckFrac)

    FlagsRstFrac = np.zeros_like(RstFlags, dtype=float)
    np.divide(RstFlags, TotalFlows, where=(TotalFlows > 0), out=FlagsRstFrac)

    UdpPacketRatio = np.zeros_like(UDPCount, dtype=float)
    np.divide(UDPCount, TotalFlows, where=(TotalFlows > 0), out=UdpPacketRatio)

    TcpPacketRatio = np.zeros_like(TCPCount, dtype=float)
    np.divide(TCPCount, TotalFlows, where=(TotalFlows > 0), out=TcpPacketRatio)

    TopDstPortCount = arr("TopDstPortCount", dtype=float).astype(int)
    ToPort111 = arr("ToPort111", dtype=float).astype(int)
    DstPortEntropy = arr("DstPortEntropy", dtype=float)
    TotalDstPortFlows = arr("TotalDstPortFlows", dtype=float).astype(int)

    FracToTopDstPort = np.zeros_like(TopDstPortCount, dtype=float)
    np.divide(TopDstPortCount, TotalDstPortFlows, where=(TotalDstPortFlows > 0), out=FracToTopDstPort)

    FracToPort111 = np.zeros_like(ToPort111, dtype=float)
    np.divide(ToPort111, TotalDstPortFlows, where=(TotalDstPortFlows > 0), out=FracToPort111)

    distinct_dst_ports_arr = arr("DistinctDstPorts", dtype=float)
    DistinctDstPort_ratio = np.zeros_like(flow, dtype=float)
    np.divide(distinct_dst_ports_arr, flow, where=(flow != 0.0), out=DistinctDstPort_ratio)

    distinct_src_ips_arr = arr("DistinctSrcIPs", dtype=float)
    DistinctSrcIP_ratio = np.zeros_like(flow, dtype=float)
    np.divide(distinct_src_ips_arr, flow, where=(flow != 0.0), out=DistinctSrcIP_ratio)

    # Label fields (kept separately)
    Label_arr = df["Label"].tolist()
    LabelConfirmed_arr = df["LabelConfirmed"].tolist()

    # WindowFeaturesID
    WFID_arr = df["WindowFeaturesID"].tolist()

    # Собираем features_map — НЕ включаем Label/LabelConfirmed как числовую фичу
    features_map = {
        "FlowCount": flow,
        "Pps": pps,
        "Bps": bps,
        "EntropySrcIP": entropy_src,
        "EntropyDstIP": entropy_dst,
        "TopUdpRatio": df["TopUdpRatio"].to_numpy(dtype=float),
        "SynRatio": syn_ratio_arr,
        "UdpPacketRatio": UdpPacketRatio,
        "TcpPacketRatio": TcpPacketRatio,
        "UDPCount": UDPCount,
        "TCPCount": TCPCount,
        "TotalFlows": TotalFlows,
        "DistinctSrcPorts": DistinctSrcPorts,
        "DistinctDstPorts": DistinctDstPorts,
        "DistinctSrcIPs": DistinctSrcIPs,
        "DistinctDstIPs": DistinctDstIPs,
        "FlagsSynCount": FlagsSynCount,
        "FlagsAckCount": FlagsAckCount,
        "FlagsRstCount": FlagsRstCount,
        "RollingMeanBps": rolling_mean_bps,
        "RollingStdBps": rolling_std_bps,
        "LogFlowCount": LogFlowCount,
        "LogBps": LogBps,
        "LogPps": LogPps,
        "bytes_per_pkt": bytes_per_pkt,
        "FlowCount_z": FlowCount_z,
        "FlowCount_roll_max": flow_roll_max,
        "FlowCount_roll_median": flow_roll_median,
        "Bps_roll_pct_10": bps_pct_10,
        "Bps_roll_pct_50": bps_pct_50,
        "Bps_roll_pct_90": bps_pct_90,
        "Pps_roll_pct_10": pps_pct_10,
        "Pps_roll_pct_50": pps_pct_50,
        "Pps_roll_pct_90": pps_pct_90,
        "FracToTopDstPort": FracToTopDstPort,
        "FracToPort111": FracToPort111,
        "DstPortEntropy": DstPortEntropy,
        "TopDstPortCount": TopDstPortCount,
        "TotalDstPortFlows": TotalDstPortFlows,
        "DistinctDstPort_ratio": DistinctDstPort_ratio,
        "DistinctSrcIP_ratio": DistinctSrcIP_ratio,
        "FlagsSynFrac": FlagsSynFrac,
        "FlagsAckFrac": FlagsAckFrac,
        "FlagsRstFrac": FlagsRstFrac,
        "EntropyRatio": EntropyRatio,
        "Pps_Bps_ratio": Pps_Bps_ratio,
        "Syn_per_pps": Syn_per_pps,
        "ToPort111": ToPort111,
        "WindowFeaturesID": np.array([float(x) if x is not None else np.nan for x in WFID_arr])
    }

    # Порядок колонок (используем feature_names аргумент или FEATURE_NAMES_RETURN)
    feat_order = feature_names if feature_names is not None else FEATURE_NAMES_RETURN

    # Если какие-то фичи отсутствуют в map — подставим нули
    final_cols_arrays = []
    for f in feat_order:
        if f in features_map:
            arr_val = np.asarray(features_map[f], dtype=float)
        else:
            arr_val = np.zeros_like(flow, dtype=float)
        final_cols_arrays.append(arr_val)

    # Сформируем X
    X = np.column_stack(final_cols_arrays).astype(np.float32)

    # wf_ids: возвращаем как int/None
    wf_ids = []
    for v in WFID_arr:
        try:
            wf_ids.append(int(v) if (v is not None and not (isinstance(v, float) and np.isnan(v))) else None)
        except Exception:
            wf_ids.append(None)

    # labels (строки) и confirmed (булево/None)
    labels = [v if (v is not None and not (isinstance(v, float) and np.isnan(v))) else None for v in Label_arr]
    labels_confirmed = []
    for v in LabelConfirmed_arr:
        if v is None:
            labels_confirmed.append(None)
        else:
            if isinstance(v, bool):
                labels_confirmed.append(v)
            else:
                try:
                    nv = float(v)
                    labels_confirmed.append(bool(nv))
                except Exception:
                    labels_confirmed.append(True)

    return wf_ids, X, list(feat_order), labels, labels_confirmed


def feature_rows_to_dicts(wf_ids: List[Optional[int]], X: np.ndarray, feature_names: List[str]) -> List[Dict[str, float]]:
    """
    Утилита для конвертации X (numpy) в список dict для модели, если модель ожидает dict input.
    Возвращает list(dict) — каждый dict содержит пары feature_name -> float.
    """
    rows = []
    for i in range(X.shape[0]):
        row = {name: float(X[i, j]) for j, name in enumerate(feature_names)}
        # optionally include wf_id
        row["wf_id"] = wf_ids[i]
        rows.append(row)
    return rows


# Быстрая проверка / демонстрация
if __name__ == "__main__":
    sample = [
        {"WindowFeaturesID": 1, "WindowStart": "2025-01-01 00:00:00", "flow_count": 10, "pps": 100.0, "bps": 8000.0, "entropy_srcip": 3.2, "entropy_dstip": 2.1, "top_udp_ratio": 0.1, "syn_ratio": 0.0, "Label": "BENIGN"},
        {"WindowFeaturesID": 2, "WindowStart": "2025-01-01 00:00:01", "flow_count": 0, "pps": 0.0, "bps": 0.0, "entropy_srcip": 0.0, "entropy_dstip": 0.0, "top_udp_ratio": 0.0, "syn_ratio": 0.0, "Label": "WebDDoS"},
        # duplicate for WFID=1 to exercise aggregation
        {"WindowFeaturesID": 1, "WindowStart": "2025-01-01 00:00:02", "flow_count": 5, "pps": 50.0, "bps": 4000.0, "entropy_srcip": 3.0, "entropy_dstip": 2.0, "top_udp_ratio": 0.2, "syn_ratio": 0.1, "Label": "BENIGN"}
    ]
    wids, X, names, labels, labels_conf = compute_features_vectorized(sample)
    print("wf_ids:", wids)
    print("feature names (count):", len(names))
    print(names)
    print("X shape:", X.shape)
    print("labels:", labels)
    print("labels_confirmed:", labels_conf)
    print("Ожидаемое количество фич (без меток):", len(FEATURE_NAMES_RETURN))
    print("Найдено:", X.shape[1])