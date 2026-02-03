# online_helpers.py
import logging
import datetime
import json
import threading
from typing import Optional, Dict, Any, List, Tuple
from db_client import execute, read_query, connect
import numpy as np
import time
from features.compute_window_features import compute_features_vectorized
# helper: попытаться получить последний WindowFeaturesID, иначе создать placeholder
def _get_latest_windowfeatures_id() -> Optional[int]:
    try:
        rows = read_query("SELECT TOP 1 WindowFeaturesID FROM WindowFeatures ORDER BY WindowEnd DESC")
        if rows:
            # поддерживаем разные форматы row (tuple/list или dict-like)
            r = rows[0]
            if isinstance(r, (list, tuple)):
                return int(r[0])
            elif isinstance(r, dict) or hasattr(r, "keys"):
                # берем первое значение
                try:
                    return int(list(r.values())[0])
                except Exception:
                    # попытка найти ключ по имени
                    for key in r.keys():
                        if str(key).lower().endswith("windowfeaturesid") or str(key).lower().endswith("wf_id"):
                            return int(r[key])
        return None
    except Exception:
        logging.getLogger("online_processor").debug("Failed to get latest WindowFeaturesID", exc_info=True)
        return None
# --- SAFETY HELPERS FOR ENSEMBLE (insert near top of online_processor.py) ---
def _get_numeric_to_name():
    """
    Возвращает словарь numeric->name.
    - сначала пробуем взять из текущего ensemble_manager (если не None),
    - затем из класса EnsembleManager (если он доступен),
    - в противном случае возвращаем встроенный безопасный fallback.
    """
    try:
        if 'ensemble_manager' in globals() and ensemble_manager is not None:
            m = getattr(ensemble_manager, "numeric_to_name", None)
            if m:
                return m
    except Exception:
        pass

    try:
        # если класс определён в глобальной области (импортирован/загружен)
        if 'EnsembleManager' in globals():
            cls_map = getattr(EnsembleManager, "numeric_to_name", None)
            if cls_map:
                return cls_map
    except Exception:
        pass

    # безопасный fallback (тот же, что определён в EnsembleManager)
    return {
        "0": "benign", "1": "drdos_dns", "2": "drdos_ldap", "3": "drdos_mssql",
        "4": "drdos_netbios", "5": "drdos_ntp", "6": "drdos_snmp", "7": "drdos_ssdp",
        "8": "drdos_udp", "9": "ldap", "10": "mssql", "11": "netbios",
        "12": "portmap", "13": "syn", "14": "tftp", "15": "udp",
        "16": "udp_lag", "17": "webddos"
    }
# --------------------------------------------------------------------------

def _create_placeholder_windowfeatures() -> Optional[int]:
    try:
        conn = connect()
        cur = conn.cursor()
        sql = """
            SET NOCOUNT ON;
            INSERT INTO WindowFeatures (WindowStart, WindowEnd, FlowCount, Pps, Bps, EntropySrcIP, EntropyDstIP, TopUdpRatio, SynRatio, Label)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            SELECT SCOPE_IDENTITY() AS NewID;
        """
        now = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        params = (now, now, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None)
        cur.execute(sql, params)
        row = cur.fetchone()
        conn.commit()
        try:
            new_id = int(row[0]) if row and row[0] is not None else None
        except Exception:
            new_id = None
        conn.close()
        logging.getLogger("online_processor").info("Created placeholder WindowFeatures id=%s", new_id)
        return new_id
    except Exception as e:
        logging.getLogger("online_processor").exception("Failed to create placeholder WindowFeatures: %s", e)
        try:
            conn.close()
        except Exception:
            pass
        return None
# helper: создать минимальную запись Predictions и вернуть id (опционально)
def _create_placeholder_prediction(window_features_id: int) -> Optional[int]:
    try:
        ts_str = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        # используем существующую функцию insert_prediction — она возвращает new id или None
        pid = insert_prediction(
            window_features_id=window_features_id,
            ts=ts_str,
            prediction_label=None,
            prediction_prob_predicted=None,
            prediction_prob_attack=None,
            prediction_proba_json=None,
            conformal_pvalue=0.0,
            final_label=None,
            latency_ms=0.0,
        )
        logging.getLogger("online_processor").info("Created placeholder Prediction id=%s for wf_id=%s", pid,
                                                   window_features_id)
        return pid
    except Exception:
        logging.getLogger("online_processor").exception("Failed to create placeholder prediction")
        return None
def _get_canary_version_safe() -> Optional[str]:
    """
    Thread-safe safe getter for ensemble_manager._canary_info['version'].
    Returns None if ensemble_manager is None or _canary_info is None or no 'version'.
    """
    from online_processor import ensemble_manager
    try:
        if ensemble_manager is None:
            return None
        lock = getattr(ensemble_manager, "_lock", None)
        if lock is not None:
            with lock:
                info = getattr(ensemble_manager, "_canary_info", None)
                if info and isinstance(info, dict):
                    return info.get("version")
                return None
        else:
            info = getattr(ensemble_manager, "_canary_info", None)
            if info and isinstance(info, dict):
                return info.get("version")
            return None
    except Exception:
        logging.getLogger("online_processor").debug("Failed to read canary info safely", exc_info=True)
        return None
def _build_vector_from_payload(payload: Dict[str, Any], feature_order: Optional[List[str]] = None) -> np.ndarray:
    """
    Построить 1xN numpy вектор для передачи в модель, используя compute_features_vectorized для включения производных фич.
    Если feature_order задан, использует его для порядка (подставляет 0.0 если нет).
    Это делает фичи пригодными для обучения, включая логарифмы и bytes_per_pkt.
    """
    # Вызываем векторизованную функцию для одного payload
    wf_ids, X, feat_names = compute_features_vectorized([payload], feature_names=feature_order)
    # X уже np.ndarray shape (1, M)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    return X
# ------------------------
# Helper to extract value robustly from read_query row (tuple/list/dict/pyodbc.Row)
# ------------------------
def _row_get(row: Any, idx: int, col_names: Optional[List[str]] = None) -> Any:
    """
    Возвращает значение поля по индексу idx из row.
    Поддерживает sequence-like (list/tuple/pyodbc.Row), mapping-like (dict, row with keys)
    и даёт приоритет доступу по имени через col_names (если переданы).

    Возвращает найденное значение или None, если ничего не удалось извлечь.
    """
    # quick guard
    if row is None:
        return None

    # 1) explicit sequence-like (tuple/list)
    try:
        if isinstance(row, (list, tuple)):
            # may raise IndexError — let it be caught below
            return row[idx]
    except Exception:
        pass

    # 2) try numeric/index access (pyodbc.Row and similar objects support it)
    try:
        return row[idx]
    except Exception:
        pass

    # 3) mapping-like access (dict or objects exposing keys())
    try:
        if hasattr(row, "keys"):
            # prefer using col_names -> map position to column name
            if col_names and 0 <= idx < len(col_names):
                target = col_names[idx]
                # try direct key matches (exact, stripped, lower/upper)
                for cand in (target, str(target).strip(), str(target).lower(), str(target).upper()):
                    if cand in row:
                        return row[cand]
                # case-insensitive search across keys
                lt = str(target).lower()
                for k in row.keys():
                    try:
                        if str(k).lower() == lt:
                            return row[k]
                    except Exception:
                        continue

            # check common candidate names (useful when col_names not provided)
            common_candidates = ("Label", "label", "LABEL",
                                 "Count", "count", "COUNT",
                                 "Value", "value", "val", "VAL",
                                 "cnt", "CNT")
            for cand in common_candidates:
                lc = str(cand).lower()
                for k in row.keys():
                    try:
                        if str(k).lower() == lc:
                            return row[k]
                    except Exception:
                        continue

            # if keys have an insertion order and idx is valid, try that position
            try:
                keys_list = list(row.keys())
                if 0 <= idx < len(keys_list):
                    return row[keys_list[idx]]
            except Exception:
                pass

            # fallback: return first value from mapping (best-effort)
            for v in row.values():
                return v
    except Exception:
        pass

    # 4) last resort: try treating row as an iterable and index into it
    try:
        seq = list(row)
        if 0 <= idx < len(seq):
            return seq[idx]
    except Exception:
        pass

    # didn't find anything
    return None
def get_validation_set_from_db(limit: int) -> Tuple[
    Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Возвращает (X_val, y_val) или (None, None) если не удалось.
    Использует таблицу WindowFeatures, берёт TOP N с Label IS NOT NULL.
    Порядок колонок фиксирован: Pps, Bps, EntropySrcIP, EntropyDstIP, TopUdpRatio, SynRatio, Label
    Обрабатывает как sequence- и dict-like строки.
    """
    try:
        sql = f"""
            SELECT TOP ({int(limit)}) Pps, Bps, EntropySrcIP, EntropyDstIP, TopUdpRatio, SynRatio, Label
            FROM WindowFeatures
            WHERE Label IS NOT NULL
            ORDER BY WindowEnd DESC
        """
        rows = read_query(sql)
        if not rows:
            return None, None
        X_list = []
        y_list = []
        # candidate column names in same order as SELECT (for dict-like rows)
        col_names = ["Pps", "Bps", "EntropySrcIP", "EntropyDstIP", "TopUdpRatio", "SynRatio", "Label"]
        for r in rows:
            try:
                pps = _row_get(r, 0, col_names) or 0.0
                bps = _row_get(r, 1, col_names) or 0.0
                ent_src = _row_get(r, 2, col_names) or 0.0
                ent_dst = _row_get(r, 3, col_names) or 0.0
                udp_ratio = _row_get(r, 4, col_names) or 0.0
                syn_ratio = _row_get(r, 5, col_names) or 0.0
                lbl = _row_get(r, 6, col_names)
            except Exception:
                # be defensive per-row
                logging.getLogger("online_processor").debug("get_validation_set_from_db: failed to parse row, skipping",
                                                            exc_info=True)
                continue
            try:
                pps = float(pps) if pps is not None else 0.0
            except Exception:
                pps = 0.0
            try:
                bps = float(bps) if bps is not None else 0.0
            except Exception:
                bps = 0.0
            try:
                ent_src = float(ent_src) if ent_src is not None else 0.0
            except Exception:
                ent_src = 0.0
            try:
                ent_dst = float(ent_dst) if ent_dst is not None else 0.0
            except Exception:
                ent_dst = 0.0
            try:
                udp_ratio = float(udp_ratio) if udp_ratio is not None else 0.0
            except Exception:
                udp_ratio = 0.0
            try:
                syn_ratio = float(syn_ratio) if syn_ratio is not None else 0.0
            except Exception:
                syn_ratio = 0.0
            X_list.append([pps, bps, ent_src, ent_dst, udp_ratio, syn_ratio])
            y_list.append(str(lbl) if lbl is not None else '')
        if not X_list:
            return None, None
        X_np = np.asarray(X_list, dtype=float)[::-1] # reverse to chronological (oldest first)
        y_np = np.asarray(y_list, dtype=object)[::-1]
        return X_np, y_np
    except Exception as e:
        logging.getLogger("online_processor").exception("Failed to get validation set from DB: %s", e)
        return None, None
def get_validation_set_from_db_aligned(limit: int, version_hint: Optional[str] = None) -> \
        Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Возвращает X_val, y_val aligned to candidate meta.feature_names when possible.
    If version_hint provided and ensemble_manager has that model with feature_names, use it.
    Falls back to older SQL of 6 features if meta not available.
    """
    from online_processor import ensemble_manager
    # try to get meta feature names from ensemble_manager
    feat_names = None
    if ensemble_manager is not None and version_hint:
        try:
            with ensemble_manager._lock:
                m = ensemble_manager.models.get(version_hint)
                if m is not None:
                    feat_names = getattr(m, "_feature_names", None) or getattr(m, "feature_names", None)
        except Exception:
            feat_names = None
    # If we have feat_names -> query WindowFeaturesExtended for those columns
    try:
        if feat_names:
            # build column list, ensure columns exist in table
            cols_sql = ", ".join([f"[{c}]" for c in feat_names])
            sql = f"SELECT TOP ({int(limit)}) {cols_sql}, Label FROM WindowFeaturesExtended WHERE Label IS NOT NULL ORDER BY WindowStart DESC"
            rows = read_query(sql)
            if not rows:
                return None, None
            X_list = []
            y_list = []
            for r in rows:
                try:
                    if isinstance(r, (list, tuple)):
                        *vals, lbl = r
                        vals_parsed = [float(v) if v is not None else 0.0 for v in vals]
                        lbl_parsed = str(lbl)
                    else:
                        # dict-like: use feat_names for values, and Label for label
                        vals_parsed = [float(r.get(c, 0.0)) if r.get(c, None) is not None else 0.0 for c in feat_names]
                        lbl_parsed = r.get("Label") or r.get("label") or ""
                        lbl_parsed = str(lbl_parsed)
                    X_list.append(vals_parsed)
                    y_list.append(lbl_parsed)
                except Exception:
                    logging.getLogger("online_processor").debug(
                        "get_validation_set_from_db_aligned: failed parse row, skipping", exc_info=True)
                    continue
            X_np = np.asarray(X_list[::-1], dtype=float)
            y_np = np.asarray(y_list[::-1], dtype=object)
            return X_np, y_np
    except Exception:
        logging.getLogger("online_processor").exception(
            "Failed to fetch aligned validation windows from WindowFeaturesExtended")
    # fallback to older minimal query (as before)
    return get_validation_set_from_db(limit)
# ------------------------
# Адаптационный callback
# ------------------------
def adaptation_callback(model_version: str, metric_name: str, old_value: Optional[float], new_value: Optional[float]):
    """
    Callback, который вызывается детектором дрейфа. Тут можно инициировать действия, например trigger_adaptation.
    Мы сохраняем запись в AdaptationActions и вызываем trigger logic (manual retrain/ensemble) если нужно.
    """
    from online_processor import model, ensemble_manager, send_alert_async, ADAPTATION_RETRAIN_WINDOWS, \
        ADAPTATION_MIN_LABELS
    logger = logging.getLogger("online_processor")
    try:
        logger.warning("adaptation_callback called: metric=%s old=%s new=%s", metric_name, old_value, new_value)
        # Попробовать создать AdaptationActions table, если нужно
        try:
            execute("""
            IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='AdaptationActions' AND xtype='U')
            CREATE TABLE AdaptationActions (
                ActionID INT IDENTITY(1,1) PRIMARY KEY,
                ModelVersion NVARCHAR(50),
                Ts DATETIME DEFAULT(GETDATE()),
                TriggerMetric NVARCHAR(100),
                OldValue FLOAT NULL,
                NewValue FLOAT NULL,
                Action NVARCHAR(200),
                Notes NVARCHAR(500) NULL
            )
            """)
        except Exception as e:
            logger.debug("AdaptationActions creation attempt: %s", e)
        try:
            execute(
                "INSERT INTO AdaptationActions (ModelVersion, TriggerMetric, OldValue, NewValue, Action) VALUES (?, ?, ?, ?, ?)",
                (model_version, metric_name, old_value, new_value, "trigger_update_from_sql"))
        except Exception as e:
            logger.exception("Failed to insert into AdaptationActions: %s", e)
        # Send a drift alert asynchronously (no wf_id/prediction id here)
        try:
            msg = f"Drift detected on metric {metric_name}: old={old_value} new={new_value}"
            extra = {"metric": metric_name, "old": old_value, "new": new_value}
            try:
                wf_id_for_alert = _get_latest_windowfeatures_id()
                if wf_id_for_alert is None:
                    wf_id_for_alert = _create_placeholder_windowfeatures()
                predictions_id_for_alert = None
                # опционально — создать placeholder prediction, если таблица Alerts требует PredictionsID NOT NULL
                try:
                    predictions_id_for_alert = _create_placeholder_prediction(
                        wf_id_for_alert) if wf_id_for_alert else None
                except Exception:
                    predictions_id_for_alert = None
                # теперь безопасно отправляем алерт с реальными id (если что-то всё ещё None — send_alert_async должен корректно их обработать)
                send_alert_async(wf_id_for_alert, predictions_id_for_alert, "MEDIUM", msg, extra)
            except Exception:
                logger.exception(
                    "Failed to prepare non-null IDs for alert; falling back to send_alert_async(None, None)")
                send_alert_async(None, None, "MEDIUM", msg, extra)
        except Exception:
            logger.exception("Failed to send drift alert asynchronously")
        # Asynchronous model.update_from_sql()
        def _bg_update():
            try:
                logger.info("Background model.update_from_sql() started due to drift trigger.")
                model.update_from_sql()
                logger.info("Background model.update_from_sql() finished.")
            except Exception as e:
                logger.exception("Background model update failed: %s", e)
            # After updating online model, attempt ensemble adaptation using recent labelled windows
            try:
                if ensemble_manager is not None:
                    logger.info("Attempting ensemble adaptation after model.update_from_sql()")
                    version_hint = _get_canary_version_safe()
                    X_val, y_val = get_validation_set_from_db_aligned(limit=ADAPTATION_RETRAIN_WINDOWS,
                                                                      version_hint=version_hint)
                    if X_val is not None and y_val is not None and len(y_val) >= ADAPTATION_MIN_LABELS:
                        accepted, details = ensemble_manager.apply_adaptation(X_val, y_val)
                        logger.info("Ensemble adaptation result: accepted=%s details_keys=%s", accepted,
                                    list(details.keys()))
                        # store adaptation adaptation action
                        try:
                            execute(
                                "INSERT INTO AdaptationActions (ModelVersion, TriggerMetric, OldValue, NewValue, Action, Notes) VALUES (?, ?, ?, ?, ?, ?)",
                                (model_version, metric_name, old_value, new_value, "ensemble_apply_adaptation",
                                 json.dumps(details, ensure_ascii=False)))
                        except Exception as e:
                            logger.debug("Failed to insert AdaptationActions after ensemble adaptation: %s", e)
                    else:
                        logger.info("Not enough labelled windows to run ensemble adaptation (have=%s required=%s)",
                                    0 if y_val is None else len(y_val), ADAPTATION_MIN_LABELS)
                else:
                    logger.debug("ensemble_manager is None, skipping ensemble adaptation.")
            except Exception as e:
                logger.exception("Ensemble adaptation after model update failed: %s", e)
        threading.Thread(target=_bg_update, daemon=True).start()
    except Exception as e:
        logger.exception("Error in adaptation_callback: %s", e)
# ------------------------
# Утилита: безопасное извлечение COUNT(*) из результата read_query
# ------------------------
def _extract_count_from_db_row(row) -> int:
    """
    Приводит различные возможные форматы возвращаемого read_query(...) к целому числу.
    Поддерживает:
      - [(count,)] или [(count, ...)]
      - (count,) или [count]
      - [{'COUNT(*)': count}, ...]
      - {'COUNT(*)': count}
      - сам scalar count
    Возвращает 0 при любой ошибке/неопределённости.
    """
    if not row:
        return 0
    try:
        # Список/кортеж результатов
        if isinstance(row, (list, tuple)):
            first = row[0]
            # первый элемент — тоже кортеж/список, берем первый элемент
            if isinstance(first, (list, tuple)):
                return int(first[0])
            # первый элемент — dict, берем первое значение
            if isinstance(first, dict):
                # next(iter(...)) безопасно доставляет первое value
                return int(next(iter(first.values())))
            # первый элемент — скаляр (например 123)
            return int(first)
        # Если row сам по себе dict
        if isinstance(row, dict):
            return int(next(iter(row.values())))
        # Иначе попытаемся привести к int напрямую
        return int(row)
    except Exception:
        # последний шанс: попытаться индексировать как [0][0] (на всякий случай)
        try:
            return int(row[0][0])
        except Exception:
            # не получилось — вернём 0 и лог для диагностики
            logger.debug("Could not parse count row from DB: %r", row)
            return 0
# ------------------------
# Helper: normalize model return
# ------------------------
def _normalize_predict_result(pred_result):
    """
    Возвращает (pred_label, prob_predicted, prob_attack, proba_json_str)
    Поддерживает форматы:
      - scalar label
      - (label, prob)
      - (label, prob_predicted, prob_attack)
      - (label, prob_predicted, prob_attack, proba_dict)
    """
    pred_label = None
    prob_predicted = None
    prob_attack = None
    proba_json_str = None
    if isinstance(pred_result, (list, tuple)):
        if len(pred_result) == 2:
            pred_label, prob_predicted = pred_result
        elif len(pred_result) == 3:
            pred_label, prob_predicted, prob_attack = pred_result
        elif len(pred_result) >= 4:
            pred_label, prob_predicted, prob_attack, proba_dict = pred_result[0], pred_result[1], pred_result[2], \
                pred_result[3]
            try:
                proba_json_str = json.dumps(proba_dict, ensure_ascii=False)
            except Exception:
                proba_json_str = str(proba_dict)
        else:
            try:
                pred_label = str(pred_result[0])
            except Exception:
                pred_label = None
            try:
                prob_predicted = float(pred_result[1])
            except Exception:
                prob_predicted = None
    else:
        try:
            pred_label = str(pred_result)
        except Exception:
            pred_label = None
    # Try to infer prob_attack if missing and proba_json_str exists
    if prob_attack is None and proba_json_str:
        try:
            pdict = json.loads(proba_json_str)
            p_benign = 0.0
            for k, v in pdict.items():
                if str(k).strip().lower() == 'benign':
                    p_benign = float(v)
                    break
            prob_attack = max(0.0, 1.0 - p_benign)
        except Exception:
            prob_attack = None
    # fallback for prob_predicted
    if prob_predicted is None:
        prob_predicted = 1.0 if pred_label is not None else 0.0
    return pred_label, prob_predicted, prob_attack, proba_json_str
# ------------------------
# DB helpers
# ------------------------
def _ensure_prediction_columns():
    """
    Ensure new columns exist in Predictions table:
    - PredictionProbPredicted FLOAT NULL
    - PredictionProbAttack FLOAT NULL
    - PredictionProbaJson NVARCHAR(MAX) NULL
    """
    try:
        try:
            execute("""
            IF COL_LENGTH('dbo.Predictions', 'PredictionProbPredicted') IS NULL
            ALTER TABLE Predictions ADD PredictionProbPredicted FLOAT NULL
            """)
        except Exception:
            logging.getLogger("online_processor").debug(
                "Attempt to add PredictionProbPredicted may have failed or column exists.")
        try:
            execute("""
            IF COL_LENGTH('dbo.Predictions', 'PredictionProbAttack') IS NULL
            ALTER TABLE Predictions ADD PredictionProbAttack FLOAT NULL
            """)
        except Exception:
            logging.getLogger("online_processor").debug(
                "Attempt to add PredictionProbAttack may have failed or column exists.")
        try:
            execute("""
            IF COL_LENGTH('dbo.Predictions', 'PredictionProbaJson') IS NULL
            ALTER TABLE Predictions ADD PredictionProbaJson NVARCHAR(MAX) NULL
            """)
        except Exception:
            logging.getLogger("online_processor").debug(
                "Attempt to add PredictionProbaJson may have failed or column exists.")
    except Exception as e:
        logging.getLogger("online_processor").exception("Error ensuring prediction columns exist: %s", e)
def insert_prediction(
        window_features_id: int,
        ts: str,
        prediction_label: Optional[str],
        prediction_prob_predicted: Optional[float],
        prediction_prob_attack: Optional[float],
        prediction_proba_json: Optional[str],
        conformal_pvalue: float,
        final_label: Optional[str],
        latency_ms: float,
) -> Optional[int]:
    """
    Insert into Predictions and return inserted PredictionsID (SCOPE_IDENTITY).
    Uses db_client.connect() to ensure SCOPE_IDENTITY is retrieved in same session.
    """
    try:
        conn = connect()
        cur = conn.cursor()
        sql = """
               SET NOCOUNT ON;
               INSERT INTO Predictions (
                   WindowFeaturesID,
                   Ts,
                   PredictionLabel,
                   PredictionProbPredicted,
                   PredictionProbAttack,
                   PredictionProbaJson,
                   ConformalPvalue,
                   FinalLabel,
                   Latency_ms
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
               SELECT SCOPE_IDENTITY() AS NewID;
           """
        params = (
            window_features_id,
            ts,
            prediction_label,
            prediction_prob_predicted,
            prediction_prob_attack,
            prediction_proba_json,
            conformal_pvalue,
            final_label,
            latency_ms
        )
        cur.execute(sql, params)
        row = cur.fetchone()
        conn.commit()
        try:
            new_id = int(row[0]) if row and row[0] is not None else None
        except Exception:
            new_id = None
        logging.getLogger("online_processor").debug("Inserted prediction wf_id=%s label=%s new_id=%s",
                                                    window_features_id, final_label, new_id)
        conn.close()
        return new_id
    except Exception as e:
        logging.getLogger("online_processor").exception("Error inserting prediction (wf_id=%s): %s", window_features_id,
                                                        e)
        try:
            conn.close()
        except Exception:
            pass
        return None
def insert_inference_log(window_features_id: int, prediction: Optional[str], inference_time_sec: float,
                         accuracy: Optional[float]):
    try:
        sql = """
            INSERT INTO InferenceLog (WindowFeaturesID, Prediction, InferenceTime, Accuracy)
            VALUES (?, ?, ?, ?)
        """
        execute(sql, (window_features_id, prediction, inference_time_sec, accuracy))
        logging.getLogger("online_processor").debug("InferenceLog insert wf_id=%s pred=%s time=%.6f acc=%s",
                                                    window_features_id, prediction,
                                                    inference_time_sec, accuracy)
    except Exception as e:
        logging.getLogger("online_processor").exception("Error inserting InferenceLog: %s", e)
# ------------------------
# Background update loop
# ------------------------
def background_update_loop():
    from online_processor import model, MODEL_UPDATE_INTERVAL
    logger = logging.getLogger("online_processor")
    while True:
        try:
            logger.debug("Background update loop calling model.update_from_sql()")
            model.update_from_sql()
            logger.info("Background model.update_from_sql() completed successfully.")
        except Exception as e:
            logger.exception("Error in background_update_loop: %s", e)
        time.sleep(MODEL_UPDATE_INTERVAL)