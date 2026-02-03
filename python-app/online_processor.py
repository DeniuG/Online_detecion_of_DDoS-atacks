import os
import time
import threading
import logging
import datetime
import json
import hashlib
from typing import Optional, Dict, Any, List, Tuple
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import models.utils
from db_client import execute, read_query, connect
from perf_tests.time_utils import time_block, ensure_header
from online_helpers import * # Импорт всех вспомогательных функций из нового файла
from online_helpers import (
    _normalize_predict_result,
    _ensure_prediction_columns,
    insert_prediction,
    insert_inference_log,
    get_validation_set_from_db_aligned,
    _get_canary_version_safe,
    _extract_count_from_db_row
)
ensure_header()
# local feature builder (vectorized)
from features.compute_window_features import compute_features_vectorized, feature_rows_to_dicts
try:
    from drift.detector import DriftMonitor
except Exception:
    try:
        from detector import DriftMonitor
    except Exception as e:
        raise ImportError("Не удалось импортировать DriftMonitor (drift.detector или detector).") from e
# Try to import alerts sender
try:
    from alerter import send_alert_async
except Exception:
    def send_alert_async(*args, **kwargs):
        logging.getLogger("online_processor").warning("notifications.alerter not available, alert suppressed.")
        return None
# EnsembleManager import
try:
    from models.models import EnsembleManager  # попытка нормального импорта
except Exception as e:  # pragma: no cover - runtime import problems
    EnsembleManager = None
    logger = logging.getLogger("online_processor")
    logger.warning("Initial import of EnsembleManager failed: %s", e)

# If EnsembleManager is None, attempt a late import (handles circular imports)
if EnsembleManager is None:
    try:
        import importlib
        mod = importlib.import_module("models.models")
        EnsembleManager = getattr(mod, "EnsembleManager", None)
        if EnsembleManager is None:
            logging.getLogger("online_processor").warning(
                "Late import succeeded but EnsembleManager not found in module")
    except Exception as e:
        logging.getLogger("online_processor").debug("Late import of models.models failed: %s", e)
# numeric libs
import numpy as np
import pandas as pd
# from collections import Counter для логов
from collections import Counter
# Добавленные импорты для исправления
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pickle
import traceback
# Переменные окружения
MODEL_UPDATE_INTERVAL = int(os.getenv("MODEL_UPDATE_INTERVAL", "60")) # seconds
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1_baseline")
ENSEMBLE_MODELS_DIR = os.getenv("ENSEMBLE_MODELS_DIR", "models")
ADAPTATION_RETRAIN_WINDOWS = int(os.getenv("ADAPTATION_RETRAIN_WINDOWS", "300"))
ADAPTATION_MIN_LABELS = int(os.getenv("ADAPTATION_MIN_LABELS", "100")) # for triggering adaptation from labels
ADAPTATION_COOLDOWN = int(os.getenv("ADAPTATION_COOLDOWN", "3600")) # seconds cooldown between adaptations
# ------------------------
# Конфигурация и логирование (устойчивее)
# ------------------------
LOG_DIR = "/logs"
try:
    os.makedirs(LOG_DIR, exist_ok=True)
except Exception:
    LOG_DIR = "./logs"
    os.makedirs(LOG_DIR, exist_ok=True)
if not os.access(LOG_DIR, os.W_OK):
    LOG_DIR = os.path.abspath("./logs")
    os.makedirs(LOG_DIR, exist_ok=True)
log_file = os.path.join(LOG_DIR, "online_processor.log")
handlers = [logging.StreamHandler()]
try:
    fh = logging.FileHandler(log_file)
    handlers.insert(0, fh)
except Exception as e:
    print(f"WARNING: cannot open log file {log_file} for writing: {e}")
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=handlers
)
logger = logging.getLogger("online_processor")
logger.info("Online processor starting. MODEL_UPDATE_INTERVAL=%s sec, MODEL_VERSION=%s", MODEL_UPDATE_INTERVAL,
            MODEL_VERSION)
# ------------------------
# In-process trackers + lock (fallback; prefer DB-backed state)
# ------------------------
_adaptation_lock = threading.Lock()
_last_adaptation_ts = 0.0
_last_label_count_at_adaptation = 0
# ------------------------
# Константы / Таблицы
# ------------------------
ADAPTATION_TABLE_NAME = "AdaptationActions"
# ------------------------
# Инициализация модели
# ------------------------
from models.online_model import OnlineModel
model = OnlineModel(model_path=os.getenv("MODEL_PATH", "/models/river_model.pkl"))
logger.info("OnlineModel initialized.")
# ------------------------
# Определение отсутствующей функции _build_vector_from_payload для исправления ошибки
# Она использует compute_features_vectorized для consistency с батч-обработкой, возвращает dict фич
def _build_vector_from_payload(payload: Dict, feature_order: Optional[List[str]] = None) -> Dict[str, float]:
    # Вычисляем фичи как в батче
    wf_ids, X_batch, feat_names, _, _ = compute_features_vectorized([payload])
    if len(wf_ids) == 0 or X_batch.shape[0] == 0:
        logger.warning("No features computed from payload")
        return {}
    # Удаляем утечки, как в process_batch
    leaking = ['Label', 'LabelConfirmed', 'WindowFeaturesID']
    keep_idx = [i for i, f in enumerate(feat_names) if f not in leaking]
    X_batch = X_batch[:, keep_idx]
    feat_names = [feat_names[i] for i in keep_idx]
    # Создаем dict фич
    feat_dict = {feat_names[j]: float(X_batch[0, j]) for j in range(X_batch.shape[1])}
    logger.debug("Built vector dict from payload: %s", feat_dict)
    return feat_dict
# ------------------------
# Инициализация EnsembleManager (если доступен/есть модели)
# ------------------------
ensemble_manager = None
if EnsembleManager is not None:
    try:
        # попытка загрузить модели из каталога
        loaded = EnsembleManager.load_models_from_dir(ENSEMBLE_MODELS_DIR)
        # Ensure 'loaded' is always a dictionary
        if loaded is None:
            loaded = {}
        elif isinstance(loaded, tuple):
            loaded = {} # or handle this situation based on what the tuple contains
        # ensure online instance is present under sensible key
        if 'river_model' not in loaded:
            loaded['river_model'] = model # model — ваш OnlineModel instance created earlier
            logger.info("Added online instance 'river_model' into loaded models for ensemble")
        try:
            from models.models import RiverModelAdapter

            loaded['river_model'] = RiverModelAdapter(model, feature_names=getattr(model, '_feature_names', None))
        except Exception:
            loaded['river_model'] = model  # fallback, но лучше логировать
        if loaded:
            ensemble_manager = EnsembleManager(models=loaded)
            logger.info("EnsembleManager created with models: %s", list(loaded.keys()))
        else:
            # create manager with single online model as fallback
            ensemble_manager = EnsembleManager(models={"online": model})
            logger.info("EnsembleManager created with single 'online' model fallback.")
    except Exception as e:
        logger.exception("Failed to init EnsembleManager: %s", e)
        ensemble_manager = None
else:
    logger.info("EnsembleManager class not available; ensemble features disabled.")
try:
    _ensure_prediction_columns()
except Exception as e:
    logger.debug("Initial _ensure_prediction_columns call failed or skipped: %s", e)
# ------------------------
# Утилиты для адаптации (DB-backed last adaptation info)
# ------------------------
def _ensure_adaptation_table():
    """
    Создаёт таблицу AdaptationActions если её нет.
    Структура: ActionID, ModelVersion, Ts, TriggerMetric, OldValue, NewValue, Action, Notes
    Notes может содержать json с произвольными данными, например {"label_count": N}
    """
    try:
        execute(f"""
            IF NOT EXISTS (SELECT * FROM sysobjects WHERE name='{ADAPTATION_TABLE_NAME}' AND xtype='U')
            CREATE TABLE {ADAPTATION_TABLE_NAME} (
                ActionID INT IDENTITY(1,1) PRIMARY KEY,
                ModelVersion NVARCHAR(50),
                Ts DATETIME DEFAULT(GETDATE()),
                TriggerMetric NVARCHAR(100),
                OldValue FLOAT NULL,
                NewValue FLOAT NULL,
                Action NVARCHAR(200),
                Notes NVARCHAR(2000) NULL
            )
        """)
    except Exception as e:
        logger.debug("Could not ensure adaptation table exists: %s", e)
def _read_last_adaptation_info(trigger_metric_filter: Optional[str] = None):
    """
    Возвращает (ts_epoch, label_count) прочитанные из последней строки AdaptationActions, если есть.
    label_count извлекается из Notes, если присутствует.
    """
    try:
        _ensure_adaptation_table()
        q = f"SELECT TOP 1 Ts, Notes FROM {ADAPTATION_TABLE_NAME} "
        if trigger_metric_filter:
            q += f"WHERE TriggerMetric = ? "
            q += "ORDER BY Ts DESC"
            row = read_query(q, (trigger_metric_filter,))
        else:
            q += "ORDER BY Ts DESC"
            row = read_query(q)
        if row and len(row) > 0:
            ts_val = row[0][0]
            notes_val = row[0][1] if len(row[0]) > 1 else None
            ts_epoch = 0.0
            try:
                if hasattr(ts_val, "timetuple"):
                    ts_epoch = float(time.mktime(ts_val.timetuple()))
                else:
                    ts_epoch = float(ts_val)
            except Exception:
                ts_epoch = time.time()
            label_count = None
            if notes_val:
                try:
                    parsed = json.loads(notes_val)
                    label_count = int(parsed.get("label_count")) if parsed.get("label_count") is not None else None
                except Exception:
                    label_count = None
            return ts_epoch, label_count
    except Exception as e:
        logger.debug("Error reading last adaptation info: %s", e)
    return None, None
def _write_adaptation_action(model_version: str, trigger_metric: str, action: str, details: Any = None, label_count: Optional[int] = None):
    """
    Вставляет запись в AdaptationActions с возможным полем label_count в Notes.
    """
    try:
        _ensure_adaptation_table()
        notes = {"details": details} if details is not None else {}
        if label_count is not None:
            notes["label_count"] = int(label_count)
        execute(
            f"INSERT INTO {ADAPTATION_TABLE_NAME} (ModelVersion, TriggerMetric, Action, Notes) VALUES (?, ?, ?, ?)",
            (model_version, trigger_metric, action, json.dumps(notes, ensure_ascii=False))
        )
    except Exception as e:
        logger.debug("Failed to insert AdaptationActions record: %s", e)
# ------------------------
# Инициализация DriftMonitor
# ------------------------
TRACKED_METRICS = ["Pps", "Bps", "EntropySrcIP"]
# adaptation_callback declared later; drift monitor expects it -> define a stub for now and replace after function def
def adaptation_callback_stub(*args, **kwargs):
    logger.debug("adaptation_callback_stub called with args=%s kwargs=%s", args, kwargs)
drift_monitor = DriftMonitor(
    model_version=MODEL_VERSION,
    metrics=TRACKED_METRICS,
    thresholds={"Pps": 100.0, "Bps": 5000.0, "EntropySrcIP": 0.05},
    adaptation_callback=adaptation_callback_stub
)
logger.info("DriftMonitor initialized for metrics: %s", TRACKED_METRICS)
# ------------------------
# FastAPI app
# ------------------------
app = FastAPI(title="Online Processor API")
# Exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(status_code=500, content={"detail": str(exc)})
# ------------------------
# Pydantic models
# ------------------------
class WindowFeatures(BaseModel):
    WindowFeaturesID: int = Field(..., alias="wf_id")
    WindowStart: str = Field(..., alias="window_start")
    WindowEnd: str = Field(..., alias="window_end")
    FlowCount: int = Field(..., alias="flow_count") # Уточнили тип: int для counts
    Pps: float = Field(..., alias="pps")
    Bps: float = Field(..., alias="bps")
    EntropySrcIP: float = Field(..., alias="entropy_srcip")
    EntropyDstIP: float = Field(..., alias="entropy_dstip")
    TopUdpRatio: Optional[float] = Field(None, alias="top_udp_ratio")
    SynRatio: Optional[float] = Field(None, alias="syn_ratio")
    Label: Optional[str] = Field(None, alias="label") # Лейбл всегда str или None
class BatchWindows(BaseModel):
    windows: List[WindowFeatures]
# ------------------------
# Background update loop launch (если у вас есть реализация)
# ------------------------
try:
    threading.Thread(target=background_update_loop, daemon=True).start()
    logger.info("Background update loop started.")
except Exception as e:
    logger.debug("No background_update_loop or failed to start: %s", e)
# ------------------------
# adaptation_callback реализация
# ------------------------
def adaptation_callback(model_version: str, metric_name: str, old_value: Any, new_value: Any):
    """
    Callback, который вызывается детектором дрейфа. Тут можно инициировать действия, например trigger_adaptation.
    Мы сохраняем запись в AdaptationActions и вызываем trigger logic (manual retrain/ensemble) если нужно.
    """
    logger.info("adaptation_callback invoked: model_version=%s metric=%s old=%s new=%s", model_version, metric_name, old_value, new_value)
    try:
        # логируем событие в AdaptationActions
        _write_adaptation_action(model_version, metric_name, "drift_callback_trigger", {"old": old_value, "new": new_value})
        # Можно дополнительно инициировать более тяжёлую процедуру (retrain/ensemble) через /trigger_adaptation endpoint
    except Exception as e:
        logger.debug("adaptation_callback failed to write AdaptationActions: %s", e)
# Обновим drift_monitor.adaptation_callback на настоящую функцию
try:
    drift_monitor.adaptation_callback = adaptation_callback
except Exception:
    logger.debug("Failed to set drift_monitor.adaptation_callback to real function")
# ------------------------
# Endpoints
# ------------------------
@app.get("/")
def root():
    logger.info("Health check /")
    return {"message": "Online Processor API is running."}
@app.get("/health")
def health():
    return {"status": "ok"}
@app.get("/drift/status")
def drift_status(limit: int = 20):
    try:
        status = drift_monitor.get_status()
        try:
            rows = read_query(f"SELECT TOP {limit} * FROM DriftEvents ORDER BY Ts DESC")
            if not rows:
                rows = []
        except Exception as db_exc:
            logger.debug("Could not read DriftEvents table: %s", db_exc)
            rows = []
        return {"status": status, "recent_drift_events": rows}
    except Exception as e:
        logger.exception("Error in /drift/status: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
def _should_trigger_adaptation_by_labels(labeled_count: int) -> Tuple[bool, str]:
    """
    Решение: запускаем адаптацию только если:
      - delta >= ADAPTATION_MIN_LABELS
      - и прошло >= ADAPTATION_COOLDOWN секунд с последней попытки
    Возвращает (should_trigger, reason_str)
    """
    global _last_adaptation_ts, _last_label_count_at_adaptation
    # Попытка прочитать последние значения из БД (если есть)
    try:
        last_ts, last_label_count = _read_last_adaptation_info(trigger_metric_filter="label_accumulation")
        if last_ts is not None:
            _last_adaptation_ts = float(last_ts)
        if last_label_count is not None:
            _last_label_count_at_adaptation = int(last_label_count)
    except Exception as e:
        logger.debug("Could not read last adaptation info from DB: %s", e)
    labels_delta = labeled_count - int(_last_label_count_at_adaptation or 0)
    time_since_last = time.time() - float(_last_adaptation_ts or 0)
    logger.debug("Adaptation check (helper): labeled_count=%s last_label_count=%s delta=%s time_since_last=%.1f",
                 labeled_count, _last_label_count_at_adaptation, labels_delta, time_since_last)
    if labels_delta < ADAPTATION_MIN_LABELS:
        return False, f"delta {labels_delta} < ADAPTATION_MIN_LABELS ({ADAPTATION_MIN_LABELS})"
    if time_since_last < ADAPTATION_COOLDOWN:
        return False, f"cooldown not elapsed: {time_since_last:.1f}s < {ADAPTATION_COOLDOWN}s"
    return True, f"delta {labels_delta} >= {ADAPTATION_MIN_LABELS} and cooldown elapsed"
@app.post("/process_window")
def process_window(window: WindowFeatures):
    try:
        payload = window.dict()
        logger.debug("Incoming window types: FlowCount=%s, Label=%s", type(payload.get("FlowCount")), type(payload.get("Label"))) # Добавленный лог типов
        logger.info("Incoming window data: %s", payload) # Добавленный лог для входящих значений столбцов
        wf_id = payload.pop("WindowFeaturesID")
        label = payload.pop("Label", None)
        metrics_snapshot: Dict[str, Optional[float]] = {
            "Pps": payload.get("Pps"),
            "Bps": payload.get("Bps"),
            "EntropySrcIP": payload.get("EntropySrcIP")
        }
        logger.debug("process_window called wf_id=%s metrics=%s", wf_id, metrics_snapshot)
        try:
            with time_block("drift_process", wf_id=wf_id, model_version=MODEL_VERSION):
                drift_monitor.process_window(metrics_snapshot)
            logger.debug("drift_monitor.process_window executed for wf_id=%s", wf_id)
        except Exception as e:
            logger.exception("Error while calling drift_monitor.process_window: %s", e)
        start_ts = time.time()
        try:
            with time_block("model_predict", wf_id=wf_id, model_version=MODEL_VERSION):
                pred_result = None
                proba_json_str = None
                prob_attack = None
                routed_to_candidate = False
                # --- Canary routing logic (deterministic by wf_id hash) ---
                try:
                    if ensemble_manager is not None and getattr(ensemble_manager, "_canary_info", None):
                        canary = ensemble_manager._canary_info
                        candidate_version = canary.get("version")
                        canary_percent = float(canary.get("percent", 0.0))
                        if candidate_version:
                            try:
                                h = int(hashlib.md5(str(wf_id).encode()).hexdigest()[:8], 16)
                                pct = (h % 10000) / 100.0 # 0.00 .. 99.99
                            except Exception:
                                pct = np.random.rand() * 100.0
                            if pct < canary_percent:
                                # route this window to candidate if candidate present in models
                                with ensemble_manager._lock:
                                    if candidate_version in ensemble_manager.models:
                                        try:
                                            model_obj = ensemble_manager.models[candidate_version]
                                            feat_order = None
                                            if ensemble_manager is not None:
                                                try:
                                                    with ensemble_manager._lock:
                                                        candidate = ensemble_manager._canary_info.get(
                                                            "version") if getattr(ensemble_manager, "_canary_info",
                                                                                  None) else None
                                                        if candidate and candidate in ensemble_manager.models:
                                                            mobj = ensemble_manager.models[candidate]
                                                            feat_order = getattr(mobj, "_feature_names",
                                                                                 None) or getattr(mobj,
                                                                                                  "feature_names",
                                                                                                  None)
                                                except Exception:
                                                    feat_order = None
                                            # get canonical global features from ensemble manager if available
                                            global_feat = None
                                            try:
                                                global_feat = ensemble_manager._global_feature_names
                                            except Exception:
                                                global_feat = None
                                            # build vector using canonical order (fallback to model-specific feat_order if provided)
                                            feat_order_to_use = global_feat or feat_order
                                            # Теперь используем модифицированную _build_vector_from_payload с вычислением производных фич
                                            X_vec = _build_vector_from_payload(payload, feature_order=feat_order_to_use)
                                            # if _build_vector_from_payload returns dict -> convert to list using feat_order_to_use
                                            if isinstance(X_vec, dict):
                                                if feat_order_to_use:
                                                    X_arr = [X_vec.get(f, 0.0) for f in feat_order_to_use]
                                                else:
                                                    # deterministic order
                                                    keys = sorted(X_vec.keys())
                                                    X_arr = [X_vec.get(k, 0.0) for k in keys]
                                                X_vec = np.asarray(X_arr).reshape(1, -1)
                                            else:
                                                X_vec = np.asarray(X_vec)
                                                if X_vec.ndim == 1:
                                                    X_vec = X_vec.reshape(1, -1)
                                            # pass the same global_feat into predict_proba so internal alignment can use it
                                            proba_matrix = ensemble_manager.predict_proba(X_vec,
                                                                                          global_feature_names=feat_order_to_use)
                                            if proba_matrix is not None and proba_matrix.size > 0:
                                                labels_local = getattr(ensemble_manager, "_global_classes", []) or []
                                                # Fallback if len(labels_local) != proba_matrix.shape[1]
                                                if len(labels_local) != proba_matrix.shape[1]:
                                                    logger.warning("Labels len mismatch: %d vs %d - using fallback labels", len(labels_local), proba_matrix.shape[1])
                                                    labels_local = [f"class_{j}" for j in range(proba_matrix.shape[1])]
                                                proba_row = proba_matrix[0].tolist()
                                                proba_dict = {}
                                                for i, val in enumerate(proba_row):
                                                    label = labels_local[i] if i < len(labels_local) else f"c{i}"
                                                    proba_dict[str(label)] = float(val)
                                                proba_json_str = json.dumps(proba_dict, ensure_ascii=False)
                                                argidx = int(np.argmax(proba_matrix[0]))
                                                pred_label_from_candidate = str(labels_local[argidx]) if argidx < len(
                                                    labels_local) else None
                                                pred_result = (pred_label_from_candidate, float(max(proba_matrix[0])),
                                                               float(1.0 - proba_matrix[0, 0]) if len(labels_local) >= 1 else None,
                                                               proba_dict)
                                                try:
                                                    prob_attack = float(
                                                        proba_dict.get('ddos') or proba_dict.get('DDoS') or
                                                        max([v for k, v in proba_dict.items() if
                                                             'ddos' in str(k).lower()] or [0.0])
                                                    )
                                                except Exception:
                                                    prob_attack = None
                                                routed_to_candidate = True
                                                # record that we consumed one canary window (best-effort)
                                                try:
                                                    with ensemble_manager._lock:
                                                        if ensemble_manager._canary_info and 'windows_left' in ensemble_manager._canary_info:
                                                            ensemble_manager._canary_info['windows_left'] = max(
                                                                0, ensemble_manager._canary_info['windows_left'] - 1)
                                                            ensemble_manager._canary_info.setdefault('metrics',
                                                                                                     []).append({
                                                                "wf_id": wf_id,
                                                                "ts": datetime.datetime.utcnow().isoformat(),
                                                                "pred_label": pred_label_from_candidate,
                                                                "prob_attack": prob_attack
                                                            })
                                                except Exception:
                                                    logger.debug(
                                                        "Failed update canary_info.windows_left/metrics (non-critical)")
                                            else:
                                                pred_result = None
                                        except Exception as e:
                                            logger.exception("Canary single-model predict failed for %s: %s",
                                                             candidate_version, e)
                                            pred_result = None
                                    else:
                                        # candidate_version not present in current ensemble models -> fallback to ensemble
                                        logger.debug(
                                            "Candidate version %s not found in ensemble_manager.models; falling back to ensemble",
                                            candidate_version)
                                        pred_result = None
                except Exception:
                    logger.exception("Canary routing logic failed; falling back to ensemble routing")
                    pred_result = None
                # --- Ensemble/Fallback logic ---
                if pred_result is None:
                    if ensemble_manager is not None:
                        try:
                            feat_order = None
                            if ensemble_manager is not None:
                                try:
                                    with ensemble_manager._lock:
                                        candidate = ensemble_manager._canary_info.get(
                                            "version") if getattr(ensemble_manager, "_canary_info", None) else None
                                        if candidate and candidate in ensemble_manager.models:
                                            mobj = ensemble_manager.models[candidate]
                                            feat_order = getattr(mobj, "_feature_names", None) or getattr(mobj,
                                                                                                          "feature_names",
                                                                                                          None)
                                except Exception:
                                    feat_order = None
                            # get canonical global features from ensemble manager if available
                            global_feat = None
                            try:
                                global_feat = ensemble_manager._global_feature_names
                            except Exception:
                                global_feat = None
                            # build vector using canonical order (fallback to model-specific feat_order if provided)
                            feat_order_to_use = global_feat or feat_order
                            # Теперь используем модифицированную _build_vector_from_payload с вычислением производных фич
                            X_vec = _build_vector_from_payload(payload, feature_order=feat_order_to_use)
                            # if _build_vector_from_payload returns dict -> convert to list using feat_order_to_use
                            if isinstance(X_vec, dict):
                                if feat_order_to_use:
                                    X_arr = [X_vec.get(f, 0.0) for f in feat_order_to_use]
                                else:
                                    # deterministic order
                                    keys = sorted(X_vec.keys())
                                    X_arr = [X_vec.get(k, 0.0) for k in keys]
                                X_vec = np.asarray(X_arr).reshape(1, -1)
                            else:
                                X_vec = np.asarray(X_vec)
                                if X_vec.ndim == 1:
                                    X_vec = X_vec.reshape(1, -1)
                            # pass the same global_feat into predict_proba so internal alignment can use it
                            proba_matrix = ensemble_manager.predict_proba(X_vec, global_feature_names=feat_order_to_use)
                            if proba_matrix is not None and proba_matrix.size > 0:
                                labels = getattr(ensemble_manager, "_global_classes", None) or []
                                # Fallback if len(labels) != proba_matrix.shape[1]
                                if len(labels) != proba_matrix.shape[1]:
                                    logger.warning("Labels len mismatch: %d vs %d - using fallback labels", len(labels), proba_matrix.shape[1])
                                    labels = [f"class_{j}" for j in range(proba_matrix.shape[1])]
                                proba_dict = {str(labels[i]): float(proba_matrix[0, i]) for i in
                                              range(proba_matrix.shape[1])}
                                proba_json_str = json.dumps(proba_dict, ensure_ascii=False)
                                argidx = int(np.argmax(proba_matrix[0]))
                                pred_label_from_ens = str(labels[argidx]) if argidx < len(labels) else None
                                pred_result = (pred_label_from_ens, float(max(proba_matrix[0])),
                                               float(1.0 - proba_matrix[0, 0]) if len(labels) >= 1 else None,
                                               proba_dict)
                                try:
                                    prob_attack = float(
                                        proba_dict.get('ddos') or proba_dict.get('DDoS') or
                                        max([v for k, v in proba_dict.items() if 'ddos' in str(k).lower()] or [0.0])
                                    )
                                except Exception:
                                    prob_attack = None
                        except Exception as e:
                            logger.exception("Ensemble predict_proba failed, falling back to online model: %s", e)
                            pred_result = None
                if pred_result is None:
                    # fallback to online model
                    pred_result = model.predict(payload)
        except Exception as e:
            logger.exception("Model predict failed: %s", e)
            raise HTTPException(status_code=500, detail=f"Model predict error: {e}")
        pred_label, prob_predicted, prob_attack_fallback, proba_json_str_from_model = _normalize_predict_result(
            pred_result)
        prob_attack = prob_attack if prob_attack is not None else prob_attack_fallback
        if proba_json_str is None:
            proba_json_str = proba_json_str_from_model
        inference_time = time.time() - start_ts
        final_label = pred_label if pred_label is not None else "unknown"
        ts_str = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        with time_block("db_insert_prediction", wf_id=wf_id, model_version=MODEL_VERSION):
            predictions_id = insert_prediction(
                window_features_id=wf_id,
                ts=ts_str,
                prediction_label=str(pred_label) if pred_label is not None else None,
                prediction_prob_predicted=float(prob_predicted) if prob_predicted is not None else None,
                prediction_prob_attack=float(prob_attack) if prob_attack is not None else None,
                prediction_proba_json=proba_json_str if proba_json_str else None,
                conformal_pvalue=0.0,
                final_label=final_label,
                latency_ms=inference_time * 1000.0
            )
        if label is not None:
            try:
                with time_block("model_learn", wf_id=wf_id, model_version=MODEL_VERSION):
                    model.learn(payload, label, wf_id=wf_id)
            except Exception as e:
                logger.exception("Model learn() failed: %s", e)
            # after storing a labeled sample, optionally trigger ensemble adaptation if enough labels
            try:
                row = read_query("SELECT COUNT(*) FROM WindowFeatures WHERE Label IS NOT NULL")
                labeled_count = _extract_count_from_db_row(row)
                logger.debug("Labeled windows count=%s", labeled_count)
                if ensemble_manager is not None and labeled_count is not None:
                    should_trigger, reason = _should_trigger_adaptation_by_labels(labeled_count)
                    if should_trigger:
                        logger.info("Triggering ensemble adaptation from process_window (labeled_count=%s) reason=%s", labeled_count, reason)
                        version_hint = _get_canary_version_safe()
                        X_val, y_val = get_validation_set_from_db_aligned(limit=ADAPTATION_RETRAIN_WINDOWS,
                                                                          version_hint=version_hint)
                        # Normalize and filter y_val, set invalid to 'benign'
                        numeric_to_name = EnsembleManager.numeric_to_name
                        name_to_numeric = {v: k for k, v in numeric_to_name.items()}
                        # Расширили маппинг для common invalid (из логов)
                        extended_numeric_to_name = {**numeric_to_name, '12': 'benign', '112': 'benign', '28': 'benign', '20': 'benign', '40': 'benign', '272': 'benign'} # Добавьте больше по логам
                        processed_y_val = []
                        for raw_label in y_val:
                            if isinstance(raw_label, str):
                                # нормализуем строку (удаление пробелов/знаков, перевод в lower и т.п.)
                                norm = EnsembleManager._normalize_label_str(raw_label) or str(raw_label).strip().lower()
                                if norm and norm in name_to_numeric:
                                    processed_y_val.append(norm)  # теперь кладём уже нормализованное имя
                                else:
                                    logger.warning(
                                        "Invalid string label %s (normalized='%s') for wf_id=%s — set to 'benign'",
                                        raw_label, norm, wf_id)
                                    processed_y_val.append('benign')
                            else:
                                try:
                                    label_str = str(int(float(raw_label)))
                                    if label_str in extended_numeric_to_name:
                                        processed_y_val.append(extended_numeric_to_name[label_str])
                                    else:
                                        logger.warning(f"Invalid numeric DB label {raw_label} — set to 'benign'")
                                        processed_y_val.append('benign')
                                except ValueError:
                                    logger.warning(f"Non-numeric DB label {raw_label} — set to 'benign'")
                                    processed_y_val.append('benign')
                        y_val = processed_y_val
                        # safety checks before calling apply_adaptation
                        if X_val is not None and y_val is not None and len(y_val) > 0:
                            try:
                                # log validation set sizes and distribution
                                try:
                                    from collections import Counter
                                    logger.info("Adaptation validation set: rows=%s class_dist=%s", getattr(X_val, "shape", len(X_val)), dict(Counter(y_val)))
                                except Exception:
                                    pass
                                # Add check for majority 'benign'
                                y_dist = dict(Counter(y_val))
                                if y_dist.get('benign', 0) / len(y_val) < 0.5:
                                    logger.warning("Validation lacks 'benign' majority — skipping adaptation")
                                else:
                                    accepted, details = ensemble_manager.apply_adaptation(X_val, y_val)
                                    logger.info("Ensemble adaptation result: accepted=%s details_keys=%s", accepted,
                                                list(details.keys()) if isinstance(details, dict) else None)
                                    # persist adaptation action with current label_count in notes
                                    _write_adaptation_action(MODEL_VERSION, 'label_accumulation', 'ensemble_apply_adaptation', details, label_count=labeled_count)
                                    # update in-process trackers (and rely on DB next time)
                                    with _adaptation_lock:
                                        global _last_adaptation_ts, _last_label_count_at_adaptation
                                        _last_adaptation_ts = time.time()
                                        _last_label_count_at_adaptation = int(labeled_count)
                            except Exception as e:
                                logger.exception("apply_adaptation failed: %s", e)
                                # still record attempt
                                _write_adaptation_action(MODEL_VERSION, 'label_accumulation', 'ensemble_apply_adaptation_failed', {"error": str(e)}, label_count=labeled_count)
                        else:
                            logger.debug("Validation set empty or invalid — skipping ensemble.apply_adaptation")
                    else:
                        logger.debug("Not triggering adaptation: %s", reason)
                else:
                    logger.debug("Not enough labelled windows to run ensemble adaptation or ensemble_manager None")
            except Exception as e:
                logger.exception("Failed to trigger ensemble adaptation after label insert: %s", e)
        # Фикс для accuracy: None, если нет label
        acc = None
        try:
            if label is not None:
                acc = model.metric.get() if hasattr(model, "metric") and hasattr(model.metric, "get") else None
        except Exception:
            acc = None
        with time_block("db_insert_inferlog", wf_id=wf_id, model_version=MODEL_VERSION):
            insert_inference_log(wf_id, str(pred_label), inference_time, acc)
        try:
            attack_prob = float(prob_attack) if prob_attack is not None else 0.0
        except Exception:
            attack_prob = 0.0
        try:
            if (str(final_label).strip().lower() == "ddos") or (attack_prob >= 0.7):
                msg = f"Suspected DDoS detected wf_id={wf_id} prob_attack={attack_prob:.3f}"
                extra = {"wf_id": wf_id, "prob_attack": attack_prob, "pred_label": pred_label,
                         "routed_to_candidate": routed_to_candidate}
                send_alert_async(wf_id, predictions_id, "HIGH", msg, extra)
        except Exception:
            logger.exception("Failed to send detection alert")
        return {
            "wf_id": wf_id,
            "prediction": pred_label,
            "probability_predicted": prob_predicted,
            "probability_attack": prob_attack,
            "proba_json": json.loads(proba_json_str) if proba_json_str else None,
            "latency_sec": inference_time,
            "accuracy_metric": acc,
            "predictions_id": predictions_id,
            "routed_to_candidate": routed_to_candidate
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Unhandled error in process_window: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
def _align_incoming_to_wfids(incoming_windows, wf_ids, labels, X_batch, logger):
    """
    Robust alignment of incoming payloads and labels to the order of wf_ids returned by compute_features_vectorized.

    Returns: (aligned_payloads, aligned_labels)

    Strategy:
      1) Canonicalize keys so '1', 1, 1.0 -> "1"; None/NaN -> "__NONE__".
      2) Try direct canonical-key match.
      3) Try matching by searching original payloads' WindowFeaturesID/wf_id fields.
      4) Fallback to next unused original payload (preserves behavior but clearly logged).
    """
    import numpy as _np
    from collections import defaultdict

    def _is_nan(v):
        try:
            return isinstance(v, float) and _np.isnan(v)
        except Exception:
            return False

    def _canon_key(val):
        if val is None or _is_nan(val):
            return "__NONE__"
        # If value is already a string that looks numeric, try convert
        try:
            fv = float(val)
            iv = int(fv)
            if abs(fv - iv) < 1e-9:
                return str(iv)
            else:
                return str(fv)
        except Exception:
            return str(val).strip()

    # Build maps from incoming payloads (canonicalized key -> list of indices)
    payload_map = defaultdict(list)   # key -> list of payload dicts
    index_map = defaultdict(list)     # key -> list of original indices
    raw_keys_list = []
    for i, w in enumerate(incoming_windows):
        raw_wfid = w.get("WindowFeaturesID", w.get("wf_id", None))
        key = _canon_key(raw_wfid)
        payload_map[key].append(w)
        index_map[key].append(i)
        raw_keys_list.append(key)

    # debug snapshot
    logger.debug("Canonical incoming keys (first 30): %s", raw_keys_list[:30])

    aligned_payloads = []
    aligned_labels = []
    used_indices = set()

    # Quick check: if wf_ids is None or empty, just return fallback-by-order
    if not wf_ids:
        logger.warning("wf_ids empty — returning incoming order as-is")
        for i, w in enumerate(incoming_windows):
            aligned_payloads.append(w)
            aligned_labels.append(labels[i] if i < len(labels) else None)
        return aligned_payloads, aligned_labels

    # Attempt alignment for each wf_id in order
    for pos, wfid in enumerate(wf_ids):
        key = _canon_key(wfid)
        chosen = None
        chosen_idx = None

        # 1) direct canonical match available and unused -> take first unused from that bucket
        if key in payload_map:
            # choose first payload in that bucket with unused original index
            for j, orig_idx in enumerate(index_map[key]):
                if orig_idx not in used_indices:
                    chosen = payload_map[key][j]
                    chosen_idx = orig_idx
                    break

        # 2) if not found and wf_id is not None, try string form search across payloads' fields
        if chosen is None and wfid is not None:
            # look for payload where its WindowFeaturesID equals wfid (loose equality)
            for i, w in enumerate(incoming_windows):
                if i in used_indices:
                    continue
                raw_wfid = w.get("WindowFeaturesID", w.get("wf_id", None))
                try:
                    # compare numeric-ish equivalence
                    if raw_wfid == wfid or _canon_key(raw_wfid) == key:
                        chosen = w
                        chosen_idx = i
                        break
                except Exception:
                    pass

        # 3) fallback: take next unused incoming payload (preserve previous behavior but log)
        if chosen is None:
            for i, w in enumerate(incoming_windows):
                if i not in used_indices:
                    chosen = w
                    chosen_idx = i
                    logger.debug("Fallback match for wf_pos=%d wf_id=%r -> using incoming index=%d", pos, wfid, i)
                    break

        # 4) if still None (no payloads left) -> placeholder empty dict
        if chosen is None:
            logger.warning("No payload available for wf_id=%r at position %d — inserting empty payload", wfid, pos)
            aligned_payloads.append({})
            aligned_labels.append(None)
            continue

        # mark used and append
        used_indices.add(chosen_idx)
        aligned_payloads.append(chosen)
        aligned_labels.append(labels[chosen_idx] if chosen_idx < len(labels) else None)

    # final summary logging
    logger.debug(
        "Alignment finished: incoming_count=%d wf_ids=%d aligned=%d used_originals=%d",
        len(incoming_windows), len(wf_ids), len(aligned_payloads), len(used_indices)
    )
    return aligned_payloads, aligned_labels

@app.post("/process_batch")
def process_batch(batch: BatchWindows):
    try:
        incoming_windows = [w.dict() for w in batch.windows]
        logger.info("Incoming batch windows (first 5): %s", incoming_windows[:5])
        if not incoming_windows:
            return {"processed": 0, "results": []}
        # Extract labels separately and remove 'Label' from raw_windows to prevent leak
        labels = []
        for w in incoming_windows:
            raw_label = w.pop('Label', None) # Remove 'Label' from dict
            labels.append(raw_label)
            logger.debug("Raw label for wf_id=%s: %s", w.get('WindowFeaturesID'), raw_label)
        # Now compute features without 'Label'
        wf_ids, X_batch, feat_names, _, _ = compute_features_vectorized(incoming_windows)
        logger.info("Computed batch features with shape %s using feat_names: %s", X_batch.shape, feat_names)
        # Добавленный лог для значений столбцов: имена фич и значения первой строки как словарь
        if X_batch.shape[0] > 0:
            first_row_dict = dict(zip(feat_names, X_batch[0]))
            logger.info("Computed features first row values: %s", first_row_dict)
        # Drop any remaining leaking columns
        leaking = ['Label', 'LabelConfirmed', 'WindowFeaturesID']
        keep_idx = [i for i, f in enumerate(feat_names) if f not in leaking]
        X_batch = X_batch[:, keep_idx]
        feat_names = [feat_names[i] for i in keep_idx]
        logger.info("Dropped leaking from X_batch: shape=%s feat_names=%s", X_batch.shape, feat_names)

        # Perform alignment: align labels/payloads to wf_ids order (X_batch assumed in wf_ids order)
        try:
            # ensure wf_ids is list-like
            if wf_ids is None:
                wf_ids = []
            # sanity check
            if X_batch is not None:
                try:
                    assert len(wf_ids) == X_batch.shape[0]
                except AssertionError:
                    logger.warning(
                        "Assertion failed: len(wf_ids) != X_batch.shape[0] — proceeding with best-effort alignment")
            # Call aligner
            incoming_windows_aligned, labels_aligned = _align_incoming_to_wfids(incoming_windows, wf_ids, labels,
                                                                                X_batch, logger)

            # Replace original lists for downstream code so all subsequent loops use aligned versions
            incoming_windows = incoming_windows_aligned
            labels = labels_aligned

            # Report some samples to logs for easy debugging
            logger.info("Post-alignment sample (first 10): wf_ids=%s | labels=%s",
                        wf_ids[:10], labels[:10])
        except Exception as e:
            logger.exception("Batch alignment failed: %s; falling back to original incoming order", e)
        # ---------- END ALIGNMENT PATCH ----------
        # Validate labels and prepare processed_labels for adaptation
        numeric_to_name = EnsembleManager.numeric_to_name
        name_to_numeric = {v: k for k, v in numeric_to_name.items()}
        # Расширили маппинг для common invalid (из логов)
        extended_numeric_to_name = {**numeric_to_name, '12': 'benign', '112': 'benign', '28': 'benign', '20': 'benign', '40': 'benign', '272': 'benign'} # Добавьте больше по логам
        processed_labels = []
        valid_rows_idx = []
        for j, raw_label in enumerate(labels):
            if raw_label is not None:
                if isinstance(raw_label, str):
                    # нормализуем строку (удаление пробелов/знаков, перевод в lower и т.п.)
                    norm = EnsembleManager._normalize_label_str(raw_label) or str(raw_label).strip().lower()
                    if norm and norm in name_to_numeric:
                        processed_labels.append(norm)  # теперь кладём уже нормализованное имя
                        valid_rows_idx.append(j)
                    else:
                        logger.warning("Invalid string label %s (normalized='%s') for wf_id=%s — set to 'benign'",
                                       raw_label, norm, incoming_windows[j].get('WindowFeaturesID'))
                        processed_labels.append('benign')
                        valid_rows_idx.append(j)
                else:
                    try:
                        label_str = str(int(float(raw_label)))
                        if label_str in extended_numeric_to_name:
                            processed_labels.append(extended_numeric_to_name[label_str])
                            valid_rows_idx.append(j)
                        else:
                            logger.warning(f"Invalid numeric label {raw_label} for wf_id={incoming_windows[j]['WindowFeaturesID']} — set to 'benign'")
                            processed_labels.append('benign')
                            valid_rows_idx.append(j)
                    except ValueError:
                        logger.warning(f"Non-numeric label {raw_label} for wf_id={incoming_windows[j]['WindowFeaturesID']} — set to 'benign'")
                        processed_labels.append('benign')
                        valid_rows_idx.append(j)
            else:
                processed_labels.append(None)
        results = []
        processed = 0
        for i, row in enumerate(incoming_windows):
            wf_id = row.get("WindowFeaturesID")
            label = labels[i] # Original label for learning
            start_ts = time.time()
            routed_to_candidate = False
            try:
                with time_block("model_predict", wf_id=wf_id, model_version=MODEL_VERSION):
                    pred_result = None
                    proba_json_str = None
                    prob_attack = None
                    # X_vec для этого окна из батча (уже с производными фичами)
                    X_vec = X_batch[i:i+1] # shape (1, M)
                    # Canary routing (deterministic by wf_id)
                    try:
                        if ensemble_manager is not None and getattr(ensemble_manager, "_canary_info", None):
                            canary = ensemble_manager._canary_info
                            candidate_version = canary.get("version")
                            canary_percent = float(canary.get("percent", 0.0))
                            if candidate_version:
                                try:
                                    h = int(hashlib.md5(str(wf_id).encode()).hexdigest()[:8], 16)
                                    pct = (h % 10000) / 100.0
                                except Exception:
                                    pct = np.random.rand() * 100.0
                                if pct < canary_percent:
                                    with ensemble_manager._lock:
                                        if candidate_version in ensemble_manager.models:
                                            try:
                                                model_obj = ensemble_manager.models[candidate_version]
                                                feat_order = None
                                                if ensemble_manager is not None:
                                                    try:
                                                        with ensemble_manager._lock:
                                                            candidate = ensemble_manager._canary_info.get(
                                                                "version") if getattr(ensemble_manager, "_canary_info",
                                                                                      None) else None
                                                            if candidate and candidate in ensemble_manager.models:
                                                                mobj = ensemble_manager.models[candidate]
                                                                feat_order = getattr(mobj, "_feature_names",
                                                                                     None) or getattr(mobj,
                                                                                                      "feature_names",
                                                                                                      None)
                                                    except Exception:
                                                        feat_order = None
                                                # Используем предвычисленный X_vec (уже с фичами для обучения)
                                                p, cls = ensemble_manager._predict_proba_model(model_obj, X_vec)
                                                if p is not None and p.size > 0:
                                                    labels_local = [str(c) for c in cls]
                                                    # Fallback if len(labels_local) != p.shape[1]
                                                    if len(labels_local) != p.shape[1]:
                                                        logger.warning("Labels_local len mismatch: %d vs %d - using fallback labels", len(labels_local), p.shape[1])
                                                        labels_local = [f"class_{j}" for j in range(p.shape[1])]
                                                    proba_dict = {labels_local[i]: float(p[0, i]) for i in
                                                                  range(p.shape[1])}
                                                    proba_json_str = json.dumps(proba_dict, ensure_ascii=False)
                                                    argidx = int(np.argmax(p[0]))
                                                    pred_label_from_candidate = labels_local[argidx] if argidx < len(
                                                        labels_local) else None
                                                    pred_result = (pred_label_from_candidate, float(max(p[0])),
                                                                   float(1.0 - p[0, 0]) if len(
                                                                       labels_local) >= 1 else None,
                                                                   proba_dict)
                                                    try:
                                                        prob_attack = float(
                                                            proba_dict.get('ddos') or proba_dict.get('DDoS') or
                                                            max([v for k, v in proba_dict.items() if
                                                                 'ddos' in str(k).lower()] or [0.0])
                                                        )
                                                    except Exception:
                                                        prob_attack = None
                                                    routed_to_candidate = True
                                                    try:
                                                        with ensemble_manager._lock:
                                                            if ensemble_manager._canary_info and 'windows_left' in ensemble_manager._canary_info:
                                                                ensemble_manager._canary_info['windows_left'] = max(
                                                                    0,
                                                                    ensemble_manager._canary_info['windows_left'] - 1)
                                                                ensemble_manager._canary_info.setdefault('metrics',
                                                                                                         []).append({
                                                                    "wf_id": wf_id,
                                                                    "ts": datetime.datetime.utcnow().isoformat(),
                                                                    "pred_label": pred_label_from_candidate,
                                                                    "prob_attack": prob_attack
                                                                })
                                                    except Exception:
                                                        logger.debug(
                                                            "Failed update canary_info.windows_left/metrics (non-critical)")
                                                else:
                                                    pred_result = None
                                            except Exception as e:
                                                logger.exception("Batch canary single-model predict failed for %s: %s",
                                                                 candidate_version, e)
                                                pred_result = None
                                        else:
                                            logger.debug(
                                                "Candidate version %s not found in ensemble_manager.models; fallback",
                                                candidate_version)
                                            pred_result = None
                    except Exception:
                        logger.exception("Batch canary routing failed; fallback to ensemble/online")
                        pred_result = None
                    # Ensemble fallback
                    if pred_result is None:
                        if ensemble_manager is not None:
                            try:
                                feat_order = None
                                if ensemble_manager is not None:
                                    try:
                                        with ensemble_manager._lock:
                                            candidate = ensemble_manager._canary_info.get(
                                                "version") if getattr(ensemble_manager, "_canary_info", None) else None
                                            if candidate and candidate in ensemble_manager.models:
                                                mobj = ensemble_manager.models[candidate]
                                                feat_order = getattr(mobj, "_feature_names", None) or getattr(mobj,
                                                                                                              "feature_names",
                                                                                                              None)
                                    except Exception:
                                        feat_order = None
                                # Используем предвычисленный X_vec (уже с фичами для обучения)
                                proba_matrix = ensemble_manager.predict_proba(X_vec)
                                if proba_matrix is not None and proba_matrix.size > 0:
                                    ens_labels = getattr(ensemble_manager, "_global_classes", []) or []
                                    # Fallback if len(ens_labels) != proba_matrix.shape[1]
                                    if len(ens_labels) != proba_matrix.shape[1]:
                                        logger.warning("Ens_labels len mismatch: %d vs %d - using fallback labels", len(ens_labels), proba_matrix.shape[1])
                                        ens_labels = [f"class_{j}" for j in range(proba_matrix.shape[1])]
                                    if ens_labels and 'webddos' in ens_labels:
                                        web_idx = ens_labels.index('webddos')
                                        # only trigger if every sample predicted webddos
                                        if np.all(np.argmax(proba_matrix, axis=1) == web_idx):
                                            logger.warning(
                                                "Detected ensemble-only 'webddos' predictions -> applying small benign boost")
                                            if 'benign' in ens_labels:
                                                benign_idx = ens_labels.index('benign')
                                                proba_matrix[:, benign_idx] = proba_matrix[:, benign_idx] + 0.25
                                                proba_matrix = proba_matrix / proba_matrix.sum(axis=1, keepdims=True)
                                    else:
                                        logger.debug(
                                            "Skipping webddos-bias correction: 'webddos' not in ensemble global_labels (%s)",
                                            ens_labels)
                                    proba_dict = {str(ens_labels[i]): float(proba_matrix[0, i]) for i in
                                                  range(proba_matrix.shape[1])}
                                    proba_json_str = json.dumps(proba_dict, ensure_ascii=False)
                                    argidx = int(np.argmax(proba_matrix[0]))
                                    pred_label_from_ens = str(ens_labels[argidx]) if argidx < len(ens_labels) else None
                                    pred_result = (pred_label_from_ens, float(max(proba_matrix[0])),
                                                   float(1.0 - proba_matrix[0, 0]) if len(ens_labels) >= 1 else None,
                                                   proba_dict)
                                    try:
                                        prob_attack = float(
                                            proba_dict.get('ddos') or proba_dict.get('DDoS') or
                                            max([v for k, v in proba_dict.items() if 'ddos' in str(k).lower()] or [0.0])
                                        )
                                    except Exception:
                                        prob_attack = None
                            except Exception as e:
                                logger.exception("Batch ensemble predict_proba failed, fallback: %s", e)
                                pred_result = None
                    if pred_result is None:
                        pred_result = model.predict(row)
                # normalize and persist same as single processing
                pred_label, prob_predicted, prob_attack_fallback, proba_json_str_from_model = _normalize_predict_result(
                    pred_result)
                prob_attack = prob_attack if prob_attack is not None else prob_attack_fallback
                if proba_json_str is None:
                    proba_json_str = proba_json_str_from_model
                inference_time = time.time() - start_ts
                final_label = pred_label if pred_label is not None else "unknown"
                ts_str = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
                with time_block("db_insert_prediction", wf_id=wf_id, model_version=MODEL_VERSION):
                    predictions_id = insert_prediction(
                        window_features_id=wf_id,
                        ts=ts_str,
                        prediction_label=str(pred_label) if pred_label is not None else None,
                        prediction_prob_predicted=float(prob_predicted) if prob_predicted is not None else None,
                        prediction_prob_attack=float(prob_attack) if prob_attack is not None else None,
                        prediction_proba_json=proba_json_str if proba_json_str else None,
                        conformal_pvalue=0.0,
                        final_label=final_label,
                        latency_ms=inference_time * 1000.0
                    )
                # Фикс для accuracy: None, если нет label
                acc = None
                try:
                    if label is not None:
                        acc = model.metric.get() if hasattr(model, "metric") and hasattr(model.metric, "get") else None
                except Exception:
                    acc = None
                with time_block("db_insert_inferlog", wf_id=wf_id, model_version=MODEL_VERSION):
                    insert_inference_log(wf_id, str(pred_label), inference_time, acc)
                # send alert if DDoS or high prob
                try:
                    attack_prob = float(prob_attack) if prob_attack is not None else 0.0
                except Exception:
                    attack_prob = 0.0
                try:
                    if (str(final_label).strip().lower() == "ddos") or (attack_prob >= 0.7):
                        msg = f"Suspected DDoS detected wf_id={wf_id} prob_attack={attack_prob:.3f}"
                        extra = {"wf_id": wf_id, "prob_attack": attack_prob, "pred_label": pred_label,
                                 "routed_to_candidate": routed_to_candidate}
                        send_alert_async(wf_id, predictions_id, "HIGH", msg, extra)
                except Exception:
                    logger.exception("Failed to send detection alert in batch")
                processed += 1
                results.append({
                    "wf_id": wf_id,
                    "prediction": pred_label,
                    "probability_predicted": prob_predicted,
                    "probability_attack": prob_attack,
                    "proba_json": json.loads(proba_json_str) if proba_json_str else None,
                    "latency_sec": inference_time,
                    "accuracy_metric": acc,
                    "predictions_id": predictions_id,
                    "error": None,
                    "routed_to_candidate": routed_to_candidate
                })
            except Exception as e:
                logger.exception("Error processing wf_id=%s in batch: %s", wf_id, e)
                results.append({
                    "wf_id": wf_id,
                    "prediction": None,
                    "probability_predicted": None,
                    "probability_attack": None,
                    "proba_json": None,
                    "latency_sec": None,
                    "accuracy_metric": None,
                    "predictions_id": None,
                    "error": str(e),
                    "routed_to_candidate": False
                })
        # Фикс для batch accuracy, если есть labels
        labels_in_batch = [labels[j] for j in range(len(labels)) if labels[j] is not None]
        preds_in_batch = [res["prediction"] for res in results if res["prediction"] is not None]
        batch_acc = None
        if labels_in_batch and len(labels_in_batch) == len(preds_in_batch):
            batch_acc = accuracy_score(labels_in_batch, preds_in_batch)
            for res in results:
                res["batch_accuracy"] = batch_acc # Добавляем в output
        # after batch process, if labels present in batch, consider adaptation
        try:
            any_label = any([labels[j] for j in range(len(labels))])
            if any_label and ensemble_manager is not None:
                row = read_query("SELECT COUNT(*) FROM WindowFeatures WHERE Label IS NOT NULL")
                labeled_count = _extract_count_from_db_row(row)
                if labeled_count is not None:
                    should_trigger, reason = _should_trigger_adaptation_by_labels(labeled_count)
                    if should_trigger:
                        logger.info("Triggering ensemble adaptation after batch processing (labeled_count=%s) reason=%s",
                                    labeled_count, reason)
                        version_hint = _get_canary_version_safe()
                        X_val, y_val = get_validation_set_from_db_aligned(limit=ADAPTATION_RETRAIN_WINDOWS,
                                                                          version_hint=version_hint)
                        # Normalize y_val, set invalid to 'benign'
                        numeric_to_name = EnsembleManager.numeric_to_name
                        name_to_numeric = {v: k for k, v in numeric_to_name.items()}
                        # Расширили маппинг
                        extended_numeric_to_name = {**numeric_to_name, '12': 'benign', '112': 'benign', '28': 'benign', '20': 'benign', '40': 'benign', '272': 'benign'}
                        processed_y_val = []
                        for raw_label in y_val:
                            if isinstance(raw_label, str):
                                # нормализуем строку (удаление пробелов/знаков, перевод в lower и т.п.)
                                norm = EnsembleManager._normalize_label_str(raw_label) or str(raw_label).strip().lower()
                                if norm and norm in name_to_numeric:
                                    processed_y_val.append(norm)  # теперь кладём уже нормализованное имя
                                else:
                                    logger.warning(
                                        "Invalid string label %s (normalized='%s') — set to 'benign'",
                                        raw_label, norm)
                                    processed_y_val.append('benign')
                            else:
                                try:
                                    label_str = str(int(float(raw_label)))
                                    if label_str in extended_numeric_to_name:
                                        processed_y_val.append(extended_numeric_to_name[label_str])
                                    else:
                                        logger.warning(f"Invalid numeric DB label {raw_label} — set to 'benign'")
                                        processed_y_val.append('benign')
                                except ValueError:
                                    logger.warning(f"Non-numeric DB label {raw_label} — set to 'benign'")
                                    processed_y_val.append('benign')
                        y_val = processed_y_val
                        # safety checks before calling apply_adaptation
                        if X_val is not None and y_val is not None and len(y_val) > 0:
                            try:
                                # log validation set sizes and distribution
                                try:
                                    logger.info("Adaptation validation set (batch): rows=%s class_dist=%s", getattr(X_val, "shape", len(X_val)), dict(Counter(y_val)))
                                except Exception:
                                    pass
                                # Add check for majority 'benign' and >=2 classes
                                y_dist = dict(Counter(y_val))
                                unique_classes = len(y_dist)
                                if unique_classes < 2:
                                    logger.warning("Validation has <2 unique classes; skipping adaptation")
                                elif y_dist.get('benign', 0) / len(y_val) < 0.5:
                                    logger.warning("Validation lacks 'benign' majority — skipping adaptation")
                                else:
                                    accepted, details = ensemble_manager.apply_adaptation(X_val, y_val)
                                    logger.info("Ensemble adaptation result: accepted=%s details_keys=%s", accepted,
                                                list(details.keys()) if isinstance(details, dict) else None)
                                    # persist adaptation action with current label_count in notes
                                    _write_adaptation_action(MODEL_VERSION, 'label_accumulation', 'ensemble_apply_adaptation', details, label_count=labeled_count)
                                    # update in-process trackers (and rely on DB next time)
                                    with _adaptation_lock:
                                        global _last_adaptation_ts, _last_label_count_at_adaptation
                                        _last_adaptation_ts = time.time()
                                        _last_label_count_at_adaptation = int(labeled_count)
                            except Exception as e:
                                logger.exception("apply_adaptation failed: %s", e)
                                # still record attempt
                                _write_adaptation_action(MODEL_VERSION, 'label_accumulation', 'ensemble_apply_adaptation_failed', {"error": str(e)}, label_count=labeled_count)
                        else:
                            logger.debug("Validation set empty or invalid — skipping ensemble.apply_adaptation")
                    else:
                        logger.debug("Not triggering adaptation: %s", reason)
                else:
                    logger.debug("Not enough labelled windows to run ensemble adaptation or ensemble_manager None")
        except Exception as e:
            logger.exception("Failed to trigger ensemble adaptation after batch: %s", e)
        return {"processed": processed, "results": results}
    except Exception as e:
        logger.exception("Unhandled error in process_batch: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
@app.post("/trigger_adaptation")
def trigger_adaptation(metric_name: str, strategy: str = "retrain", retrain_windows: int = ADAPTATION_RETRAIN_WINDOWS):
    try:
        _ensure_adaptation_table()
        _write_adaptation_action(MODEL_VERSION, metric_name, f"manual_{strategy}", {"note": "manual_trigger"})
        try:
            adaptation_callback(MODEL_VERSION, metric_name, None, None)
        except Exception as e:
            logger.debug("adaptation_callback raised in trigger_adaptation: %s", e)
        if strategy == "ensemble" and ensemble_manager is not None:
            try:
                version_hint = None
                try:
                    version_hint = _get_canary_version_safe()
                except Exception:
                    canary_info = getattr(ensemble_manager, "_canary_info", None)
                    if isinstance(canary_info, dict):
                        version_hint = canary_info.get("version")
                X_val, y_val = get_validation_set_from_db_aligned(limit=retrain_windows, version_hint=version_hint)
                numeric_to_name = EnsembleManager.numeric_to_name
                name_to_numeric = {v: k for k, v in numeric_to_name.items()}
                extended_numeric_to_name = {**numeric_to_name, '12': 'benign', '112': 'benign', '28': 'benign', '20': 'benign', '40': 'benign', '272': 'benign'}
                processed_y_val = []
                for raw_label in y_val:
                    if isinstance(raw_label, str):
                        norm = EnsembleManager._normalize_label_str(raw_label) or str(raw_label).strip().lower()
                        if norm and norm in name_to_numeric:
                            processed_y_val.append(norm)
                        else:
                            logger.warning("Invalid string label %s (normalized='%s') — set to 'benign'", raw_label, norm)
                            processed_y_val.append('benign')
                    else:
                        try:
                            label_str = str(int(float(raw_label)))
                            if label_str in extended_numeric_to_name:
                                processed_y_val.append(extended_numeric_to_name[label_str])
                            else:
                                logger.warning(f"Invalid numeric DB label {raw_label} — set to 'benign'")
                                processed_y_val.append('benign')
                        except ValueError:
                            logger.warning(f"Non-numeric DB label {raw_label} — set to 'benign'")
                            processed_y_val.append('benign')
                y_val = processed_y_val
                if X_val is not None and y_val is not None and len(y_val) > 0:
                    y_dist = dict(Counter(y_val))
                    unique_classes = len(y_dist)
                    if unique_classes < 2:
                        logger.warning("Validation has <2 unique classes; skipping adaptation")
                    elif y_dist.get('benign', 0) / len(y_val) < 0.5:
                        logger.warning("Validation lacks 'benign' majority — skipping adaptation")
                    else:
                        accepted, details = ensemble_manager.apply_adaptation(X_val, y_val)
                        _write_adaptation_action(MODEL_VERSION, metric_name, f"manual_ensemble_{'accepted' if accepted else 'rejected'}", details)
                else:
                    logger.debug("Validation set empty — skipping manual ensemble adaptation")
            except Exception:
                logger.exception("Manual ensemble adaptation failed")
        return {"status": "ok", "message": "adaptation triggered"}
    except Exception as e:
        logger.exception("Error in trigger_adaptation: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
@app.post("/reload_models")
def reload_models():
    global ensemble_manager
    try:
        loaded = EnsembleManager.load_models_from_dir(ENSEMBLE_MODELS_DIR)
        if loaded is None:
            loaded = {}
        # preserve existing online/river model instance if needed
        if 'river_model' not in loaded:
            loaded['river_model'] = model
        ensemble_manager = EnsembleManager(models=loaded)
        logger.info("Reloaded ensemble models from dir, models=%s", list(loaded.keys()))
        return {"status": "ok", "loaded": list(loaded.keys())}
    except Exception as e:
        logger.exception("reload_models failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))