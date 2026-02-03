# detector.py (updated)
import datetime
import logging
import os
import time
from typing import Dict, Callable, Iterable, Optional, Any
from collections import deque
import statistics
import threading

from db_client import read_query, execute
from river.drift import ADWIN

logger = logging.getLogger("online_processor.detector")

# fallback logs
FALLBACK_DIR = os.environ.get("LOG_DIR", "./logs")
os.makedirs(FALLBACK_DIR, exist_ok=True)
FALLBACK_DRIFT_LOG = os.path.join(FALLBACK_DIR, "drift_events_failed_inserts.log")


class DriftMonitor:
    """
    Надёжный DriftMonitor поверх river.drift.ADWIN с дебаунсом / подтверждением / cooldown.
    Настройки через env:
      DRIFT_DELTA, DRIFT_CLOCK, DRIFT_GRACE, DRIFT_MAX_BUCKETS
      DRIFT_MIN_SAMPLES (int, default 30)
      DRIFT_VOTES_REQUIRED (int, default 2)
      DRIFT_COOLDOWN (sec, default 300)
      DRIFT_WINDOW (int, window size для оценки дисперсии, default 50)
      DRIFT_MIN_RELATIVE_DELTA_PCT (float, percent, default 5.0)
    """

    def __init__(
        self,
        model_version: str,
        metrics: Iterable[str],
        thresholds: Optional[Dict[str, float]] = None,
        adaptation_callback: Optional[Callable[[str, str, Optional[float], float], None]] = None
    ):
        self.model_version = model_version
        self.metrics = list(metrics)
        self.adaptation_callback = adaptation_callback

        # ADWIN params from env (safe fallbacks)
        try:
            delta = float(os.getenv("DRIFT_DELTA", "0.002"))
        except Exception:
            delta = 0.002
        try:
            clock = int(os.getenv("DRIFT_CLOCK", "32"))
        except Exception:
            clock = 32
        try:
            grace = int(os.getenv("DRIFT_GRACE", "10"))
        except Exception:
            grace = 10
        try:
            max_buckets = int(os.getenv("DRIFT_MAX_BUCKETS", "5"))
        except Exception:
            max_buckets = 5

        # new controls
        try:
            self.min_samples = int(os.getenv("DRIFT_MIN_SAMPLES", "30"))
        except Exception:
            self.min_samples = 30
        try:
            self.votes_required = int(os.getenv("DRIFT_VOTES_REQUIRED", "2"))
        except Exception:
            self.votes_required = 2
        try:
            self.cooldown_sec = int(os.getenv("DRIFT_COOLDOWN", "300"))
        except Exception:
            self.cooldown_sec = 300
        try:
            self.window_size = int(os.getenv("DRIFT_WINDOW", "50"))
        except Exception:
            self.window_size = 50
        try:
            self.min_relative_delta_pct = float(os.getenv("DRIFT_MIN_RELATIVE_DELTA_PCT", "5.0"))
        except Exception:
            self.min_relative_delta_pct = 5.0

        # create ADWIN detectors robustly (different river versions support different args)
        self.detectors: Dict[str, ADWIN] = {}
        for m in self.metrics:
            try:
                det = ADWIN(delta=delta, clock=clock, grace_period=grace, max_buckets=max_buckets)  # type: ignore
            except TypeError:
                try:
                    det = ADWIN(delta=delta, clock=clock)  # type: ignore
                except Exception:
                    det = ADWIN(delta=delta)
            self.detectors[m] = det

        # state for confirmation, cooldown and basic stats
        self.last_values: Dict[str, Optional[float]] = {m: None for m in self.metrics}
        self.thresholds = thresholds or {}
        self._value_windows: Dict[str, deque] = {m: deque(maxlen=self.window_size) for m in self.metrics}
        self._detection_counts: Dict[str, int] = {m: 0 for m in self.metrics}
        self._last_detection_ts: Dict[str, Optional[float]] = {m: None for m in self.metrics}
        self._lock = threading.Lock()

        logger.info(
            "DriftMonitor initialized model_version=%s metrics=%s (delta=%s clock=%s grace=%s max_buckets=%s) min_samples=%s votes=%s cooldown=%ss window=%s min_rel_pct=%s",
            self.model_version, self.metrics, delta, clock, grace, max_buckets,
            self.min_samples, self.votes_required, self.cooldown_sec, self.window_size, self.min_relative_delta_pct
        )

    # ---------- SQL helpers (unchanged) ----------
    @staticmethod
    def _safe_get_first_value(rows: Any, keys):
        if not rows:
            return None
        row = rows[0]
        if isinstance(row, dict):
            for k in keys:
                if k in row:
                    return row[k]
            return next(iter(row.values()), None)
        if isinstance(row, (list, tuple)):
            return row[0] if row else None
        return None

    @staticmethod
    def _get_next_drift_id() -> int:
        try:
            rows = read_query("SELECT ISNULL(MAX(DriftID), 0) AS maxid FROM DriftEvents")
            maxid = DriftMonitor._safe_get_first_value(rows, ["maxid", "MAX(DriftID)"])
            if maxid is None:
                return 1
            return int(maxid) + 1
        except Exception as e:
            logger.exception("Cannot get next DriftID, default to 1: %s", e)
            return 1

    def _ensure_modelversion_exists(self):
        try:
            sql = """
            IF NOT EXISTS (SELECT 1 FROM ModelVersions WHERE ModelVersion = ?)
            INSERT INTO ModelVersions (ModelVersion, CreatedAt) VALUES (?, GETDATE())
            """
            execute(sql, (self.model_version, self.model_version))
        except Exception as e:
            logger.debug("ModelVersions ensure failed (continuing): %s", e)

    def _write_fallback(self, metric_name: str, old_value: Optional[float], new_value: Optional[float], description: str, ts_str: str):
        try:
            safe_desc = (description or "").replace('"', "'")
            old_s = '' if old_value is None else str(old_value)
            new_s = '' if new_value is None else str(new_value)
            line = f'"{ts_str}","{self.model_version}","{metric_name}",{old_s},{new_s},"{safe_desc}"\n'
            with open(FALLBACK_DRIFT_LOG, "a", encoding="utf-8") as f:
                f.write(line)
            logger.warning("Fallback drift event written to %s", FALLBACK_DRIFT_LOG)
        except Exception:
            logger.exception("Failed to write fallback drift event")

    def _insert_drift_event(self, metric_name: str, old_value: Optional[float], new_value: Optional[float], description: str):
        try:
            self._ensure_modelversion_exists()
        except Exception:
            logger.debug("ensure_modelversion_exists failed (continuing)")

        ts = datetime.datetime.utcnow()
        ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")

        # Respect cooldown: if last detection for this metric is too recent, don't write DB event.
        last_ts = self._last_detection_ts.get(metric_name)
        if last_ts is not None:
            if time.time() - last_ts < self.cooldown_sec:
                logger.info("Skipping DB insert for %s: within cooldown (%.1fs left)", metric_name, max(0.0, self.cooldown_sec - (time.time() - last_ts)))
                return

        sql_no_id = """
            INSERT INTO DriftEvents (ModelVersion, Ts, MetricName, OldValue, NewValue, Description)
            VALUES (?, ?, ?, ?, ?, ?)
        """
        params_no_id = (self.model_version, ts_str, metric_name, old_value, new_value, description)
        try:
            execute(sql_no_id, params_no_id)
            logger.info("DriftEvents insert (no id) succeeded for metric=%s", metric_name)
            return
        except Exception as e:
            logger.debug("Insert without DriftID failed: %s", e)

        try:
            drift_id = self._get_next_drift_id()
            sql_with_id = """
                INSERT INTO DriftEvents (DriftID, ModelVersion, Ts, MetricName, OldValue, NewValue, Description)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """
            params_with_id = (drift_id, self.model_version, ts_str, metric_name, old_value, new_value, description)
            execute(sql_with_id, params_with_id)
            logger.info("DriftEvents insert (with id=%s) succeeded", drift_id)
            return
        except Exception as e:
            logger.exception("Insert with explicit DriftID failed: %s", e)
            try:
                self._write_fallback(metric_name, old_value, new_value, description, ts_str)
            except Exception:
                logger.exception("Fallback write failed too")

    # ---------- core methods (updated) ----------
    def update_metric(self, metric_name: str, value: Optional[float]):
        if metric_name not in self.detectors:
            logger.debug("Attempt to update unknown metric '%s'", metric_name)
            return

        if value is None:
            logger.debug("Metric %s value is None — пропускаю", metric_name)
            return

        detector = self.detectors[metric_name]

        with self._lock:
            last = self.last_values.get(metric_name)
            # add to rolling window for variance/robust checks
            try:
                self._value_windows[metric_name].append(float(value))
            except Exception:
                try:
                    self._value_windows[metric_name].append(value)
                except Exception:
                    pass

            # compute a robust old estimate candidate (mean of window if available)
            window = list(self._value_windows[metric_name])
            prev_est = getattr(detector, "estimation", None)
            # if prev_est is None and we have enough samples, use window mean
            if prev_est is None and len(window) >= max(1, min(self.min_samples, len(window))):
                try:
                    prev_est = float(statistics.mean(window))
                except Exception:
                    prev_est = prev_est

        # call detector.update outside lock to avoid blocking long operations inside ADWIN
        try:
            result = detector.update(value)
        except Exception as e:
            logger.exception("Ошибка при вызове ADWIN.update: %s", e)
            with self._lock:
                try:
                    self.last_values[metric_name] = float(value)
                except Exception:
                    self.last_values[metric_name] = value
            return

        # Interpret result as change flag
        change_detected = False
        if isinstance(result, bool):
            change_detected = result
        else:
            change_detected = bool(
                getattr(detector, "change_detected", False)
                or getattr(detector, "detected_change", False)
                or getattr(detector, "change", False)
                or getattr(detector, "drift_detected", False)
            )

        # update last value and post-estimates
        try:
            with self._lock:
                self.last_values[metric_name] = float(value)
        except Exception:
            with self._lock:
                self.last_values[metric_name] = value

        post_est = getattr(detector, "estimation", None)

        logger.debug(
            "Metric %s updated: value=%s change_detected=%s prev_est=%s post_est=%s window_len=%d",
            metric_name, value, change_detected, prev_est, post_est, len(self._value_windows[metric_name])
        )

        # Early exit: not enough samples yet
        with self._lock:
            current_window_len = len(self._value_windows[metric_name])
        if current_window_len < self.min_samples:
            logger.debug("Metric %s: not enough samples for reliable detection (%d/%d)", metric_name, current_window_len, self.min_samples)
            # optionally decay detection count to avoid accumulation before min_samples achieved
            with self._lock:
                self._detection_counts[metric_name] = max(0, self._detection_counts[metric_name] - 1)
            return

        # If ADWIN signalled a change, perform extra checks (relative delta / votes / cooldown)
        if change_detected:
            with self._lock:
                # Determine old_value candidate: prefer prev_est, fallback to last (value before update)
                old_value = prev_est if prev_est is not None else last
                try:
                    new_value = float(value)
                except Exception:
                    new_value = value

                # compute delta if numeric
                delta = None
                if old_value is not None and isinstance(new_value, (int, float)) and isinstance(old_value, (int, float)):
                    delta = abs(new_value - old_value)

                # compute minimum relative delta threshold
                rel_thresh = None
                try:
                    rel_thresh = (abs(old_value) * (self.min_relative_delta_pct / 100.0)) if old_value not in (None, 0) else None
                except Exception:
                    rel_thresh = None

                static_thresh = self.thresholds.get(metric_name)
                # effective threshold is max(static, relative) if both exist
                effective_thresh = None
                if static_thresh is not None and rel_thresh is not None:
                    effective_thresh = max(static_thresh, rel_thresh)
                elif static_thresh is not None:
                    effective_thresh = static_thresh
                elif rel_thresh is not None:
                    effective_thresh = rel_thresh

                # increment votes
                self._detection_counts[metric_name] = self._detection_counts.get(metric_name, 0) + 1
                votes = self._detection_counts[metric_name]
                last_detect = self._last_detection_ts.get(metric_name)

                # cooldown check
                in_cooldown = False
                if last_detect is not None and (time.time() - last_detect) < self.cooldown_sec:
                    in_cooldown = True

                logger.debug("Metric %s detection vote: %d (required=%d) delta=%s effective_thresh=%s in_cooldown=%s",
                             metric_name, votes, self.votes_required, str(delta), str(effective_thresh), in_cooldown)

                # decide whether to confirm detection
                should_fire = False
                if in_cooldown:
                    should_fire = False
                else:
                    # require either no effective threshold (then votes suffice) OR delta >= effective_thresh
                    if effective_thresh is None:
                        if votes >= self.votes_required:
                            should_fire = True
                    else:
                        if delta is not None and delta >= effective_thresh and votes >= self.votes_required:
                            should_fire = True

                if should_fire:
                    descr = f"ADWIN confirmed change on {metric_name}; old={old_value} new={new_value} delta={delta} effective_thresh={effective_thresh} votes={votes} prev_est={prev_est} post_est={post_est}"
                    logger.warning("Drift detected: %s", descr)
                    # record last detection ts and reset votes
                    self._last_detection_ts[metric_name] = time.time()
                    self._detection_counts[metric_name] = 0

                    # try insert event and call callback (outside lock)
                    try:
                        # release lock and insert/callback below
                        pass
                    finally:
                        # nothing
                        pass

                    # insert db event and call adaptation outside the with-lock block to avoid DB blocking other updates
                    try:
                        self._insert_drift_event(metric_name, old_value, new_value, descr)
                    except Exception:
                        logger.exception("Failed to insert drift event for %s", metric_name)

                    if self.adaptation_callback:
                        try:
                            self.adaptation_callback(self.model_version, metric_name, old_value, new_value)
                        except Exception:
                            logger.exception("Error in adaptation_callback for metric %s", metric_name)
                else:
                    # not confirmed: decay counter slowly to avoid unbounded growth
                    self._detection_counts[metric_name] = max(0, self._detection_counts[metric_name] - 0)  # keep votes until next windows
        else:
            # no change: gently decay detection votes to require consecutive evidence
            with self._lock:
                self._detection_counts[metric_name] = max(0, self._detection_counts[metric_name] - 1)

    def process_window(self, metrics_values: Dict[str, Optional[float]]):
        logger.debug("process_window called with %s", metrics_values)
        for m, v in metrics_values.items():
            try:
                self.update_metric(m, v)
            except Exception:
                logger.exception("Failed update_metric for %s", m)

    def get_status(self) -> Dict[str, Dict]:
        status = {}
        for m, det in self.detectors.items():
            with self._lock:
                state = {
                    'last_value': self.last_values.get(m),
                    'estimation': getattr(det, 'estimation', None),
                    'width': getattr(det, 'width', None),
                    'change_flag': bool(getattr(det, 'drift_detected', None) or False),
                    'n_detections': int(getattr(det, 'n_detections', 0) or 0),
                    'detection_votes': int(self._detection_counts.get(m, 0)),
                    'last_detection_ts': int(self._last_detection_ts[m]) if self._last_detection_ts.get(m) else None,
                    'window_len': len(self._value_windows.get(m, []))
                }
            status[m] = state
        return status
