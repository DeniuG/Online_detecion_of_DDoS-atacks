# alerter.py
import os
import threading
import logging
import json
from typing import Optional, Dict, Any
import requests

logger = logging.getLogger("alerter")
logger.setLevel(logging.INFO)
ALERT_API = os.getenv("ALERT_API", "http://localhost:8000/alerts")
REQUEST_TIMEOUT = float(os.getenv("ALERT_API_TIMEOUT", "5.0"))
DEFAULT_ATTACK_PROB_THRESHOLD = float(os.getenv("ALERT_ATTACK_PROB_THRESHOLD", "0.7"))

# Default fallback FK id to use instead of NULL (can be overridden via env)
DEFAULT_FK_ID = int(os.getenv("ALERTER_DEFAULT_FK_ID", "123"))

# Try to import db_client; if not present, fallback to None
try:
    import db_client
except Exception:
    db_client = None
    logger.debug("db_client not importable, DB fallback disabled.")


def send_alert_http(payload: Dict[str, Any]) -> Optional[int]:
    """
    Try to send alert via HTTP POST to ALERT_API.
    Returns alert id from response if available, else None.
    """
    try:
        r = requests.post(ALERT_API, json=payload, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        try:
            data = r.json()
        except Exception:
            data = None
        logger.info("Alert sent via HTTP: status=%s payload=%s resp=%s", r.status_code, payload, data)
        if isinstance(data, dict):
            return data.get("AlertID") or data.get("alert_id") or data.get("id")
        return None
    except Exception as e:
        logger.warning("HTTP alert failed: %s. Payload: %s", e, payload)
        return None


def _exists_in_table_conn(conn, table: str, id_col: str, id_val: int) -> bool:
    """
    Existence check using provided connection/cursor. Returns False on any error.
    """
    try:
        cur = conn.cursor()
        cur.execute(f"SELECT 1 FROM {table} WHERE {id_col} = ?;", (id_val,))
        row = cur.fetchone()
        return bool(row)
    except Exception as e:
        logger.debug("Existence check failed for %s.%s=%s: %s", table, id_col, id_val, e)
        return False


def _next_alert_id_conn(conn) -> Optional[int]:
    """
    Compute next AlertID = MAX(AlertID) + 1 using provided connection.
    Returns None on error.
    """
    try:
        cur = conn.cursor()
        cur.execute("SELECT MAX(AlertID) FROM Alerts;")
        row = cur.fetchone()
        if not row:
            return 1
        # row may be tuple or dict-like; handle tuple/sequence
        try:
            mx = row[0]
        except Exception:
            try:
                mx = list(row.values())[0]
            except Exception:
                mx = None
        try:
            mx_int = int(mx) if mx is not None else 0
        except Exception:
            mx_int = 0
        return mx_int + 1
    except Exception as e:
        logger.exception("_next_alert_id_conn failed: %s", e)
        return None


def db_fallback_insert(window_features_id: Optional[int],
                       predictions_id: Optional[int],
                       severity: str,
                       message: str,
                       extra: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """
    Insert alert directly to DB using db_client.
    Returns inserted AlertID if possible, else None.

    If either FK id is None, uses DEFAULT_FK_ID instead of refusing to insert.
    """
    if db_client is None:
        logger.warning("DB fallback unavailable because db_client import failed.")
        return None

    # Replace None ids with default fallback ID and log this event
    if window_features_id is None:
        logger.info("window_features_id is None — using fallback id %s", DEFAULT_FK_ID)
        window_features_id = DEFAULT_FK_ID
    if predictions_id is None:
        logger.info("predictions_id is None — using fallback id %s", DEFAULT_FK_ID)
        predictions_id = DEFAULT_FK_ID

    conn = None
    try:
        # prefer db_client.connect() if available (used elsewhere in project)
        conn = getattr(db_client, "connect", lambda: None)()
        if conn is None:
            # fall back to high-level helpers if connect not available
            # try to do existence checks but do not fail solely because fallback id isn't present
            try:
                rows = db_client.read_query("SELECT 1 FROM WindowFeatures WHERE WindowFeaturesID = ?;",
                                            (window_features_id,))
                if not rows:
                    logger.debug("WindowFeaturesID %s not found (no-conn path). Continuing because it may be a fallback id.", window_features_id)
                rows = db_client.read_query("SELECT 1 FROM Predictions WHERE PredictionsID = ?;", (predictions_id,))
                if not rows:
                    logger.debug("PredictionsID %s not found (no-conn path). Continuing because it may be a fallback id.", predictions_id)
            except Exception as e:
                logger.debug("Existence checks via read_query failed: %s", e)
                # continue — we'll still attempt insert via execute and let DB report errors if any

            # compute new id via read_query
            try:
                rows = db_client.read_query("SELECT MAX(AlertID) AS mx FROM Alerts;")
                if not rows:
                    new_id = 1
                else:
                    first = rows[0]
                    try:
                        mx = first.get("mx") if isinstance(first, dict) else (
                            first[0] if isinstance(first, (list, tuple)) else first)
                        mx = int(mx) if mx is not None else 0
                    except Exception:
                        mx = 0
                    new_id = mx + 1
            except Exception as e:
                logger.exception("Failed to compute new AlertID via read_query: %s", e)
                return None
            # perform insert via execute
            try:
                sql = """
                SET NOCOUNT ON;
                INSERT INTO Alerts (AlertID, WindowFeaturesID, PredictionsID, Ts, Severity, Message, Handled)
                VALUES (?, ?, ?, GETDATE(), ?, ?, 0);
                """
                params = (new_id, window_features_id, predictions_id, severity, message)
                db_client.execute(sql, params)
                logger.info("Alert inserted to DB id=%s (wf=%s pred=%s) via read_query/execute path", new_id,
                            window_features_id, predictions_id)
                return new_id
            except Exception as e:
                logger.exception("DB fallback raw insert failed (no-conn path): %s", e)
                return None

        # If we have a connection object: use it to run SELECT MAX and INSERT in same session
        cur = conn.cursor()
        # existence checks: if the id equals fallback, skip strict existence requirement (assume intentional fallback)
        if window_features_id != DEFAULT_FK_ID:
            if not _exists_in_table_conn(conn, "WindowFeatures", "WindowFeaturesID", window_features_id):
                logger.warning("DB fallback skipped: WindowFeaturesID %s not found in WindowFeatures table.",
                               window_features_id)
                try:
                    conn.close()
                except Exception:
                    pass
                return None
        else:
            logger.debug("Using fallback WindowFeaturesID %s — skipping existence strict check.", DEFAULT_FK_ID)

        if predictions_id != DEFAULT_FK_ID:
            if not _exists_in_table_conn(conn, "Predictions", "PredictionsID", predictions_id):
                logger.warning("DB fallback skipped: PredictionsID %s not found in Predictions table.", predictions_id)
                try:
                    conn.close()
                except Exception:
                    pass
                return None
        else:
            logger.debug("Using fallback PredictionsID %s — skipping existence strict check.", DEFAULT_FK_ID)

        # compute new id and insert within same connection
        new_id = _next_alert_id_conn(conn)
        if new_id is None:
            logger.warning("DB fallback skipped: cannot compute new AlertID.")
            try:
                conn.close()
            except Exception:
                pass
            return None
        try:
            sql = """
            SET NOCOUNT ON;
            INSERT INTO Alerts (AlertID, WindowFeaturesID, PredictionsID, Ts, Severity, Message, Handled)
            VALUES (?, ?, ?, GETDATE(), ?, ?, 0);
            """
            params = (new_id, window_features_id, predictions_id, severity, message)
            cur.execute(sql, params)
            conn.commit()
            logger.info("Alert inserted to DB id=%s (wf=%s pred=%s) via connection path", new_id, window_features_id,
                        predictions_id)
            try:
                conn.close()
            except Exception:
                pass
            return new_id
        except Exception as e:
            logger.exception("DB fallback raw insert failed (conn path): %s", e)
            try:
                conn.rollback()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
            return None
    except Exception as e:
        logger.exception("DB fallback unexpected error: %s", e)
        try:
            if conn:
                conn.close()
        except Exception:
            pass
        return None


def build_payload(window_features_id: Optional[int],
                  predictions_id: Optional[int],
                  severity: str,
                  message: str,
                  extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Build HTTP payload. OMIT keys that are None to avoid sending explicit JSON nulls.
    """
    payload: Dict[str, Any] = {
        "Severity": severity,
        "Message": message,
    }
    if window_features_id is not None:
        payload["WindowFeaturesID"] = window_features_id
    if predictions_id is not None:
        payload["PredictionsID"] = predictions_id
    if extra is not None:
        payload["Extra"] = extra
    return payload


def send_alert(window_features_id: Optional[int],
               predictions_id: Optional[int],
               severity: Optional[str],
               message: str,
               extra: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """
    Synchronous send: try HTTP then DB fallback.
    Returns alert id or None.

    If one of the IDs is None, it will be replaced by DEFAULT_FK_ID when performing DB fallback.
    """
    # Decide default severity if not provided
    if not severity:
        p = None
        try:
            if extra and "prob_attack" in extra:
                p = float(extra.get("prob_attack") or 0.0)
        except Exception:
            p = None
        severity = "HIGH" if (p is not None and p >= DEFAULT_ATTACK_PROB_THRESHOLD) else "MEDIUM"

    payload = build_payload(window_features_id, predictions_id, severity, message, extra)

    # 1) try HTTP
    try:
        aid = send_alert_http(payload)
        if aid is not None:
            return aid
    except Exception:
        logger.exception("send_alert_http exception")

    # 2) fallback DB - replace None ids with DEFAULT_FK_ID and attempt insert
    try:
        wf_for_db = window_features_id if window_features_id is not None else DEFAULT_FK_ID
        pred_for_db = predictions_id if predictions_id is not None else DEFAULT_FK_ID
        if window_features_id is None or predictions_id is None:
            logger.info("Using fallback DB IDs for insert: WindowFeaturesID=%s PredictionsID=%s", wf_for_db, pred_for_db)
        aid = db_fallback_insert(wf_for_db, pred_for_db, severity, message, extra)
        return aid
    except Exception:
        logger.exception("db_fallback_insert exception")
    return None


def send_alert_async(window_features_id: Optional[int],
                     predictions_id: Optional[int],
                     severity: Optional[str],
                     message: str,
                     extra: Optional[Dict[str, Any]] = None):
    """
    Fire-and-forget send in a background thread.
    """

    def _worker():
        try:
            send_alert(window_features_id, predictions_id, severity, message, extra)
        except Exception:
            logger.exception("send_alert_async worker failed")

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return t
