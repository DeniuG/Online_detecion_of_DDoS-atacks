# alerts_api.py
from fastapi import FastAPI, HTTPException, Request, Body
from pydantic import BaseModel, Field, ValidationError
from typing import Optional, List, Any, Dict
from datetime import datetime
import logging
import json
import pyodbc
import db_client
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("alerts_api")

app = FastAPI(title="Alerts API for DDoS prototype")


class AlertIn(BaseModel):
    WindowFeaturesID: Optional[int] = Field(None, description="ID окна (WindowFeatures.WindowFeaturesID)")
    PredictionsID: Optional[int] = Field(None, description="ID предсказания (Predictions.PredictionsID)")
    Severity: str = Field(..., max_length=50)
    Message: str = Field(..., max_length=255)
    Ts: Optional[datetime] = None
    Handled: Optional[bool] = False
    Extra: Optional[Dict] = None


class AlertOut(BaseModel):
    AlertID: int
    WindowFeaturesID: Optional[int]
    PredictionsID: Optional[int]
    Ts: datetime
    Severity: str
    Message: str
    Handled: bool
    Extra: Optional[Any] = None


@app.on_event("startup")
def _print_routes():
    logger.info("Alerts API startup — registered routes:")
    for r in app.routes:
        logger.info("  %s  %s", getattr(r, "methods", None), getattr(r, "path", None))


async def _parse_request_json(request: Request) -> dict:
    """
    Безопасно разбирает JSON из тела запроса.
    Пытается корректно обработать случаи с одинарными кавычками (Windows curl),
    и даёт понятные ошибки.
    """
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty request body")

    # Попробуем стандартный парсинг (FastAPI/Starlette)
    try:
        data = await request.json()
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        return data
    except Exception:
        # Попробуем lenient-парсинг: декодируем bytes -> str,
        # заменим одиночные кавычки на двойные если явный признак простого quoting
        s = body.decode("utf-8", errors="ignore").strip()
        # Если тело в виде form data, попробуем извлечь поле 'payload' или 'data'
        if s.startswith("payload=") or s.startswith("data="):
            try:
                _, val = s.split("=", 1)
                s = val
            except Exception:
                pass
        # Попытка заменить одинарные кавычки на двойные — осторожно
        try:
            if ("'" in s) and ('"' not in s):
                s2 = s.replace("'", '"')
                data = json.loads(s2)
                if isinstance(data, dict):
                    return data
            # Попытка обычного json.loads
            data = json.loads(s)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError as e:
            logger.debug("Lenient JSON parse failed: %s ; raw=%s", e, s)
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {e}")
        except Exception as e:
            logger.exception("Unexpected error parsing body")
            raise HTTPException(status_code=400, detail=f"Invalid request body: {e}")


def _pick_int_from_candidates(payload: dict, candidates: List[str]) -> Optional[int]:
    for k in candidates:
        if k in payload and payload[k] is not None:
            try:
                return int(payload[k])
            except Exception:
                try:
                    return int(str(payload[k]))
                except Exception:
                    return None
    # lowercase variants
    lower_map = {kk.lower(): kk for kk in payload.keys()}
    for k in candidates:
        lk = k.lower()
        if lk in lower_map:
            try:
                return int(payload[lower_map[lk]])
            except Exception:
                try:
                    return int(str(payload[lower_map[lk]]))
                except Exception:
                    return None
    return None


def _pick_str_from_candidates(payload: dict, candidates: List[str]) -> Optional[str]:
    for k in candidates:
        if k in payload and payload[k] is not None:
            return str(payload[k])
    # lowercase variants
    lower_map = {kk.lower(): kk for kk in payload.keys()}
    for k in candidates:
        lk = k.lower()
        if lk in lower_map:
            v = payload[lower_map[lk]]
            return None if v is None else str(v)
    return None


async def _create_alert_record(payload_dict: dict):
    """
    Robust insert into Alerts:
      - Normalize payload
      - Ensure WindowFeaturesID/PredictionsID if possible (try last WF or create placeholders)
      - Insert with retries
      - Handle NULL->NOT NULL and duplicate-PK cases gracefully
    """
    # extract candidates
    wf = _pick_int_from_candidates(payload_dict, ["WindowFeaturesID", "WindowFeatures_Id", "WindowFeaturesId", "wf_id", "wf"])
    pred = _pick_int_from_candidates(payload_dict, ["PredictionsID", "predictions_id", "pred_id", "predictionid"])
    severity = _pick_str_from_candidates(payload_dict, ["Severity", "severity", "level"])
    message = _pick_str_from_candidates(payload_dict, ["Message", "message", "msg", "text"])
    extra = None
    for k in ("Extra", "extra", "metadata"):
        if k in payload_dict:
            extra = payload_dict[k]
            break
    ts_val = None
    for k in ("Ts", "ts", "timestamp", "time"):
        if k in payload_dict and payload_dict[k] is not None:
            ts_val = payload_dict[k]
            if isinstance(ts_val, str):
                try:
                    ts_val = datetime.strptime(ts_val, "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    ts_val = None  # fallback to GETDATE() if invalid
            break
    handled = None
    for k in ("Handled", "handled"):
        if k in payload_dict:
            v = payload_dict[k]
            if isinstance(v, bool):
                handled = v
            else:
                try:
                    handled = bool(int(v))
                except Exception:
                    handled = False
            break

    # Validate required fields
    missing = []
    if severity is None:
        missing.append({"type": "missing", "loc": ["Severity"], "msg": "Field required"})
    if message is None:
        missing.append({"type": "missing", "loc": ["Message"], "msg": "Field required"})
    if missing:
        raise HTTPException(status_code=422, detail=missing)

    # --- helpers ---
    def _get_last_windowfeatures_id():
        try:
            rows = db_client.read_query("SELECT TOP 1 WindowFeaturesID FROM WindowFeatures ORDER BY WindowEnd DESC")
            if rows:
                r = rows[0]
                if isinstance(r, (list, tuple)):
                    return int(r[0])
                elif isinstance(r, dict) or hasattr(r, "keys"):
                    try:
                        return int(list(r.values())[0])
                    except Exception:
                        for key in r.keys():
                            if str(key).lower().endswith("windowfeaturesid") or str(key).lower().endswith("wf_id"):
                                return int(r[key])
            return None
        except Exception:
            logger.debug("Failed to query last WindowFeaturesID", exc_info=True)
            return None

    def _create_placeholder_windowfeatures_local():
        conn = None
        try:
            conn = db_client.connect()
            cur = conn.cursor()
            sql = """
                INSERT INTO WindowFeatures (WindowStart, WindowEnd, FlowCount, Pps, Bps, EntropySrcIP, EntropyDstIP, TopUdpRatio, SynRatio, Label)
                OUTPUT INSERTED.WindowFeaturesID AS NewID
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """
            now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
            params = (now, now, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 'placeholder')
            cur.execute(sql, params)
            row = cur.fetchone()
            logger.debug("Row after placeholder WindowFeatures insert with OUTPUT: %s", row)
            if row is None or row[0] is None:
                logger.error("WindowFeatures placeholder insert succeeded but no ID returned")
                return None
            new_id = int(row[0])
            conn.commit()
            logger.info("Created placeholder WindowFeatures id=%s", new_id)
            return new_id
        except pyodbc.Error as e:
            logger.exception("Failed to create placeholder WindowFeatures: %s", e)
            return None
        except Exception as e:
            logger.exception("Unexpected error in _create_placeholder_windowfeatures_local: %s", e)
            return None
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

    def _create_placeholder_prediction_local(wf_id):
        conn = None
        try:
            ts_str = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
            conn = db_client.connect()
            cur = conn.cursor()
            sql = """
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
               )
               OUTPUT INSERTED.PredictionsID AS NewID
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """
            params = (
                wf_id,
                ts_str,
                'placeholder',
                0.0,
                0.0,
                '{}',
                0.0,
                'placeholder',
                0.0
            )
            cur.execute(sql, params)
            row = cur.fetchone()
            logger.debug("Row after placeholder Predictions insert with OUTPUT: %s", row)
            if row is None or row[0] is None:
                logger.error("Predictions placeholder insert succeeded but no ID returned for wf_id=%s", wf_id)
                return None
            new_id = int(row[0])
            conn.commit()
            logger.info("Created placeholder Prediction id=%s for wf_id=%s", new_id, wf_id)
            return new_id
        except pyodbc.Error as e:
            logger.exception("Failed to create placeholder Prediction due to DB error: %s", e)
            return None
        except Exception as e:
            logger.exception("Unexpected error in _create_placeholder_prediction_local: %s", e)
            return None
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

    # Ensure wf
    if wf is None:
        wf = _get_last_windowfeatures_id()
        if wf is None:
            wf = _create_placeholder_windowfeatures_local()
            if wf is None:
                logger.warning("Could not obtain or create WindowFeaturesID; Alerts insert may fail.")

    # Ensure pred
    if pred is None and wf is not None:
        pred = _create_placeholder_prediction_local(wf)
        if pred is None:
            logger.warning("Failed to create placeholder Predictions row; PredictionsID remains None and Alerts insert may fail.")

    # --- attempt insert with retries ---
    alert_id = None
    max_attempts = 3
    attempt = 0
    last_exc = None

    while attempt < max_attempts:
        attempt += 1
        conn = None
        try:
            insert_fn = getattr(db_client, "insert_alert_return_id", None)
            if callable(insert_fn):
                alert_id = insert_fn(wf, pred, severity, message, bool(handled or False))
                if alert_id is not None:
                    rows = db_client.read_query(f"SELECT TOP 1 AlertID, WindowFeaturesID, PredictionsID, Ts, Severity, Message, Handled FROM Alerts WHERE AlertID = {int(alert_id)}")
                    if rows:
                        return int(alert_id), rows[0]
            else:
                conn = db_client.connect()
                cur = conn.cursor()
                sql = """
                INSERT INTO Alerts (WindowFeaturesID, PredictionsID, Ts, Severity, Message, Handled)
                OUTPUT INSERTED.AlertID AS NewID
                VALUES (?, ?, COALESCE(?, GETDATE()), ?, ?, ?);
                """
                params = (wf, pred, ts_val, severity, message, int(bool(handled or False)))
                cur.execute(sql, params)
                row = cur.fetchone()
                logger.debug("Row after Alerts insert with OUTPUT: %s", row)
                if row is None or row[0] is None:
                    logger.error("Alerts insert succeeded but no ID returned")
                    raise RuntimeError("Alerts insert did not return ID")
                new_id = int(row[0])
                conn.commit()
                if new_id is not None:
                    alert_id = new_id
                    rows = db_client.read_query(f"SELECT TOP 1 AlertID, WindowFeaturesID, PredictionsID, Ts, Severity, Message, Handled FROM Alerts WHERE AlertID = {int(alert_id)}")
                    if rows:
                        return int(alert_id), rows[0]
                else:
                    # fallback: try to find recent matching row by wf/pred/message
                    where_clauses = []
                    params_search = []
                    if wf is not None:
                        where_clauses.append("WindowFeaturesID = ?")
                        params_search.append(wf)
                    if pred is not None:
                        where_clauses.append("PredictionsID = ?")
                        params_search.append(pred)
                    where_clauses.append("Message = ?")
                    params_search.append(message)
                    where_sql = " AND ".join(where_clauses) if where_clauses else "1=1"
                    try:
                        rows = db_client.read_query(f"SELECT TOP 1 AlertID, WindowFeaturesID, PredictionsID, Ts, Severity, Message, Handled FROM Alerts WHERE {where_sql} ORDER BY Ts DESC", tuple(params_search))
                        if rows:
                            return int(rows[0]["AlertID"]), rows[0]
                    except Exception:
                        logger.debug("Fallback match-by-fields failed", exc_info=True)
                    # last resort: return latest row
                    rows = db_client.read_query("SELECT TOP 1 AlertID, WindowFeaturesID, PredictionsID, Ts, Severity, Message, Handled FROM Alerts ORDER BY AlertID DESC")
                    if rows:
                        return int(rows[0]["AlertID"]), rows[0]
                    raise RuntimeError("Insert returned no id and no matching row found")
        except Exception as e:
            last_exc = e
            msg = str(e)
            logger.warning("DB insert failed in _create_alert_record: %s", e)

            # NULL->NOT NULL violation -> try to create placeholders then retry
            if "Cannot insert the value NULL into column" in msg and attempt < max_attempts:
                logger.warning("Detected NULL->NOT NULL violation during Alerts insert. Attempting to create placeholders and retry. error=%s", msg)
                if "PredictionsID" in msg and pred is None:
                    if wf is None:
                        wf = _get_last_windowfeatures_id() or _create_placeholder_windowfeatures_local()
                    if wf is not None:
                        pred = _create_placeholder_prediction_local(wf)
                        if pred:
                            logger.info("Created placeholder PredictionsID=%s to satisfy NOT NULL constraint", pred)
                        else:
                            logger.warning("Created placeholder PredictionsID attempt returned None")
                    continue
                if "WindowFeaturesID" in msg and wf is None:
                    wf = _create_placeholder_windowfeatures_local()
                    if wf is not None:
                        logger.info("Created placeholder WindowFeaturesID=%s to satisfy NOT NULL constraint", wf)
                        if pred is None:
                            pred = _create_placeholder_prediction_local(wf)
                    continue

            # duplicate PK -> try to parse AlertID from message and return existing row
            dup_id = None
            try:
                m = re.search(r"duplicate key value is \((\d+)\)", msg, flags=re.IGNORECASE)
                if not m:
                    m = re.search(r"\((\d{4,})\)", msg)
                if m:
                    cand = m.group(1)
                    if cand and cand != "23000":
                        dup_id = int(cand)
            except Exception:
                dup_id = None

            if dup_id is not None:
                logger.warning("Duplicate PK on Alerts insert detected; trying to resolve by AlertID=%s", dup_id)
                try:
                    rows = db_client.read_query(f"SELECT TOP 1 AlertID, WindowFeaturesID, PredictionsID, Ts, Severity, Message, Handled FROM Alerts WHERE AlertID = {dup_id}")
                    if rows:
                        return int(rows[0]["AlertID"]), rows[0]
                    else:
                        logger.warning("Duplicate PK occurred but row %s not found (race removed?)", dup_id)
                        continue
                except Exception:
                    logger.exception("Failed to fetch duplicate AlertID row", exc_info=True)
                    continue

            logger.exception("Unhandled DB insert exception (attempt %s/%s)", attempt, max_attempts)
            continue
        finally:
            try:
                if conn:
                    conn.close()
            except Exception:
                pass

    logger.exception("Exhausted attempts to insert alert. Last error: %s", last_exc)
    raise HTTPException(status_code=503, detail=f"DB error: {last_exc}")


@app.post("/alerts", response_model=AlertOut)
async def create_alert(request: Request):
    """
    Create an alert. Flexible input JSON is accepted (different key names and cases).
    Required: Severity and Message (case-insensitive).
    """
    # parse JSON
    try:
        data = await _parse_request_json(request)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to parse request")
        raise HTTPException(status_code=400, detail=str(e))

    # normalize and insert
    alert_id, row = await _create_alert_record(data)

    # Build response
    try:
        return {
            "AlertID": int(row["AlertID"]),
            "WindowFeaturesID": row.get("WindowFeaturesID"),
            "PredictionsID": row.get("PredictionsID"),
            "Ts": row["Ts"],
            "Severity": row["Severity"],
            "Message": row["Message"],
            "Handled": bool(row["Handled"]),
            "Extra": data.get("Extra") or data.get("extra") or None
        }
    except Exception as e:
        logger.exception("Error building response for alert %s: %s", alert_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/alerts/recent", response_model=List[AlertOut])
def get_recent_alerts(limit: int = 50):
    if limit <= 0 or limit > 1000:
        raise HTTPException(status_code=400, detail="limit must be 1..1000")
    try:
        rows = db_client.read_query(f"SELECT TOP {limit} AlertID, WindowFeaturesID, PredictionsID, Ts, Severity, Message, Handled FROM Alerts ORDER BY Ts DESC")
        out = []
        for r in rows:
            out.append({
                "AlertID": int(r["AlertID"]),
                "WindowFeaturesID": r.get("WindowFeaturesID"),
                "PredictionsID": r.get("PredictionsID"),
                "Ts": r["Ts"],
                "Severity": r["Severity"],
                "Message": r["Message"],
                "Handled": bool(r["Handled"]),
                "Extra": None
            })
        return out
    except Exception as e:
        logger.exception("get_recent_alerts failed")
        raise HTTPException(status_code=503, detail="DB read error")


@app.get("/health")
def health():
    try:
        db_client.read_query("SELECT 1 as ok")
        return {"ok": True}
    except Exception:
        logger.exception("health check failed")
        raise HTTPException(status_code=503, detail="DB unreachable")