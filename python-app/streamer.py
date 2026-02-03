#!/usr/bin/env python3
"""
Улучшенная версия stream_from_sql:
 - uses requests.Session() with HTTPAdapter+Retry
 - configurable timeouts and retries
 - optional concurrency (ThreadPoolExecutor) with bounded workers
 - better logging for failures and response body when available
"""
import requests
import time
import argparse
import datetime
from db_client import read_query
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from concurrent.futures import ThreadPoolExecutor, as_completed

API_URL_DEFAULT = "http://python-app:8001/process_window"


def _safe_get_from_response(data, *keys):
    if not isinstance(data, dict):
        return None
    for k in keys:
        if k in data:
            return data[k]
    lower_map = {str(k).lower(): v for k, v in data.items()}
    for k in keys:
        if str(k).lower() in lower_map:
            return lower_map[str(k).lower()]
    return None


def make_session(retries=3, backoff_factor=0.5, status_forcelist=(500, 502, 503, 504)):
    s = requests.Session()
    retry = Retry(
        total=retries,
        read=retries,
        connect=retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
        allowed_methods=frozenset(["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=100, pool_maxsize=100)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


def _send_one(session, api_url, window, timeout, max_attempts=3):
    """
    Отправка одного окна с ручными попытками (логирование, возврат ответа или исключение).
    timeout: либо число (сек), либо кортеж (connect_timeout, read_timeout)
    """
    last_exc = None
    for attempt in range(1, max_attempts + 1):
        try:
            r = session.post(api_url, json=window, timeout=timeout)
            # если статус >= 500 — считаем временной ошибкой и попробуем снова,
            # 4xx — клиентская ошибка, не нужно ретраить обычно
            if r.status_code >= 500:
                text = "<no body>"
                try:
                    text = r.text
                except Exception:
                    pass
                print(f"[WARN] Сервер вернул {r.status_code} (attempt {attempt}/{max_attempts}): {text}")
                last_exc = Exception(f"Server {r.status_code}")
                # небольшой sleep перед повторной попыткой (экспоненциальный)
                time.sleep(0.5 * (2 ** (attempt - 1)))
                continue
            # статус успешный или клиентская ошибка — возвращаем объект ответа
            return r
        except requests.exceptions.RequestException as e:
            print(f"[WARN] Ошибка запроса (attempt {attempt}/{max_attempts}): {e}")
            last_exc = e
            time.sleep(0.5 * (2 ** (attempt - 1)))
    # если все попытки провалились — пробрасываем последнее исключение
    raise last_exc or Exception("Unknown send error")


def stream_from_sql(
    realtime=False,
    accel=1.0,
    api_url=API_URL_DEFAULT,
    limit=None,
    timeout=30,
    retries=3,
    backoff_factor=0.5,
    concurrency=1,
):
    print("Загружаем окна из базы...")
    query = f"SELECT TOP ({limit or 1000}) * FROM WindowFeatures ORDER BY WindowStart ASC"
    rows = read_query(query)
    if not rows:
        print("Не найдено окон в базе. Выход.")
        return
    print(f"Загружено {len(rows)} окон.")

    first = rows[0]
    by_name = isinstance(first, dict)
    prev_end = None

    session = make_session(retries=retries, backoff_factor=backoff_factor)

    # timeout для requests: используем (connect_timeout, read_timeout)
    # connect короткий, чтение может быть дольше (например, inference)
    timeout_tuple = (5, timeout)

    def prepare_window(row):
        if by_name:
            wf_id = row.get("WindowFeaturesID") or row.get("WindowFeaturesId") or row.get("wf_id") or row.get("windowfeaturesid")
            wstart = row.get("WindowStart") or row.get("windowstart")
            wend = row.get("WindowEnd") or row.get("windowend")
            flow_count = row.get("FlowCount") or row.get("flowcount")
            pps = row.get("Pps") or row.get("pps")
            bps = row.get("Bps") or row.get("bps")
            esip = row.get("EntropySrcIP") or row.get("entropy_srcip") or row.get("entropysrcip")
            edip = row.get("EntropyDstIP") or row.get("entropy_dstip") or row.get("entropydstip")
            topudp = row.get("TopUdpRatio") or row.get("topudpratio")
            syn = row.get("SynRatio") or row.get("synratio")
            label = row.get("Label") or row.get("label")
        else:
            (
                wf_id,
                wstart,
                wend,
                flow_count,
                pps,
                bps,
                esip,
                edip,
                topudp,
                syn,
                label,
            ) = row

        try:
            wf_id_int = int(wf_id) if wf_id is not None else None
        except Exception:
            wf_id_int = None

        return {
            "wf_id": wf_id_int,
            "window_start": wstart.isoformat() if hasattr(wstart, "isoformat") else (wstart if isinstance(wstart, str) else None),
            "window_end": wend.isoformat() if hasattr(wend, "isoformat") else (wend if isinstance(wend, str) else None),
            "flow_count": int(flow_count or 0),
            "pps": float(pps or 0),
            "bps": float(bps or 0),
            "entropy_srcip": float(esip or 0),
            "entropy_dstip": float(edip or 0),
            "top_udp_ratio": float(topudp or 0),
            "syn_ratio": float(syn or 0),
            "label": label or None,
        }

    # если concurrency >1 — отправляем параллельно, но контролируем скорость задержками между чтениями
    if concurrency and concurrency > 1:
        print(f"Отправляем с concurrency={concurrency}")
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = []
            for idx, row in enumerate(rows):
                window = prepare_window(row)

                # управление задержкой (в режиме realtime) — сделаем задержку перед планированием задачи
                if realtime and prev_end is not None and window["window_end"]:
                    try:
                        curr = datetime.datetime.fromisoformat(window["window_end"])
                        prev = datetime.datetime.fromisoformat(prev_end)
                        delay = (curr - prev).total_seconds()
                        if delay > 0:
                            time.sleep(delay / accel)
                    except Exception:
                        time.sleep(0.01 / accel)
                else:
                    time.sleep(0.01 / accel)

                # планируем отправку и сохраняем привязку к wf_id для вывода
                futures.append(executor.submit(_send_one, session, api_url, window, timeout_tuple, max_attempts=retries))
                prev_end = window["window_end"]

            # собираем результаты по мере их готовности
            for fut in as_completed(futures):
                try:
                    r = fut.result()
                    # безопасно парсим JSON
                    try:
                        data = r.json()
                    except Exception:
                        data = {}
                    final_label = _safe_get_from_response(data,
                                                          "final_label", "FinalLabel", "finalLabel", "final",
                                                          "prediction", "Prediction", "pred")
                    prob_raw = _safe_get_from_response(data,
                                                       "prediction_probability", "PredictionProb", "prediction_prob",
                                                       "probability", "prob", "score", "predictionProbability")
                    wf_display = None
                    try:
                        wf_display = data.get("wf_id") or data.get("wfId") or "<unknown id>"
                    except Exception:
                        wf_display = "<unknown id>"

                    label_display = "<no final label>" if final_label is None else str(final_label)
                    if prob_raw is None:
                        prob_display = "N/A"
                    else:
                        try:
                            prob_val = float(prob_raw)
                            prob_display = f"{prob_val:.2f}"
                        except Exception:
                            prob_display = str(prob_raw)

                    print(f"{wf_display}: {label_display} ({prob_display})")
                except Exception as e:
                    print(f"[ERROR] Ошибка при выполнении отправки: {e}")
    else:
        # последовательная отправка
        for row in rows:
            window = prepare_window(row)

            if realtime and prev_end is not None and window["window_end"]:
                try:
                    curr = datetime.datetime.fromisoformat(window["window_end"])
                    prev = datetime.datetime.fromisoformat(prev_end)
                    delay = (curr - prev).total_seconds()
                    if delay > 0:
                        time.sleep(delay / accel)
                except Exception:
                    time.sleep(0.01 / accel)
            else:
                time.sleep(0.01 / accel)

            try:
                r = _send_one(session, api_url, window, timeout_tuple, max_attempts=retries)
                if r.status_code != 200:
                    text = "<no body>"
                    try:
                        text = r.text
                    except Exception:
                        pass
                    print(f"Ошибка {r.status_code}: {text}")
                else:
                    try:
                        data = r.json()
                    except Exception:
                        data = {}
                    final_label = _safe_get_from_response(data,
                                                          "final_label", "FinalLabel", "finalLabel", "final",
                                                          "prediction", "Prediction", "pred")
                    prob_raw = _safe_get_from_response(data,
                                                       "prediction_probability", "PredictionProb", "prediction_prob",
                                                       "probability", "prob", "score", "predictionProbability")
                    label_display = "<no final label>" if final_label is None else str(final_label)
                    if prob_raw is None:
                        prob_display = "N/A"
                    else:
                        try:
                            prob_val = float(prob_raw)
                            prob_display = f"{prob_val:.2f}"
                        except Exception:
                            prob_display = str(prob_raw)
                    print(f"{window.get('wf_id', '<id?>')}: {label_display} ({prob_display})")
            except Exception as e:
                print(f"Ошибка при отправке: {e}")

            prev_end = window["window_end"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stream WindowFeatures to FastAPI /process_window (improved)")
    parser.add_argument("--realtime", action="store_true", help="Имитация реального времени")
    parser.add_argument("--accel", type=float, default=1.0, help="Ускорение (1.0 = нормальное, 10 = в 10 раз быстрее)")
    parser.add_argument("--limit", type=int, default=1000, help="Сколько строк выбрать из WindowFeatures")
    parser.add_argument("--api", type=str, default=API_URL_DEFAULT, help="URL FastAPI сервиса")
    parser.add_argument("--timeout", type=float, default=30.0, help="Read timeout (seconds) для каждого запроса")
    parser.add_argument("--retries", type=int, default=3, help="Сколько раз пробовать при ошибках сети/500")
    parser.add_argument("--backoff", type=float, default=0.5, help="Backoff factor для ретраев")
    parser.add_argument("--concurrency", type=int, default=1, help="Параллельные запросы (1 = последовательный режим)")
    args = parser.parse_args()

    stream_from_sql(
        realtime=args.realtime,
        accel=args.accel,
        api_url=args.api,
        limit=args.limit,
        timeout=args.timeout,
        retries=args.retries,
        backoff_factor=args.backoff,
        concurrency=args.concurrency,
    )
