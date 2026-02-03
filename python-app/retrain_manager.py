#!/usr/bin/env python3
# coding: utf-8
"""
retrain_manager.py
Единый исправленный оркестратор для retrain pipeline.

Поддерживает:
  - ingest_new_window_features(): копирование новых строк WindowFeatures -> WindowFeaturesExtended
  - run_retrain_once(): запуск retrain_validate (subprocess или импорт)
  - scheduler для периодического запуска
  - promotion candidate -> active (по таблицам ModelRegistry / ModelMetrics)
  - CLI: ingest | run | start | stop | status | promote
"""
from __future__ import annotations

import os
import sys
import json
import time
import threading
import logging
import subprocess
import argparse
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, List, Tuple, Dict, Any

import numpy as np

# project DB client (must expose connect/read_query/execute)
from db_client import connect, read_query, execute

# optional: allow calling retrain_validate as module when available
try:
    import retrain_validate as rv  # type: ignore
except Exception:
    rv = None

# ----- config -----
RNG = int(os.getenv("RETRAIN_RNG", "42"))
ENSEMBLE_MODELS_DIR = os.getenv("ENSEMBLE_MODELS_DIR", "/models")
OUTPUT_DIR = os.getenv("RETRAIN_OUTPUT_DIR", os.path.join(os.getcwd(), "data_py"))
STATE_FILE = os.getenv("RETRAIN_STATE_FILE", os.path.join(OUTPUT_DIR, "retrain_state.json"))
RETRAIN_SCRIPT = os.getenv("RETRAIN_SCRIPT", os.path.join(os.getcwd(), "retrain_validate.py"))
RETRAIN_INTERVAL_SECONDS = int(os.getenv("RETRAIN_INTERVAL_SECONDS", "3600"))
INGEST_BATCH_SIZE = int(os.getenv("INGEST_BATCH_SIZE", "1000"))

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(ENSEMBLE_MODELS_DIR, exist_ok=True)

LOG_LEVEL = os.getenv("RETRAIN_MANAGER_LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("retrain_manager")


# ---------------- RetrainManager ----------------
class RetrainManager:
    def __init__(self,
                 ensemble_models_dir: str = ENSEMBLE_MODELS_DIR,
                 output_dir: str = OUTPUT_DIR,
                 state_file: str = STATE_FILE,
                 retrain_script: str = RETRAIN_SCRIPT):
        self.ensemble_models_dir = os.path.abspath(ensemble_models_dir)
        self.output_dir = os.path.abspath(output_dir)
        self.state_file = os.path.abspath(state_file)
        self.retrain_script = os.path.abspath(retrain_script)
        self._lock = threading.RLock()
        self._scheduler_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._running_retrain = False
        self._load_state()

    # ---- state persistence ----
    def _load_state(self) -> None:
        default = {
            "last_processed_wf_id": 0,
            "last_retrain_ts": None,
            "last_retrain_exit_code": None,
            "last_retrain_stdout": None,
            "last_retrain_stderr": None
        }
        try:
            if os.path.exists(self.state_file):
                with open(self.state_file, "r", encoding="utf-8") as f:
                    s = json.load(f)
                for k, v in default.items():
                    if k not in s:
                        s[k] = v
                self.state = s
            else:
                self.state = default
        except Exception:
            logger.exception("Failed to load state file, using defaults")
            self.state = default
        logger.debug("State loaded: %s", {k: self.state.get(k) for k in ["last_processed_wf_id", "last_retrain_ts"]})

    def _save_state(self) -> None:
        try:
            tmp = f"{self.state_file}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.state, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.state_file)
        except Exception:
            logger.exception("Failed to write state file")

    # ---------------- ingest logic ----------------
    def ingest_new_window_features(self, batch_size: int = INGEST_BATCH_SIZE) -> Tuple[int, int]:
        """
        Copy new rows from WindowFeatures -> WindowFeaturesExtended in batches.
        Returns (inserted_rows, examined_rows).
        """
        with self._lock:
            last_id = int(self.state.get("last_processed_wf_id", 0) or 0)
            logger.info("Starting ingest: last_processed_wf_id=%s batch_size=%s", last_id, batch_size)
            try:
                conn = connect()
                cur = conn.cursor()
                cur.execute("SELECT TOP 0 * FROM WindowFeatures")
                wf_cols = [c[0] for c in cur.description]
                cur.execute("SELECT TOP 0 * FROM WindowFeaturesExtended")
                wfe_cols = [c[0] for c in cur.description]
                conn.close()
            except Exception as e:
                logger.exception("Failed to fetch table schema: %s", e)
                return 0, 0

            copy_cols = [c for c in wfe_cols if c in wf_cols]
            if not copy_cols:
                logger.error("No matching columns between WindowFeatures and WindowFeaturesExtended -> abort ingest")
                return 0, 0
            logger.debug("Columns to copy: %s", copy_cols)

            inserted_total = 0
            examined_total = 0
            while True:
                try:
                    sql_select = f"""
                        SELECT TOP ({int(batch_size)}) {', '.join(copy_cols)}
                        FROM WindowFeatures
                        WHERE WindowFeaturesID > ?
                        ORDER BY WindowFeaturesID ASC
                    """
                    rows = read_query(sql_select, (last_id,))
                    if not rows:
                        logger.info("No more rows to ingest (last_processed_wf_id=%s)", last_id)
                        break
                    examined = len(rows)
                    examined_total += examined

                    placeholders = ", ".join(["?"] * len(copy_cols))
                    sql_insert = f"INSERT INTO WindowFeaturesExtended ({', '.join(copy_cols)}) VALUES ({placeholders})"
                    conn = connect()
                    cur = conn.cursor()
                    params_list = []
                    max_id_in_batch = last_id
                    for r in rows:
                        # r likely tuple in same order as select
                        params_list.append(tuple(r))
                        try:
                            idx = copy_cols.index("WindowFeaturesID")
                            wf_id_val = int(r[idx]) if r[idx] is not None else last_id
                            if wf_id_val > max_id_in_batch:
                                max_id_in_batch = wf_id_val
                        except Exception:
                            pass

                    try:
                        cur.fast_executemany = True
                    except Exception:
                        pass

                    try:
                        cur.executemany(sql_insert, params_list)
                        conn.commit()
                        inserted = len(params_list)
                        inserted_total += inserted
                        logger.info("Inserted %d rows into WindowFeaturesExtended (wf_id up to %s)", inserted, max_id_in_batch)
                        last_id = max_id_in_batch
                        self.state["last_processed_wf_id"] = int(last_id)
                        self._save_state()
                    except Exception as e_insert:
                        logger.exception("Batch insert failed: %s. Falling back to per-row insert", e_insert)
                        inserted_local = 0
                        for params in params_list:
                            try:
                                cur.execute(sql_insert, params)
                                conn.commit()
                                inserted_local += 1
                                try:
                                    if "WindowFeaturesID" in copy_cols:
                                        wf_id_idx = copy_cols.index("WindowFeaturesID")
                                        wf_id_val = int(params[wf_id_idx]) if params[wf_id_idx] is not None else None
                                        if wf_id_val and wf_id_val > last_id:
                                            last_id = wf_id_val
                                            self.state["last_processed_wf_id"] = int(last_id)
                                except Exception:
                                    pass
                            except Exception:
                                logger.exception("Single-row insert failed for params (partial): %s", params[:5])
                        conn.close()
                        inserted_total += inserted_local
                        self._save_state()
                    finally:
                        try:
                            conn.close()
                        except Exception:
                            pass

                    if examined < batch_size:
                        break
                except Exception as e:
                    logger.exception("Error during ingest loop: %s", e)
                    break

            logger.info("Ingest finished: inserted=%d examined=%d last_processed_wf_id=%s",
                        inserted_total, examined_total, self.state.get("last_processed_wf_id"))
            return inserted_total, examined_total

    # ---------------- retrain execution ----------------
    def run_retrain_once(self, use_subprocess: bool = True, timeout: Optional[int] = 60 * 60 * 4) -> Dict[str, Any]:
        """
        Запустить retrain_validate:
         - если use_subprocess=True: запустить retrain_validate.py как subprocess (env: ENSEMBLE_MODELS_DIR, RETRAIN_OUTPUT_DIR)
         - если use_subprocess=False и модуль retrain_validate доступен -> вызвать rv.main()
        Возвращает dict { exit_code, stdout, stderr, duration_sec, artifacts }
        """
        with self._lock:
            if self._running_retrain:
                logger.warning("Retrain already running - skipping")
                return {"skipped": True}
            self._running_retrain = True
        start_ts = time.time()
        try:
            env = os.environ.copy()
            env["ENSEMBLE_MODELS_DIR"] = self.ensemble_models_dir
            env["RETRAIN_OUTPUT_DIR"] = self.output_dir

            if use_subprocess or rv is None:
                logger.info("Running retrain as subprocess: %s", self.retrain_script)
                cmd = [sys.executable, "-u", self.retrain_script]
                try:
                    proc = subprocess.run(cmd, env=env, cwd=os.path.dirname(self.retrain_script) or None,
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
                    stdout = proc.stdout.decode("utf-8", errors="ignore")
                    stderr = proc.stderr.decode("utf-8", errors="ignore")
                    exit_code = int(proc.returncode)
                except subprocess.TimeoutExpired:
                    logger.exception("Retrain script timed out after %s seconds", timeout)
                    return {"exit_code": None, "error": "timeout"}
                except Exception as e:
                    logger.exception("Failed to run retrain subprocess: %s", e)
                    return {"exit_code": None, "error": str(e)}
            else:
                # call rv.main() directly (best-effort)
                logger.info("Calling retrain_validate.main() directly (imported module)")
                try:
                    code = rv.main()
                    stdout = "<called rv.main()>"
                    stderr = ""
                    exit_code = int(code) if code is not None else 0
                except Exception as e:
                    logger.exception("retrain_validate.main() raised exception: %s", e)
                    stdout = ""
                    stderr = str(e)
                    exit_code = 255

            dur = time.time() - start_ts
            logger.info("Retrain finished exit=%s duration=%.1fs", exit_code, dur)
            # update state
            self.state["last_retrain_ts"] = datetime.utcnow().isoformat()
            self.state["last_retrain_exit_code"] = exit_code
            self.state["last_retrain_stdout"] = stdout[-10_000:] if stdout else None
            self.state["last_retrain_stderr"] = stderr[-10_000:] if stderr else None
            self._save_state()

            artifacts = self._collect_new_artifacts(prefix="lgb_cand_")
            result = {"exit_code": exit_code, "stdout": stdout, "stderr": stderr, "duration_sec": dur, "artifacts": artifacts}
            return result
        finally:
            with self._lock:
                self._running_retrain = False

    def _collect_new_artifacts(self, prefix: str = "lgb_cand_") -> List[str]:
        found = []
        try:
            last_ts_s = self.state.get("last_retrain_ts")
            last_ts = datetime.fromisoformat(last_ts_s) if last_ts_s else None
            files = os.listdir(self.ensemble_models_dir)
            for fn in files:
                if not fn.startswith(prefix):
                    continue
                path = os.path.join(self.ensemble_models_dir, fn)
                try:
                    mtime = datetime.utcfromtimestamp(os.path.getmtime(path))
                except Exception:
                    mtime = None
                if last_ts is None or (mtime and mtime >= last_ts - timedelta(seconds=1)):
                    found.append(path)
            found_sorted = sorted(found, key=lambda p: os.path.getmtime(p) if os.path.exists(p) else 0, reverse=True)
            logger.debug("Artifacts found (prefix=%s): %s", prefix, found_sorted[:10])
            return found_sorted
        except Exception:
            logger.exception("Failed to collect artifacts")
            return []

    # ---------------- scheduling ----------------
    def _scheduler_loop(self, interval_seconds: int):
        logger.info("Scheduler loop started (interval=%s)", interval_seconds)
        while not self._stop_event.is_set():
            try:
                logger.info("Scheduler: ingest -> retrain")
                try:
                    self.ingest_new_window_features()
                except Exception:
                    logger.exception("Scheduler ingest failed")
                try:
                    res = self.run_retrain_once(use_subprocess=True)
                    logger.info("Scheduler run_retrain_once exit=%s", res.get("exit_code") if isinstance(res, dict) else res)
                except Exception:
                    logger.exception("Scheduler retrain failed")
            except Exception:
                logger.exception("Unexpected error in scheduler loop")
            # wait with early stop check
            for _ in range(max(1, int(interval_seconds // 1))):
                if self._stop_event.wait(timeout=1.0):
                    break
        logger.info("Scheduler loop stopped")

    def start_scheduler(self, interval_seconds: int = RETRAIN_INTERVAL_SECONDS):
        if self._scheduler_thread and self._scheduler_thread.is_alive():
            logger.warning("Scheduler already running")
            return False
        self._stop_event.clear()
        self._scheduler_thread = threading.Thread(target=self._scheduler_loop, args=(interval_seconds,), daemon=True)
        self._scheduler_thread.start()
        logger.info("Scheduler started (interval=%s)", interval_seconds)
        return True

    def stop_scheduler(self):
        if not (self._scheduler_thread and self._scheduler_thread.is_alive()):
            logger.info("Scheduler not running")
            return False
        self._stop_event.set()
        self._scheduler_thread.join(timeout=10.0)
        logger.info("Scheduler stopped")
        return True

    def status(self) -> Dict[str, Any]:
        return {
            "state_file": self.state_file,
            "last_processed_wf_id": self.state.get("last_processed_wf_id"),
            "last_retrain_ts": self.state.get("last_retrain_ts"),
            "last_retrain_exit_code": self.state.get("last_retrain_exit_code"),
            "running_retrain": bool(self._running_retrain),
            "scheduler_alive": bool(self._scheduler_thread and self._scheduler_thread.is_alive())
        }


# ---------------- registry / promotion helpers ----------------
MODEL_REGISTRY_TABLE = "ModelRegistry"
MODEL_METRICS_TABLE = "ModelMetrics"
PREDICTIONS_TABLE = "Predictions"
FAILED_METRICS_FILE = os.path.join(OUTPUT_DIR, "failed_model_metrics.json")


def get_latest_candidate_version(limit: int = 5) -> Optional[str]:
    try:
        sql = f"SELECT TOP ({limit}) Version, ArtifactPath, CreatedTs FROM {MODEL_REGISTRY_TABLE} WHERE Status = ? ORDER BY CreatedTs DESC"
        rows = read_query(sql, ("candidate",))
        if not rows:
            return None
        first = rows[0]
        if isinstance(first, dict):
            return first.get("Version")
        elif isinstance(first, (list, tuple)):
            return str(first[0])
        return None
    except Exception:
        logger.exception("Failed to query latest candidate")
        return None


def fetch_latest_metrics_for_version(version: str) -> Optional[Dict[str, Any]]:
    try:
        sql = f"""
        SELECT TOP (1) ModelMetricsID, PredictionsID, ModelVersion, Ts, Precision, Recall, F1, AucPR, Notes
        FROM {MODEL_METRICS_TABLE}
        WHERE ModelVersion = ?
        ORDER BY Ts DESC
        """
        rows = read_query(sql, (version,))
        if not rows:
            return None
        r = rows[0]
        if isinstance(r, dict):
            return r
        if isinstance(r, (list, tuple)):
            keys = ["ModelMetricsID", "PredictionsID", "ModelVersion", "Ts", "Precision", "Recall", "F1", "AucPR", "Notes"]
            return {k: (r[i] if i < len(r) else None) for i, k in enumerate(keys)}
        return None
    except Exception:
        logger.exception("Failed to fetch metrics for version %s", version)
        return None


def read_local_failed_metrics() -> List[Dict[str, Any]]:
    try:
        if os.path.exists(FAILED_METRICS_FILE):
            with open(FAILED_METRICS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
        return []
    except Exception:
        logger.exception("Failed to read local failed metrics file")
        return []


def promote_candidate_to_active(version: str, notes: Optional[str] = None, dry_run: bool = False) -> bool:
    try:
        # find current active
        try:
            row = read_query(f"SELECT TOP (1) Version FROM {MODEL_REGISTRY_TABLE} WHERE Status = ? ORDER BY CreatedTs DESC", ("active",))
            current_active = None
            if row and len(row) > 0:
                if isinstance(row[0], (list, tuple)):
                    current_active = row[0][0]
                elif isinstance(row[0], dict):
                    current_active = row[0].get("Version")
        except Exception:
            current_active = None

        if dry_run:
            logger.info("[dry-run] Would promote %s -> active (previous=%s)", version, current_active)
            return True

        ts = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        if current_active:
            try:
                execute(f"UPDATE {MODEL_REGISTRY_TABLE} SET Status = ?, Notes = COALESCE(Notes,'') + ? WHERE Version = ?", ("archived", f" Archived by promote at {ts}", current_active))
                logger.info("Archived previous active %s", current_active)
            except Exception:
                logger.exception("Failed to archive previous active %s", current_active)

        try:
            # try to set PromotedTs and PreviousVersion if columns exist
            try:
                execute(f"UPDATE {MODEL_REGISTRY_TABLE} SET Status = ?, PromotedTs = ?, PreviousVersion = ?, Notes = COALESCE(Notes,'') + ? WHERE Version = ?",
                        ("active", ts, current_active, f" Promoted at {ts}", version))
            except Exception:
                execute(f"UPDATE {MODEL_REGISTRY_TABLE} SET Status = ? WHERE Version = ?", ("active", version))
            logger.info("Promoted %s -> active", version)
            return True
        except Exception:
            logger.exception("Failed to promote %s", version)
            return False
    except Exception:
        logger.exception("promote_candidate_to_active failed")
        return False


def try_promote_recent_candidate(promote_f1: float = 0.75, dry_run: bool = False) -> Tuple[bool, Optional[str]]:
    version = get_latest_candidate_version()
    if not version:
        logger.info("No candidate versions found.")
        return False, None

    logger.info("Found latest candidate: %s", version)
    metrics = fetch_latest_metrics_for_version(version)
    if not metrics:
        logger.info("No DB metrics for %s, checking local fallback", version)
        local = read_local_failed_metrics()
        for item in reversed(local):
            if item.get("version") == version:
                metrics = item
                break

    if not metrics:
        logger.warning("No metrics for candidate %s -> cannot decide promotion", version)
        return False, version

    f1_val = None
    try:
        f1_val = float(metrics.get("F1") if metrics.get("F1") is not None else metrics.get("f1"))
    except Exception:
        try:
            f1_val = float(metrics.get("f1"))
        except Exception:
            f1_val = None

    logger.info("Candidate %s metrics: F1=%s threshold=%.4f raw=%s", version, f1_val, promote_f1, metrics)

    if f1_val is None:
        logger.warning("F1 is None -> cannot promote")
        return False, version

    if f1_val >= float(promote_f1):
        ok = promote_candidate_to_active(version, dry_run=dry_run)
        return ok, version
    else:
        logger.info("Candidate %s F1=%.4f < threshold %.4f -> not promoting", version, f1_val, promote_f1)
        return False, version


# ---------------- CLI ----------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Retrain manager CLI")
    sub = p.add_subparsers(dest="cmd", required=False)

    # ingest
    p_ingest = sub.add_parser("ingest", help="Copy new WindowFeatures -> WindowFeaturesExtended")
    p_ingest.add_argument("--batch-size", type=int, default=INGEST_BATCH_SIZE)

    # run
    p_run = sub.add_parser("run", help="Run retrain once")
    p_run.add_argument("--use-subprocess", action="store_true", help="Run retrain_validate as subprocess (default)")
    p_run.add_argument("--no-subprocess", action="store_true", help="Call retrain_validate.main() if available")
    p_run.add_argument("--timeout", type=int, default=60 * 60 * 4)

    # start (scheduler)
    p_start = sub.add_parser("start", help="Start scheduler (ingest + retrain periodically)")
    p_start.add_argument("--interval", type=int, default=RETRAIN_INTERVAL_SECONDS)

    # stop (control: not used when running in container; kept for API parity)
    sub.add_parser("stop", help="Stop scheduler (if running in-process)")

    # status
    sub.add_parser("status", help="Show manager status")

    # promote
    p_prom = sub.add_parser("promote", help="Try promote latest candidate based on F1 threshold")
    p_prom.add_argument("--promote-f1", type=float, default=0.75)
    p_prom.add_argument("--dry-run", action="store_true")

    return p


def main_cli(argv: Optional[List[str]] = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    parser = build_parser()
    args = parser.parse_args(argv)

    mgr = RetrainManager()

    cmd = args.cmd or "run"  # default action -> run
    try:
        if cmd == "ingest":
            inserted, examined = mgr.ingest_new_window_features(batch_size=int(getattr(args, "batch_size", INGEST_BATCH_SIZE)))
            print(f"Inserted {inserted} rows (examined {examined})")
            return 0

        if cmd == "run":
            use_subprocess = True
            if getattr(args, "no_subprocess", False):
                use_subprocess = False
            elif getattr(args, "use_subprocess", False):
                use_subprocess = True
            timeout = int(getattr(args, "timeout", 60 * 60 * 4))
            res = mgr.run_retrain_once(use_subprocess=use_subprocess, timeout=timeout)
            # print summary
            print(json.dumps({
                "exit_code": res.get("exit_code"),
                "duration_sec": res.get("duration_sec"),
                "artifacts": res.get("artifacts"),
                "stdout_tail": (res.get("stdout") or "")[-2000:],
                "stderr_tail": (res.get("stderr") or "")[-2000:]
            }, ensure_ascii=False, indent=2))
            return 0 if res.get("exit_code") == 0 else 2

        if cmd == "start":
            interval = int(getattr(args, "interval", RETRAIN_INTERVAL_SECONDS))
            ok = mgr.start_scheduler(interval_seconds=interval)
            print("Scheduler started:", ok)
            if ok:
                try:
                    while True:
                        time.sleep(1)
                except KeyboardInterrupt:
                    mgr.stop_scheduler()
                    print("Scheduler stopped by user")
            return 0

        if cmd == "stop":
            ok = mgr.stop_scheduler()
            print("Scheduler stopped:", ok)
            return 0

        if cmd == "status":
            st = mgr.status()
            print(json.dumps(st, indent=2, ensure_ascii=False))
            return 0

        if cmd == "promote":
            promote_f1 = float(getattr(args, "promote_f1", 0.75))
            dry_run = bool(getattr(args, "dry_run", False))
            ok, version = try_promote_recent_candidate(promote_f1=promote_f1, dry_run=dry_run)
            print("Promoted:", ok, "version:", version)
            return 0 if ok else 2

        # fallback
        parser.print_help()
        return 1

    except Exception:
        logger.exception("Unhandled exception in CLI")
        return 3


if __name__ == "__main__":
    rc = main_cli()
    sys.exit(rc)
