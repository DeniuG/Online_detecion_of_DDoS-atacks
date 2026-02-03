# perf_tests/time_utils.py
import time, csv, os, datetime
from contextlib import contextmanager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "/perf_tests", "timings.csv")
os.makedirs(os.path.dirname(CSV), exist_ok=True)

def ensure_header():
    if not os.path.exists(CSV) or os.path.getsize(CSV) == 0:
        with open(CSV, "w", newline="", encoding="utf-8") as f:
            f.write("timestamp,wf_id,stage,duration_ms,model_version,batch_size,notes\n")

def write_timing(wf_id, stage, duration_ms, model_version=None, batch_size=None, notes=None):
    ensure_header()
    ts = datetime.datetime.utcnow().isoformat()
    with open(CSV, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([ts, wf_id or "", stage, f"{duration_ms:.3f}", model_version or "", batch_size or "", notes or ""])

@contextmanager
def time_block(stage, wf_id=None, model_version=None, batch_size=None, notes=None):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dur = (time.perf_counter() - t0) * 1000.0
        try:
            write_timing(wf_id, stage, dur, model_version, batch_size, notes)
        except Exception:
            pass
