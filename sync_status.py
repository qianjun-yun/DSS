"""
Async compute/display handshake helper (enhancement step b).

Provides atomic JSON output + a lightweight status file so the browser can
detect "a new computation finished" WITHOUT ever reading a half-written file,
and without coupling display playback to compute speed.

Design (fully asynchronous):
  - Python computes at its own pace (may be non-real-time); the browser is not
    involved and keeps playing the previously loaded data smoothly.
  - When done, Python writes the big timeline JSON ATOMICALLY (temp file then
    os.replace -> the browser can never fetch a partially written file).
  - Python also writes a tiny status.json {timestamp, dataset, params, n_steps}.
  - The browser polls only the tiny status.json (a few hundred bytes); when the
    timestamp changes it shows a non-intrusive "new data available — refresh"
    chip. The user clicks it to load (so playback is never interrupted).

This keeps compute and display decoupled: a slow Python run cannot stutter the
browser, and the browser never loads a corrupt/partial dataset.
"""

import json
import os
import time
import tempfile


def write_json_atomic(path, obj):
    """Write JSON atomically: temp file in same dir, fsync, then os.replace.
    Guarantees readers see either the old file or the complete new file."""
    d = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", dir=d, suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)          # atomic on POSIX and Windows
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def update_status(status_path, dataset, json_path, n_steps, params=None,
                  extra=None):
    """Write/merge the tiny status file. Keeps a per-dataset entry so multiple
    dashboards can share one status.json."""
    status = {}
    if os.path.exists(status_path):
        try:
            with open(status_path) as f:
                status = json.load(f)
        except Exception:
            status = {}
    status.setdefault("datasets", {})
    status["datasets"][dataset] = {
        "json": os.path.basename(json_path),
        "timestamp": time.time(),
        "iso": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_steps": int(n_steps),
        "params": params or {},
        "extra": extra or {},
        "complete": True,
    }
    status["last_update"] = time.time()
    write_json_atomic(status_path, status)


def publish(dataset, json_path, obj, params=None, extra=None,
            status_path=None):
    """Convenience: atomically write the timeline JSON AND update status.
    `obj` must already contain meta/steps; n_steps is read from it if present."""
    if status_path is None:
        status_path = os.path.join(
            os.path.dirname(os.path.abspath(json_path)) or ".", "status.json")
    write_json_atomic(json_path, obj)
    n_steps = len(obj.get("steps", [])) if isinstance(obj, dict) else 0
    update_status(status_path, dataset, json_path, n_steps,
                  params=params, extra=extra)
    return {"json": json_path, "status": status_path, "n_steps": n_steps}


if __name__ == "__main__":
    # self-test: atomic write + status update + readback
    import numpy as np
    demo = {"meta": {"demo": True}, "steps": [{"t": float(i)} for i in range(5)]}
    r = publish("demo", "/tmp/_demo_timeline.json", demo,
                params={"adaptive": True, "fine_dt": 1.0})
    print("published:", r)
    st = json.load(open(r["status"]))
    print("status datasets:", list(st["datasets"].keys()))
    print("demo entry:", st["datasets"]["demo"])
    # verify atomic file is complete + parseable
    d = json.load(open("/tmp/_demo_timeline.json"))
    print("readback steps:", len(d["steps"]), "OK")
