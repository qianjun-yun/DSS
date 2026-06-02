"""
DSS local compute service (single-user, localhost only).

Two jobs in one zero-dependency script:
  1. Static file server for the dashboards + JSON (as before).
  2. A small compute backend so the browser can launch Python runs and watch
     progress WITHOUT leaving the page.

Endpoints (all localhost):
  GET  /                         -> static files (dashboards, json, png, ...)
  GET  /api/jobs                 -> registry of runnable experiments + schema
  POST /api/run   {job, params}  -> start a run in a background thread
  GET  /api/progress             -> current job state {state, pct, msg, ...}
  GET  /api/result               -> last finished job summary

Design (single user, single machine):
  - ONE task at a time. While a job runs, /api/run returns 409 (busy).
  - Worker runs in a background thread; HTTP server is threaded so it stays
    responsive and can report progress.
  - Progress held in memory AND mirrored to run_status.json.
  - On success, the run uses the existing atomic publish + status.json
    handshake, so dashboards show "new data" as usual.
  - No auth, no remote exposure. Bind to 127.0.0.1 only.

Stop with Ctrl+C. Works on Windows / macOS / Linux, Python 3.9+.
"""
import http.server
import socketserver
import webbrowser
import os
import sys
import json
import threading
import time
import traceback

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
DIRECTORY = os.path.dirname(os.path.abspath(__file__))

JOBS = {
    "cluster": {
        "label": "Multi-target cluster engagement",
        "module": "run_cluster_slice", "func": "run_cluster_slice",
        "dataset": "cluster", "json": "cluster_timeline.json",
        "params": [
            {"name": "band", "type": "choice", "choices": ["LWIR", "MWIR"],
             "default": "LWIR", "note": "LWIR 8-12um vs MWIR 3-5um; LWIR favored against cold midcourse targets on cold-space background."},
            {"name": "aperture", "type": "float", "default": 0.30, "min": 0.1, "max": 1.0,
             "note": "Primary aperture (m). 0.3 m is a canonical small-sat IR aperture; drives diffraction limit & SNR."},
            {"name": "sat_altitude", "type": "float", "default": 1000000.0, "min": 500000.0, "max": 2000000.0,
             "note": "DSS orbit altitude (m). ~1000 km anchors to PWSA tracking-layer studies."},
            {"name": "sat_inclination", "type": "float", "default": 81.0, "min": 30.0, "max": 90.0,
             "note": "Orbit inclination (deg). 81deg = canonical high-inclination tracking shell."},
            {"name": "adaptive", "type": "bool", "default": True,
             "note": "Adaptive time-step: 1 s only inside detection windows, coarse elsewhere."},
        ],
    },
    "rrdi": {
        "label": "RRDI cueing-chain discrimination",
        "module": "run_cluster_rrdi", "func": "run_cluster_rrdi",
        "dataset": "rrdi", "json": "cluster_rrdi_timeline.json",
        "params": [
            {"name": "aperture", "type": "float", "default": 0.30, "min": 0.1, "max": 1.0,
             "note": "Shared optical aperture (m)."},
            {"name": "adaptive", "type": "bool", "default": True,
             "note": "Adaptive stepping; cueing chain runs only inside the R^-4 RRDI window."},
            {"name": "rrdi_dwell_s", "type": "float", "default": 30.0, "min": 5.0, "max": 120.0,
             "note": "Cueing-chain cadence inside the window (s). Bounds expensive attitude solves."},
        ],
    },
    "slice": {
        "label": "Single-target end-to-end slice",
        "module": "run_slice", "func": "run_slice",
        "dataset": "slice", "json": "slice_timeline.json",
        "params": [
            {"name": "band", "type": "choice", "choices": ["LWIR", "MWIR"], "default": "LWIR",
             "note": "Passive band."},
            {"name": "aperture", "type": "float", "default": 0.30, "min": 0.1, "max": 1.0,
             "note": "Aperture (m)."},
        ],
    },
    "full": {
        "label": "Full boost-to-midcourse two-satellite engagement",
        "module": "run_full_engagement", "func": "run_full_engagement",
        "dataset": "full", "json": "full_engagement_timeline.json",
        "params": [
            {"name": "aperture", "type": "float", "default": 0.30, "min": 0.1, "max": 1.0,
             "note": "Midcourse DSS aperture (m)."},
        ],
    },
}

_LOCK = threading.Lock()
_STATE = {"state": "idle", "job": None, "pct": 0, "msg": "", "started": None,
          "finished": None, "error": None, "result": None}


def _write_run_status():
    tmp = os.path.join(DIRECTORY, ".run_status.tmp")
    path = os.path.join(DIRECTORY, "run_status.json")
    try:
        with open(tmp, "w") as f:
            json.dump(_STATE, f)
        os.replace(tmp, path)
    except Exception:
        pass


def set_progress(pct, msg=""):
    with _LOCK:
        _STATE["pct"] = round(float(pct), 1)
        if msg:
            _STATE["msg"] = msg
    _write_run_status()


def _coerce(params, schema):
    out = {}
    by_name = {p["name"]: p for p in schema}
    for k, v in (params or {}).items():
        if k not in by_name:
            continue
        spec = by_name[k]
        t = spec["type"]
        try:
            if t == "float":
                v = float(v)
                if "min" in spec:
                    v = max(spec["min"], min(spec["max"], v))
            elif t == "bool":
                v = bool(v)
            elif t == "choice":
                if v not in spec["choices"]:
                    continue
        except Exception:
            continue
        out[k] = v
    return out


def _worker(job_id, params):
    import importlib
    spec = JOBS[job_id]
    try:
        set_progress(2, "loading %s..." % spec["module"])
        mod = importlib.import_module(spec["module"])
        importlib.reload(mod)
        fn = getattr(mod, spec["func"])

        def cb(p, m=""):
            set_progress(2 + 0.9 * p, m)

        set_progress(5, "running simulation...")
        clean = _coerce(params, spec["params"])
        try:
            tl = fn(progress_cb=cb, **clean)
        except TypeError:
            tl = fn(**clean)
        set_progress(94, "publishing results...")

        import sync_status
        n = len(tl.get("steps", [])) if isinstance(tl, dict) else 0
        sync_status.publish(spec["dataset"], spec["json"], tl,
                            params={**clean, "n_steps": n})
        with _LOCK:
            _STATE["result"] = {"job": job_id, "dataset": spec["dataset"],
                                "json": spec["json"], "n_steps": n,
                                "params": clean,
                                "iso": time.strftime("%Y-%m-%d %H:%M:%S")}
        set_progress(100, "done")
        with _LOCK:
            _STATE["state"] = "done"
            _STATE["finished"] = time.time()
    except Exception as e:
        with _LOCK:
            _STATE["state"] = "error"
            _STATE["error"] = "%s: %s" % (type(e).__name__, e)
            _STATE["finished"] = time.time()
        _write_run_status()
        traceback.print_exc()


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=DIRECTORY, **k)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/jobs"):
            reg = {jid: {"label": j["label"], "dataset": j["dataset"],
                         "params": j["params"]} for jid, j in JOBS.items()}
            return self._json(200, {"jobs": reg})
        if self.path.startswith("/api/progress"):
            with _LOCK:
                return self._json(200, dict(_STATE))
        if self.path.startswith("/api/result"):
            with _LOCK:
                return self._json(200, _STATE.get("result") or {})
        return super().do_GET()

    def do_POST(self):
        if not self.path.startswith("/api/run"):
            return self._json(404, {"error": "unknown endpoint"})
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            return self._json(400, {"error": "bad json"})
        job_id = payload.get("job")
        if job_id not in JOBS:
            return self._json(400, {"error": "unknown job '%s'" % job_id})
        with _LOCK:
            if _STATE["state"] == "running":
                return self._json(409, {"error": "busy",
                                        "running": _STATE["job"],
                                        "pct": _STATE["pct"]})
            _STATE.update({"state": "running", "job": job_id, "pct": 0,
                           "msg": "queued", "started": time.time(),
                           "finished": None, "error": None})
        _write_run_status()
        threading.Thread(target=_worker,
                         args=(job_id, payload.get("params", {})),
                         daemon=True).start()
        return self._json(202, {"started": job_id})


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    os.chdir(DIRECTORY)
    httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = "http://localhost:%d/dss_portal.html" % PORT
    print("DSS compute service at http://localhost:%d/  (localhost only)" % PORT)
    print("Opening portal: %s" % url)
    print("You can launch runs from the web UI; progress shows on the page.")
    print("Press Ctrl+C to stop.")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")
