#!/usr/bin/env python3
"""
gui/server.py - Local, OS-agnostic browser GUI for the Galaxy S24 raw tools.

Standard library only (Python 3.9+). Serves gui/index.html and runs the scripts in ../scripts
as subprocesses, one job per run, with live log output.

  python gui/server.py                 # http://127.0.0.1:8765
  python gui/server.py --port 9000 --open

Security: binds to 127.0.0.1 and rejects requests whose Host header is not localhost. The server
can read and write any file your user account can, so do not expose it to a network.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"
PAGE = HERE / "index.html"
RAW_EXTS = {".dng", ".arw", ".raf", ".orf", ".nef", ".nrw", ".cr2", ".cr3", ".rw2", ".pef", ".srw", ".raw"}
MAX_BODY = 1 << 20
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")

JOBS = {}
JOBS_LOCK = threading.Lock()


class BadRequest(Exception):
    pass


# ---------------------------------------------------------------- validation helpers
def choice(value, allowed, name):
    if value not in allowed:
        raise BadRequest(f"{name} must be one of {sorted(allowed)}")
    return value


def as_int(value, name, lo, hi):
    try:
        v = int(value)
    except (TypeError, ValueError):
        raise BadRequest(f"{name} must be a whole number")
    if not lo <= v <= hi:
        raise BadRequest(f"{name} must be between {lo} and {hi}")
    return v


def as_float(value, name, lo, hi):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise BadRequest(f"{name} must be a number")
    if not lo <= v <= hi:
        raise BadRequest(f"{name} must be between {lo} and {hi}")
    return v


def existing(paths, name, min_count=1):
    if not isinstance(paths, list) or len(paths) < min_count:
        raise BadRequest(f"{name}: select at least {min_count} file(s) or folder(s)")
    out = []
    for s in paths:
        p = Path(str(s)).expanduser()
        if not p.exists():
            raise BadRequest(f"not found: {p}")
        out.append(str(p.resolve()))
    return out


def optional_path(value):
    value = (value or "").strip() if isinstance(value, str) else value
    return str(Path(str(value)).expanduser().resolve()) if value else None


def safe_name(value, name):
    value = (value or "").strip()
    if not value:
        return None
    if not NAME_RE.match(value):
        raise BadRequest(f"{name}: use letters, digits, '_', '-', '.' only")
    return value


# ---------------------------------------------------------------- command builders
def build_command(tool, params):
    """Return (argv, folder_to_list_afterwards). Every option is validated; no shell is used."""
    py = sys.executable
    inputs = params.get("inputs") or []

    if tool == "inspect":
        return [py, str(SCRIPTS / "extract_bayer.py"), *existing(inputs, "inputs"), "--info"], None

    if tool == "extract":
        argv = [py, str(SCRIPTS / "extract_bayer.py"), *existing(inputs, "inputs")]
        out = optional_path(params.get("out_dir"))
        if params.get("recursive"):
            argv.append("-r")
        if out:
            argv += ["--out-dir", out]
        argv += ["--backend", choice(params.get("backend", "auto"),
                                     {"auto", "rawpy", "tifffile", "builtin"}, "backend")]
        argv += ["--crop", choice(params.get("crop", "visible"), {"visible", "full", "default"}, "crop")]
        if params.get("no_jpeg"):
            argv.append("--no-jpeg")
        return argv, out

    if tool == "dng":
        files = existing(inputs, "inputs")
        argv = [py, str(SCRIPTS / "dng_to_aiisp.py"), *files,
                "--mode", choice(params.get("mode", "training"), {"training", "inference"}, "mode")]
        if params.get("recursive"):
            argv.append("-r")
        if optional_path(params.get("sensorsim")):
            argv += ["--sensorsim", optional_path(params["sensorsim"])]
        if params.get("info"):
            return argv + ["--info"], None
        out = optional_path(params.get("out_dir"))
        if out:
            argv += ["--out-dir", out]
        if optional_path(params.get("jpeg_dir")):
            argv += ["--jpeg-dir", optional_path(params["jpeg_dir"])]
        argv += ["--crop", choice(params.get("crop", "auto"), {"auto", "active", "default", "full"}, "crop")]
        if str(params.get("base_iso") or "").strip():
            argv += ["--base-iso", str(as_float(params["base_iso"], "base ISO", 1, 1e6))]
        if params.get("no_ref_array"):
            argv.append("--no-ref-array")
        return argv, out

    if tool == "hdr":
        files = existing(inputs, "inputs", min_count=2)
        if params.get("info"):
            return [py, str(SCRIPTS / "hdr_burst_to_aiisp.py"), *files, "--info"], None
        out = optional_path(params.get("out_dir")) or str(Path(files[0]).parent / "hdr_out")
        argv = [py, str(SCRIPTS / "hdr_burst_to_aiisp.py"), *files, "--out-dir", out]
        name = safe_name(params.get("name"), "output name")
        if name:
            argv += ["--name", name]
        argv += ["--compand-bits", str(as_int(params.get("compand_bits", 12), "compand bits", 8, 16)),
                 "--sat-frac", str(as_float(params.get("sat_frac", 0.97), "saturation fraction", 0.5, 1.0))]
        if optional_path(params.get("sensorsim")):
            argv += ["--sensorsim", optional_path(params["sensorsim"])]
        return argv, out

    if tool == "decompand":
        meta = existing([params.get("meta")], "meta JSON")[0]
        argv = [py, str(SCRIPTS / "decompand.py"), "--meta", meta,
                "--output-bitdepth", str(as_int(params.get("output_bitdepth", 8), "output bit depth", 1, 16)),
                "--gamma", str(as_float(params.get("gamma", 2.2), "gamma", 0.01, 10))]
        if params.get("black_before"):
            argv.append("--black-before-decompand")
        if params.get("intermediates"):
            argv.append("--save-intermediates")
        return argv, str(Path(meta).parent)

    raise BadRequest(f"unknown tool: {tool}")


# ---------------------------------------------------------------- jobs
def list_outputs(folder):
    if not folder or not os.path.isdir(folder):
        return []
    out = []
    try:
        for c in sorted(Path(folder).iterdir(), key=lambda c: c.name.lower())[:300]:
            if c.is_file():
                out.append({"name": c.name, "path": str(c), "size": c.stat().st_size})
    except OSError:
        pass
    return out


def run_job(job):
    try:
        proc = subprocess.Popen(job["argv"], cwd=str(SCRIPTS), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                encoding="utf-8", errors="replace")
        with JOBS_LOCK:
            job["proc"] = proc
        for line in proc.stdout:
            with JOBS_LOCK:
                job["log"].append(line.rstrip("\n"))
        code = proc.wait()
        with JOBS_LOCK:
            job["returncode"] = code
            if job["status"] != "cancelled":
                job["status"] = "done" if code == 0 else "failed"
    except Exception as ex:  # the GUI must survive a failed launch
        with JOBS_LOCK:
            job["log"].append(f"GUI error: {type(ex).__name__}: {ex}")
            job["status"] = "failed"
    finally:
        with JOBS_LOCK:
            job["finished"] = time.time()
            job.pop("proc", None)
        job["outputs"] = list_outputs(job["folder"])


def start_job(tool, params):
    argv, folder = build_command(tool, params)
    job_id = uuid.uuid4().hex[:10]
    job = {"id": job_id, "tool": tool, "argv": argv, "folder": folder, "status": "running",
           "log": [], "returncode": None, "started": time.time(), "finished": None, "outputs": []}
    with JOBS_LOCK:
        JOBS[job_id] = job
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return job_id


def public_job(job, with_log=True):
    with JOBS_LOCK:
        d = {k: job[k] for k in ("id", "tool", "status", "returncode", "started", "finished", "folder")}
        d["command"] = " ".join(f'"{a}"' if " " in a else a for a in job["argv"][1:])
        d["log_lines"] = len(job["log"])
        if with_log:
            d["log"] = job["log"][-4000:]
    d["outputs"] = job.get("outputs", [])
    return d


def cancel_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job or job["status"] != "running" or "proc" not in job:
            return False
        job["status"] = "cancelled"
        job["proc"].terminate()
    return True


# ---------------------------------------------------------------- file browser
def browse(path):
    p = Path(path).expanduser() if path else Path.home()
    p = p.resolve()
    if not p.is_dir():
        raise BadRequest(f"not a folder: {p}")
    dirs, files = [], []
    try:
        children = sorted(p.iterdir(), key=lambda c: c.name.lower())
    except PermissionError:
        raise BadRequest(f"permission denied: {p}")
    for c in children:
        try:
            if c.is_dir():
                dirs.append({"name": c.name, "path": str(c)})
            elif c.is_file():
                files.append({"name": c.name, "path": str(c), "size": c.stat().st_size,
                              "raw": c.suffix.lower() in RAW_EXTS})
        except OSError:
            continue
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None,
            "dirs": dirs, "files": files[:5000], "home": str(Path.home())}


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "S24Tools/1.0"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _host_ok(self):
        host = (self.headers.get("Host") or "").split(":")[0].strip("[]")
        return host in ("127.0.0.1", "localhost", "::1")

    def _send(self, status, body, ctype):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, status=200):
        self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def _guard(self, fn):
        if not self._host_ok():
            return self._json({"error": "forbidden host"}, 403)
        try:
            fn()
        except BadRequest as ex:
            self._json({"error": str(ex)}, 400)
        except Exception as ex:
            self._json({"error": f"{type(ex).__name__}: {ex}"}, 500)

    def do_GET(self):
        self._guard(self._get)

    def do_POST(self):
        self._guard(self._post)

    def _get(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/browse":
            return self._json(browse((q.get("path") or [""])[0]))
        if url.path == "/api/jobs":
            with JOBS_LOCK:
                jobs = list(JOBS.values())
            return self._json({"jobs": [public_job(j, with_log=False) for j in reversed(jobs)][:100]})
        if url.path == "/api/job":
            job_id = (q.get("id") or [""])[0]
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                return self._json({"error": "no such job"}, 404)
            return self._json(public_job(job))
        if url.path == "/api/health":
            return self._json({"ok": True, "scripts": str(SCRIPTS)})
        return self._json({"error": "not found"}, 404)

    def _post(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            return self._json({"error": "request too large"}, 413)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            raise BadRequest("request body is not JSON")
        url = urlparse(self.path)
        if url.path == "/api/run":
            job_id = start_job(str(body.get("tool", "")), body.get("params") or {})
            return self._json({"id": job_id})
        if url.path == "/api/cancel":
            return self._json({"cancelled": cancel_job(str(body.get("id", "")))})
        return self._json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser(description="Browser GUI for the Galaxy S24 raw tools (stdlib only).")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (keep 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    a = ap.parse_args()
    if not PAGE.exists() or not SCRIPTS.is_dir():
        sys.exit("gui/index.html or scripts/ not found next to this server")
    httpd = ThreadingHTTPServer((a.host, a.port), Handler)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"S24 raw tools GUI at {url}  (Ctrl+C to stop)")
    if a.open:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
