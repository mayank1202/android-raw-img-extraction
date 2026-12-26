#!/usr/bin/env python3
"""
gui/server.py - Local, OS-agnostic browser GUI for the Galaxy S24 raw tools.

Python 3.9+ standard library for the server itself. numpy (already needed by the scripts) is used,
when installed, for DNG metadata in the file list and for raw previews.

  python gui/server.py --open          # starts the server and opens http://127.0.0.1:8765
  python gui/server.py --port 9000

Security: binds to 127.0.0.1 and rejects requests whose Host header is not localhost. The server
can read and write any file your user account can, so do not expose it to a network.
"""

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "scripts"
PAGE = HERE / "index.html"
RAW_EXTS = {".dng", ".arw", ".raf", ".orf", ".nef", ".nrw", ".cr2", ".cr3", ".rw2", ".pef", ".srw"}
IMG_EXTS = {".jpg", ".jpeg", ".png"}
TEXT_EXTS = {".json", ".txt", ".log", ".csv", ".md"}
MAX_BODY = 1 << 20
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")

JOBS = {}
JOBS_LOCK = threading.Lock()
META_CACHE = {}      # path -> (mtime, info)
PREVIEW_CACHE = {}   # (path, mtime, side) -> png bytes
CACHE_LOCK = threading.Lock()

sys.path.insert(0, str(SCRIPTS))
try:
    import numpy as np
except ImportError:
    np = None
try:
    import dng_to_aiisp as d2a
except Exception:
    d2a = None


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
    value = value.strip() if isinstance(value, str) else value
    return str(Path(str(value)).expanduser().resolve()) if value else None


def safe_name(value, name):
    value = (value or "").strip()
    if not value:
        return None
    if not NAME_RE.match(value):
        raise BadRequest(f"{name}: use letters, digits, '_', '-', '.' only")
    return value


def light_args(params):
    """Scene-light options shared by the training modes."""
    argv = []
    if str(params.get("cct") or "").strip():
        argv += ["--cct", str(as_float(params["cct"], "light CCT", 1000, 25000))]
    light = str(params.get("light") or "").strip()
    if light:
        if len(light) > 80 or light.startswith("-") or not light.isprintable():
            raise BadRequest("light source: up to 80 characters, not starting with '-'")
        argv += ["--light", light]
    if optional_path(params.get("conditions")):
        argv += ["--conditions", existing([params["conditions"].strip()], "conditions file")[0]]
    return argv


# ---------------------------------------------------------------- command builders
def build_command(tool, params):
    """Return (argv, folder_to_list_afterwards). Every option is validated; no shell is used."""
    py = sys.executable
    inputs = params.get("inputs") or []

    if tool == "inspect":
        return [py, str(SCRIPTS / "extract_bayer.py"), *existing(inputs, "inputs"), "--info"], None

    if tool == "extract":
        files = existing(inputs, "inputs")
        argv = [py, str(SCRIPTS / "extract_bayer.py"), *files]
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
        return argv, out or _folder_of(files[0])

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
        if params.get("mode", "training") == "training":
            argv += light_args(params)
        return argv, out or _folder_of(files[0])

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
        argv += ["--ghost-threshold", str(as_float(params.get("ghost_threshold", 0.1), "ghost threshold", 0.01, 1.0))]
        mode = choice(params.get("mode", "training"), {"training", "inference"}, "mode")
        argv += ["--mode", mode]
        if str(params.get("base_iso") or "").strip():
            argv += ["--base-iso", str(as_float(params["base_iso"], "base ISO", 1, 1e6))]
        if mode == "training":
            argv += light_args(params)
            if optional_path(params.get("hdr_jpeg")):
                argv += ["--hdr-jpeg", existing([params["hdr_jpeg"].strip()], "HDR JPEG")[0]]
        if params.get("no_thumbnail"):
            argv.append("--no-thumbnail")
        if params.get("no_align"):
            argv.append("--no-align")
        if params.get("no_deghost"):
            argv.append("--no-deghost")
        if optional_path(params.get("sensorsim")):
            argv += ["--sensorsim", optional_path(params["sensorsim"])]
        return argv, out

    if tool == "dataset":
        root = Path(existing([params.get("dataset")] if params.get("dataset") else [], "dataset folder")[0])
        if not root.is_dir():
            raise BadRequest("dataset: choose a folder")
        argv = [py, str(SCRIPTS / "s24_dataset_to_aiisp.py"), str(root)]
        if optional_path(params.get("conditions")):
            argv += ["--conditions", existing([params["conditions"].strip()], "conditions file")[0]]
        if params.get("by_order"):
            argv.append("--by-order")
        if params.get("info"):
            return argv + ["--list"], None
        out = Path(optional_path(params.get("out_dir")) or root.with_name(root.name + "_train"))
        if out == root or root in out.parents:
            raise BadRequest("output folder: choose one outside the dataset folder")
        argv += ["--out-dir", str(out)]
        if str(params.get("base_iso") or "").strip():
            argv += ["--base-iso", str(as_float(params["base_iso"], "base ISO", 1, 1e6))]
        if optional_path(params.get("sensorsim")):
            argv += ["--sensorsim", optional_path(params["sensorsim"])]
        return argv, str(out)

    if tool == "decompand":
        meta = existing([params.get("meta")] if params.get("meta") else [], "metadata JSON")[0]
        argv = [py, str(SCRIPTS / "decompand.py"), "--meta", meta,
                "--output-bitdepth", str(as_int(params.get("output_bitdepth", 8), "output bit depth", 1, 16)),
                "--gamma", str(as_float(params.get("gamma", 2.2), "gamma", 0.01, 10))]
        if params.get("black_before"):
            argv.append("--black-before-decompand")
        if params.get("intermediates"):
            argv.append("--save-intermediates")
        return argv, str(Path(meta).parent)

    raise BadRequest(f"unknown tool: {tool}")


def _folder_of(path):
    p = Path(path)
    return str(p if p.is_dir() else p.parent)


# ---------------------------------------------------------------- file metadata
def raw_meta(path):
    """Cheap header-only metadata for a DNG (ISO, exposure, sensor). None if unavailable."""
    if d2a is None or path.suffix.lower() != ".dng":
        return None
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    with CACHE_LOCK:
        hit = META_CACHE.get(str(path))
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        sc = d2a.scan(path)
        info = {"iso": _num(sc.get("iso")), "exposure_s": _num(sc.get("exposure_s")),
                "sensor": sc.get("sensor_model"), "active_hw": list(sc.get("active_hw") or [])}
    except Exception as ex:
        info = {"error": f"{type(ex).__name__}: {ex}"}
    with CACHE_LOCK:
        META_CACHE[str(path)] = (mtime, info)
    return info


def _num(v):
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def json_kind(path):
    """Classify a JSON file so the GUI can offer the right next step."""
    try:
        if path.stat().st_size > 4 << 20:
            return None
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    return {"decompand": isinstance(d.get("decompand"), dict),
            "raw_file": d.get("raw_file") if isinstance(d.get("raw_file"), str) else None}


def file_entry(c, with_meta=True):
    st = c.stat()
    ext = c.suffix.lower()
    e = {"name": c.name, "path": str(c), "size": st.st_size, "mtime": st.st_mtime, "ext": ext,
         "raw": ext in RAW_EXTS, "previewable": ext in IMG_EXTS or ext in RAW_EXTS or ext == ".raw"
         or ext in TEXT_EXTS}
    if with_meta and ext == ".dng":
        e["meta"] = raw_meta(c)
        for jx in (".jpg", ".jpeg", ".JPG", ".JPEG"):
            j = c.with_suffix(jx)
            if j.exists():
                e["jpeg"] = str(j)
                break
    if with_meta and ext == ".json":
        e["json"] = json_kind(c)
    return e


def find_bursts(files):
    """Group DNGs that look like one exposure-bracketed burst."""
    dngs = [f for f in files if f["ext"] == ".dng" and f.get("meta") and f["meta"].get("exposure_s")
            and f["meta"].get("iso")]
    groups = {}
    for f in dngs:  # Open Camera bracket naming: IMG_<date>_<time>_0.dng, _1, _2 ...
        prefix = re.sub(r"[_-]\d{1,2}$", "", Path(f["name"]).stem)
        key = (prefix, f["meta"].get("sensor"))
        groups.setdefault(key, []).append(f)
    found, used = [], set()
    for (_, _), g in groups.items():
        if len(g) >= 2:
            found.append(g)
            used.update(x["path"] for x in g)
    rest = sorted((f for f in dngs if f["path"] not in used), key=lambda f: f["mtime"])
    cur = []
    for f in rest:  # fall back to capture-time proximity (same sensor, within 3 s)
        if cur and (f["mtime"] - cur[-1]["mtime"] > 3 or f["meta"].get("sensor") != cur[0]["meta"].get("sensor")):
            if len(cur) >= 2:
                found.append(cur)
            cur = []
        cur.append(f)
    if len(cur) >= 2:
        found.append(cur)
    bursts = []
    for g in found:
        E = [f["meta"]["exposure_s"] * f["meta"]["iso"] for f in g]
        if len({round(e, 9) for e in E}) < 2 or len(g) > 9:
            continue
        emax = max(E)
        evs = [round(math.log2(e / emax), 1) for e in E]
        order = sorted(range(len(g)), key=lambda i: g[i]["name"])
        bursts.append({"files": [g[i]["path"] for i in order], "names": [g[i]["name"] for i in order],
                       "ev": [evs[i] for i in order], "time": min(f["mtime"] for f in g)})
    return sorted(bursts, key=lambda b: b["time"])


# ---------------------------------------------------------------- previews
def png_bytes(img):
    """Encode an HxW (gray) or HxWx3 uint8 array as PNG, standard library only."""
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    ctype = 2 if img.ndim == 3 else 0
    rows = img.reshape(h, -1)
    raw = b"".join(b"\x00" + rows[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def mosaic_to_rgb(lin, cfa, max_side, sat=None):
    """Quick look: 2x2 bin a black-subtracted Bayer mosaic to RGB, grey-world balance, gamma.
    sat: black-subtracted level at which a sample is clipped; clipped pixels are shown white."""
    h, w = lin.shape
    h2, w2 = h // 2 * 2, w // 2 * 2
    lin = lin[:h2, :w2].astype(np.float32)
    if isinstance(cfa, (list, tuple)):  # [["R","G"],["G","B"]] or ["R","G","G","B"]
        cfa = "".join(str(c) for row in cfa for c in (row if isinstance(row, (list, tuple)) else [row]))
    cfa = re.sub(r"[^RGB]", "", str(cfa or "").upper())
    if len(cfa) == 4 and set(cfa) <= set("RGB") and cfa.count("G") == 2:
        planes = {"R": [], "G": [], "B": []}
        for i, ch in enumerate(cfa):
            planes[ch].append(lin[i // 2::2, i % 2::2])
        rgb = np.stack([planes["R"][0], (planes["G"][0] + planes["G"][1]) / 2, planes["B"][0]], -1)
        clipped = None
        if sat:
            clipped = np.maximum.reduce([planes["R"][0], planes["G"][0], planes["G"][1], planes["B"][0]]) >= sat
        ok = ~clipped if clipped is not None and (~clipped).any() else np.ones(rgb.shape[:2], bool)
        means = rgb[ok].mean(0) + 1e-6
        rgb *= means[1] / means
        if clipped is not None and clipped.any():
            rgb[clipped] = rgb[ok].max() if ok.any() else rgb.max()
    else:
        rgb = lin
    step = max(1, math.ceil(max(rgb.shape[:2]) / max_side))
    rgb = rgb[::step, ::step]
    top = float(np.percentile(rgb, 99.5)) or 1.0
    out = np.clip(rgb / top, 0, 1) ** (1 / 2.2)
    return (out * 255 + 0.5).astype(np.uint8)


def sidecar_for(raw):
    for c in (raw.with_suffix(".json"), raw.with_name(raw.stem + "_meta.json")):
        if c.exists():
            return c
    for c in raw.parent.glob("*.json"):
        k = json_kind(c)
        if k and k.get("raw_file") == raw.name:
            return c
    return None


def preview_png(path, max_side=1200):
    if np is None:
        raise BadRequest("install numpy to see raw previews")
    st = path.stat()
    key = (str(path), st.st_mtime, max_side)
    with CACHE_LOCK:
        if key in PREVIEW_CACHE:
            return PREVIEW_CACHE[key]
    ext = path.suffix.lower()
    if ext == ".dng":
        if d2a is None:
            raise BadRequest("dng_to_aiisp.py could not be imported, so DNGs cannot be previewed")
        mosaic, info = d2a.extract(path, "active")
        black = float(np.mean(np.asarray(info.get("black_2x2", 0), dtype=np.float64)))
        sat = 0.97 * (float(info.get("white") or mosaic.max()) - black)
        img = mosaic_to_rgb(np.maximum(mosaic.astype(np.float32) - black, 0), info.get("cfa"), max_side, sat)
    elif ext == ".raw":
        side = sidecar_for(path)
        if not side:
            raise BadRequest("no metadata JSON with width/height found next to this .raw file")
        m = json.loads(side.read_text(encoding="utf-8"))
        w, h = int(m.get("width") or 0), int(m.get("height") or 0)
        if not w or not h:
            raise BadRequest(f"{side.name} has no width/height")
        n = st.st_size
        dtype = "<u2" if n == w * h * 2 else "u1" if n == w * h else "<f4" if n == w * h * 4 else None
        if not dtype:
            raise BadRequest(f"file size {n} does not match {w}x{h} at 8, 16 or 32 bits")
        a = np.fromfile(path, dtype=dtype, count=w * h).reshape(h, w).astype(np.float32)
        dc = m.get("decompand") if isinstance(m.get("decompand"), dict) else {}
        knees = dc.get("kneepoints") or m.get("compand_knees")
        if knees and dtype != "u1":
            k = np.asarray(knees, dtype=np.float64)
            a = np.interp(a, k[:, 0], k[:, 1]).astype(np.float32)
        black = dc.get("black_level_2x2") or m.get("black_level_2x2")
        if dtype != "u1" and black:
            a = np.maximum(a - float(np.mean(black)), 0)
        img = mosaic_to_rgb(a, m.get("cfa_pattern") or m.get("cfa"), max_side)
    else:
        raise BadRequest("no preview for this file type")
    data = png_bytes(img)
    with CACHE_LOCK:
        if len(PREVIEW_CACHE) > 64:
            PREVIEW_CACHE.clear()
        PREVIEW_CACHE[key] = data
    return data


# ---------------------------------------------------------------- jobs
def list_outputs(folder, since=None):
    if not folder or not os.path.isdir(folder):
        return []
    out = []
    try:
        root = Path(folder)
        found = list(root.iterdir())
        if (root / "dataset.json").is_file():          # a training dataset: samples are one level down
            found += [c for sub in ("hdr", "frames") if (root / sub).is_dir() for c in (root / sub).iterdir()]
        for c in sorted(found, key=lambda c: c.name.lower()):
            if c.is_file():
                e = file_entry(c)
                e["new"] = bool(since and e["mtime"] >= since - 1)
                out.append(e)
    except OSError:
        pass
    out.sort(key=lambda e: (not e["new"], e["name"].lower()))
    return out[:300]


def run_job(job):
    try:
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        proc = subprocess.Popen(job["argv"], cwd=str(SCRIPTS), stdout=subprocess.PIPE, env=env,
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
    except Exception as ex:
        with JOBS_LOCK:
            job["log"].append(f"GUI error: {type(ex).__name__}: {ex}")
            job["status"] = "failed"
    finally:
        with JOBS_LOCK:
            job["finished"] = time.time()
            job.pop("proc", None)
        job["outputs"] = list_outputs(job["folder"], since=job["started"])


def start_job(tool, params, summary):
    argv, folder = build_command(tool, params)
    job_id = uuid.uuid4().hex[:10]
    job = {"id": job_id, "tool": tool, "summary": str(summary or "")[:120], "argv": argv, "folder": folder,
           "status": "running", "log": [], "returncode": None, "started": time.time(), "finished": None,
           "outputs": []}
    with JOBS_LOCK:
        JOBS[job_id] = job
    threading.Thread(target=run_job, args=(job,), daemon=True).start()
    return job_id


def public_job(job, with_log=True):
    with JOBS_LOCK:
        d = {k: job[k] for k in ("id", "tool", "summary", "status", "returncode", "started", "finished", "folder")}
        d["command"] = " ".join(f'"{a}"' if " " in a else a for a in job["argv"][1:])
        if with_log:
            d["log"] = job["log"][-4000:]
    d["outputs"] = job.get("outputs", []) if with_log else []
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
    if p.is_file():
        p = p.parent
    if not p.is_dir():
        raise BadRequest(f"not a folder: {p}")
    dirs, files = [], []
    try:
        children = sorted(p.iterdir(), key=lambda c: c.name.lower())
    except PermissionError:
        raise BadRequest(f"permission denied: {p}")
    raw_budget = 600
    for c in children:
        if c.name.startswith("."):
            continue
        try:
            if c.is_dir():
                dirs.append({"name": c.name, "path": str(c)})
            elif c.is_file():
                with_meta = raw_budget > 0
                if c.suffix.lower() == ".dng":
                    raw_budget -= 1
                files.append(file_entry(c, with_meta))
        except OSError:
            continue
    files = files[:5000]
    roots = []
    if os.name == "nt":
        roots = [f"{d}:\\" for d in "CDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.exists(f"{d}:\\")]
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "dirs": dirs,
            "files": files, "bursts": find_bursts(files), "home": str(Path.home()), "roots": roots,
            "sep": os.sep}


def open_in_file_manager(path):
    p = Path(path)
    if not p.exists():
        raise BadRequest(f"not found: {p}")
    target = str(p if p.is_dir() else p.parent)
    if sys.platform.startswith("win"):
        os.startfile(target)  # noqa: S606 - local GUI action
    elif sys.platform == "darwin":
        subprocess.Popen(["open", target])
    else:
        try:
            subprocess.Popen(["xdg-open", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            raise BadRequest("no file manager found (xdg-open is missing); the folder is " + target)
    return target


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "S24Tools/2.0"

    def log_message(self, fmt, *args):
        pass

    def _host_ok(self):
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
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
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/browse":
            return self._json(browse(q.get("path", "")))
        if url.path == "/api/jobs":
            with JOBS_LOCK:
                jobs = list(JOBS.values())
            return self._json({"jobs": [public_job(j, with_log=False) for j in reversed(jobs)][:100]})
        if url.path == "/api/job":
            with JOBS_LOCK:
                job = JOBS.get(q.get("id", ""))
            if not job:
                return self._json({"error": "no such job"}, 404)
            return self._json(public_job(job))
        if url.path == "/api/preview":
            p = Path(q.get("path", "")).expanduser()
            if not p.is_file():
                raise BadRequest(f"not found: {p}")
            ext = p.suffix.lower()
            if ext in IMG_EXTS:
                if p.stat().st_size > 64 << 20:
                    raise BadRequest("image too large to preview")
                return self._send(200, p.read_bytes(), "image/png" if ext == ".png" else "image/jpeg")
            return self._send(200, preview_png(p), "image/png")
        if url.path == "/api/text":
            p = Path(q.get("path", "")).expanduser()
            if not p.is_file() or p.suffix.lower() not in TEXT_EXTS:
                raise BadRequest("only .json/.txt/.log/.csv/.md files can be viewed")
            if p.stat().st_size > 4 << 20:
                raise BadRequest("file too large to view")
            return self._send(200, p.read_bytes(), "text/plain; charset=utf-8")
        if url.path == "/api/health":
            return self._json({"ok": True, "scripts": str(SCRIPTS), "python": sys.version.split()[0],
                               "numpy": np is not None, "dng_meta": d2a is not None,
                               "platform": sys.platform})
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
            job_id = start_job(str(body.get("tool", "")), body.get("params") or {}, body.get("summary"))
            return self._json({"id": job_id})
        if url.path == "/api/cancel":
            return self._json({"cancelled": cancel_job(str(body.get("id", "")))})
        if url.path == "/api/reveal":
            return self._json({"opened": open_in_file_manager(str(body.get("path", "")))})
        return self._json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser(description="Browser GUI for the Galaxy S24 raw tools.")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (keep 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="also open the GUI in your default browser")
    a = ap.parse_args()
    if not PAGE.exists() or not SCRIPTS.is_dir():
        sys.exit("gui/index.html or scripts/ not found next to this server")
    try:
        httpd = ThreadingHTTPServer((a.host, a.port), Handler)
    except OSError as ex:
        sys.exit(f"cannot listen on port {a.port} ({ex}). Is the GUI already running? Try --port {a.port + 1}")
    url = f"http://127.0.0.1:{a.port}/"
    print(f"S24 raw tools GUI at {url}  (Ctrl+C to stop)")
    if np is None:
        print("note: numpy is not installed - ISO/exposure columns and previews are off")
    if a.open:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
