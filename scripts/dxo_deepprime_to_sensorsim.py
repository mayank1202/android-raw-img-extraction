#!/usr/bin/env python3
"""
dxo_deepprime_to_sensorsim.py - Convert DxO's DeepPRIME sample raws (deepprime_images.zip, several camera
brands) to sensorsim captures: one headless Bayer .raw per photo with a training JSON and an inference JSON.

Needs dng_to_aiisp.py and extract_bayer.py in the same folder, and:  pip install -U rawpy numpy pillow

  python dxo_deepprime_to_sensorsim.py --out-dir data/dxo                         # downloads the zip (130 MB)
  python dxo_deepprime_to_sensorsim.py deepprime_images.zip --out-dir data/dxo    # zip you already have
  python dxo_deepprime_to_sensorsim.py FOLDER_OR_RAW_FILE --out-dir data/dxo --mode inference
  python dxo_deepprime_to_sensorsim.py deepprime_images.zip --list                # unpack, show what will convert

LICENCE: DxO allows these raws only for a personal assessment of its software. Any other use, which includes
training a network, needs permission from the photographers.

Output
  <out>/inference/<name>.raw .json     the capture record alone (schema efficient-isp/raw-capture v1.0)
  <out>/training/<name>.raw .json      flat sensorsim sidecar + the same record under "capture_record" + the
                                       camera's own estimates: awb_gains, illuminant_cct / _xy, ccm_cam_to_srgb
  <out>/training/<name>_ref.jpg        the camera's JPEG embedded in the raw, byte for byte
  <out>/training/<name>_gt.npz         ref_isp_rgb8 (3,h,w) uint8: that JPEG in sensor orientation, only when it
                                       is full size and measured to line up with the raw (see below)
  <out>/*/manifest.jsonl, <out>/dataset.json (pairs, skipped files and why, source hash, licence)
  <out>/source/                        the raw files taken out of the zip
Both .raw files of a pair are identical: uint16 little-endian, row-major, black level included, not rotated.

What to know about the values
  analog_gain      ISO / --base-iso (default 100, the rule isp_pipeline uses). NOT the lowest ISO of the batch:
                   with one photo per camera that would call every high-ISO photo gain 1.
  black / white    LibRaw's levels for the camera. Lossy Sony / Nikon raws are already linearised by LibRaw.
  awb_gains, CCT   the camera's as-shot white balance, and the CCT it implies through LibRaw's daylight (D65)
                   colour matrix: less exact in tungsten light. Estimates, not measured truth.
  ref_isp_rgb8     display-referred camera output (tone curve, denoising, sharpening). There is NO clean raw or
                   linear ground truth in this set, so gt_cam / gt_srgb are not written.
  alignment        the JPEG is registered to the raw at the centre and corners. If in-camera distortion
                   correction moved a corner tile by more than 1 px, it is kept as _ref.jpg only.
  image area       with an aligned JPEG: the area it shows, in both modes. Otherwise, and with --mode inference
                   alone: the whole visible sensor area.
  skipped          files without a 2x2 Bayer mosaic (X-Trans, Foveon, sRAW, linear DNG): no such CFA in the schema.
"""

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dng_to_aiisp as d2a        # noqa: E402  record helpers, colour maths, validation
import extract_bayer as eb        # noqa: E402  embedded JPEG, EXIF of every TIFF-like raw

URL = "https://media.dxo.com/photolab/deepprime/images/deepprime_images.zip"
LICENCE = ("DxO sample raws: property of their owners; download allowed only for a personal assessment of DxO's "
           "software, any other use needs the owners' permission (dxo.com/deepprime-photolab)")
RAW_EXTS = eb.RAW_EXTS | {".crw", ".3fr", ".iiq", ".erf", ".mos", ".mrw", ".x3f", ".rwl", ".fff", ".dcr", ".kdc"}
FLIP_TO_EXIF = {0: 1, 3: 3, 5: 8, 6: 6}              # LibRaw's flip code -> EXIF orientation
SRGB_TO_XYZ = np.linalg.inv(d2a.M_XYZ_TO_SRGB)
MAX_MISALIGN_PX = 1.0                                # mean shift of a 512 x 512 px corner tile


class Skip(ValueError):
    """A file that cannot become a sensorsim capture; the message says why."""


# ---------------------------------------------------------------- source: URL, zip, folder or file
def download(url, dst):
    if dst.exists() and zipfile.is_zipfile(dst):
        print(f"using {dst} (already downloaded)")
        return dst
    print(f"downloading {url}\nNOTE  {LICENCE}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "dxo_deepprime_to_sensorsim/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        if not zipfile.is_zipfile(part):
            raise OSError("the server's answer is not a complete zip file")
    except OSError as ex:
        part.unlink(missing_ok=True)
        sys.exit(f"download failed: {ex}\nDownload the zip in a browser and pass its path instead of the URL.")
    part.replace(dst)
    return dst


def is_raw(name):
    p = PurePosixPath(str(name).replace("\\", "/"))
    return (p.suffix.lower() in RAW_EXTS and not p.name.startswith(".") and "__MACOSX" not in p.parts)


def unzip(path, out):
    """Raw files of the zip -> out/, flat (only the base name is used, so no path can leave the folder)."""
    files, used = [], set()
    with zipfile.ZipFile(path) as z:
        for m in z.infolist():
            if m.is_dir() or not is_raw(m.filename):
                continue
            p = PurePosixPath(m.filename.replace("\\", "/"))
            name, k = p.name, 2
            while name.lower() in used:
                name, k = f"{p.stem}-{k}{p.suffix}", k + 1
            used.add(name.lower())
            dst = out / name
            if not (dst.exists() and dst.stat().st_size == m.file_size):
                out.mkdir(parents=True, exist_ok=True)
                with z.open(m) as s, open(dst, "wb") as f:
                    shutil.copyfileobj(s, f, 1 << 20)
            files.append(dst)
    return sorted(files)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- metadata
def read_tags(path):
    """Flat {tag name: value} of the EXIF the converter needs. {} when the container cannot be parsed."""
    try:
        if path.suffix.lower() == ".cr3":             # ISO-BMFF: CMT1 = IFD0, CMT2 = EXIF, each a small TIFF
            with open(path, "rb") as f:
                head = f.read(1 << 20)
            out = {}
            for box in (b"CMT2", b"CMT1"):
                i = head.find(box)
                if i >= 4:
                    size = int.from_bytes(head[i - 4:i], "big")
                    out.update(eb._tags_from_buffer(head[i + 4:i - 4 + size], {"gainmaps": {}})["ifd0"])
            return out
        t, _ = eb.read_all_tags(path)
    except Exception as ex:
        print(f"  note: EXIF not readable ({type(ex).__name__}: {ex})", file=sys.stderr)
        return {}
    out = {}
    for d in [*t.get("subifds", []), t.get("exif", {}), t.get("ifd0", {})]:       # IFD0 wins
        out.update(d)
    return out


def text(v):
    return " ".join(str(v).split()) if v not in (None, "") else None


def number(v):
    v = v[0] if isinstance(v, (list, tuple)) and v else v
    return float(v) if isinstance(v, (int, float)) and np.isfinite(v) and v > 0 else None


def timestamp(tags):
    s = str(tags.get("DateTimeOriginal") or tags.get("DateTime") or "")
    if len(s) < 19 or not s[:4].isdigit() or s.startswith("0000"):
        return None
    off = str(tags.get("OffsetTimeOriginal") or "")
    return s[:10].replace(":", "-") + "T" + s[11:19] + (off if len(off) == 6 and off[0] in "+-" else "")


def camera_name(tags):
    make, model = text(tags.get("Make")) or "", text(tags.get("Model")) or ""
    if make and not model.lower().startswith(make.split()[0].lower()):
        model = f"{make.split()[0]} {model}"
    return model.strip() or "unknown-camera"


def read_raw(path):
    """Visible-area mosaic exactly as LibRaw decodes it, plus everything the JSONs need."""
    import rawpy
    try:
        r = rawpy.imread(str(path))
    except rawpy.LibRawError as ex:
        raise Skip(f"LibRaw cannot decode it ({type(ex).__name__}: {ex}); try: pip install -U rawpy") from ex
    with r:
        pat = r.raw_pattern
        if r.raw_type != rawpy.RawType.Flat or pat is None or np.shape(pat) != (2, 2):
            raise Skip("no 2x2 Bayer mosaic (X-Trans, Foveon, SuperCCD, sRAW or linear raw)")
        desc = r.color_desc.decode()
        cfa = [[desc[i] for i in row] for row in pat]
        if "".join(sum(cfa, [])) not in ("RGGB", "GRBG", "GBRG", "BGGR"):
            raise Skip(f"colour filter {cfa} is not RGB Bayer")
        sz, o = r.sizes, r.other
        mosaic = np.ascontiguousarray(r.raw_image_visible).astype(np.uint16)
        black = np.asarray(r.black_level_per_channel, float)[np.asarray(pat)]
        crop = None
        if sz.crop_width and sz.crop_height:          # the camera's final image area, in visible coordinates
            crop = (sz.crop_top_margin - sz.top_margin, sz.crop_left_margin - sz.left_margin,
                    sz.crop_height, sz.crop_width)
        d = {"mosaic": mosaic, "cfa": cfa, "black": black, "white": int(r.white_level), "crop": crop,
             "orientation": FLIP_TO_EXIF.get(int(sz.flip), 1), "iso": number(float(o.iso_speed)),
             "exposure_s": number(float(o.shutter_speed)), "f_number": number(round(float(o.aperture), 3)),
             "focal_mm": number(round(float(o.focal_length), 3)), "wb": [float(v) for v in r.camera_whitebalance],
             "cam_xyz": np.asarray(r.rgb_xyz_matrix, float)[:3], "libraw": ".".join(map(str, rawpy.libraw_version))}
    tags = read_tags(path)
    d["tags"] = tags
    d["iso"] = d["iso"] or number(tags.get("ISOSpeedRatings")) or number(tags.get("RecommendedExposureIndex"))
    d["exposure_s"] = number(tags.get("ExposureTime")) or d["exposure_s"]        # EXIF: exact fraction
    if not d["iso"] or not d["exposure_s"]:
        raise Skip("ISO or exposure time missing from the file; a capture record needs both")
    if not d["black"].max() < d["white"]:
        raise Skip(f"black level {d['black'].max():g} is not below white level {d['white']}")
    return d


# ---------------------------------------------------------------- camera JPEG <-> raw registration
def _bin2(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w].astype(np.float32)
    return (a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2]) / 4


def _phase_shift(a, b):
    """(dy, dx, confidence): b[y + dy, x + dx] matches a[y, x]. Confidence = peak over the surface's spread."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.rfft2((a - a.mean()) * win), np.fft.rfft2((b - b.mean()) * win)
    c = fb * np.conj(fa)
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.rfftfreq(a.shape[1])[None]
    low = np.exp(-(fy ** 2 + fx ** 2) / (2 * 0.12 ** 2))               # the finest detail is mostly noise
    s = np.fft.irfft2(c / np.maximum(np.abs(c), 1e-9) * low, s=a.shape)
    iy, ix = np.unravel_index(int(np.argmax(s)), s.shape)

    def sub(m, z, p):
        den = m - 2 * z + p
        return 0.0 if den == 0 else float(np.clip(0.5 * (m - p) / den, -0.5, 0.5))
    ny, nx = s.shape
    dy = iy + sub(s[iy - 1, ix], s[iy, ix], s[(iy + 1) % ny, ix])
    dx = ix + sub(s[iy, ix - 1], s[iy, ix], s[iy, (ix + 1) % nx])
    return dy - ny * (dy > ny / 2), dx - nx * (dx > nx / 2), float(s[iy, ix] / (s.std() + 1e-12))


def register(raw, jpg):
    """Find the window (y, x) of the raw that the full-size JPEG shows, and how far off it is across the frame.
    Returns (window or None, report)."""
    m = raw["mosaic"]
    (h, w), (jh, jw) = m.shape, jpg.shape[:2]
    if jh > h or jw > w or jw < 0.9 * w or jh < 0.9 * h:
        return None, {"aligned_with_raw": False, "note": f"JPEG is {jw}x{jh}, raw is {w}x{h}: not a full-size image "
                                                         "of the same pixels"}
    c = raw["crop"]
    y, x = (c[0], c[1]) if c and (c[2], c[3]) == (jh, jw) else ((h - jh) // 2, (w - jw) // 2)
    y, x = int(np.clip(y, 0, h - jh)), int(np.clip(x, 0, w - jw))
    lum = np.sqrt(np.clip(_bin2(m.astype(np.float32) - float(raw["black"].mean())), 0, None))
    jl = _bin2(jpg @ np.array([0.299, 0.587, 0.114], np.float32))
    n = min(256, min(jl.shape) // 2)
    H, W = jl.shape
    spots = [((H - n) // 2, (W - n) // 2), (0, 0), (0, W - n), (H - n, 0), (H - n, W - n)]

    def measure(y, x):
        """Shifts in full-resolution pixels at the textured spots."""
        # bin from the window's own first pixel, so an odd origin is measured correctly
        L = lum if not (y % 2 or x % 2) else np.sqrt(np.clip(
            _bin2(m[y % 2:, x % 2:].astype(np.float32) - float(raw["black"].mean())), 0, None))
        out = {}
        for k, (sy, sx) in zip(("centre", "top_left", "top_right", "bottom_left", "bottom_right"), spots):
            b = L[y // 2 + sy:y // 2 + sy + n, x // 2 + sx:x // 2 + sx + n]
            a = jl[sy:sy + n, sx:sx + n][:b.shape[0], :b.shape[1]]
            dy, dx, conf = _phase_shift(a, b)
            if conf > 12 and max(abs(dy), abs(dx)) < 40:
                out[k] = (2 * dy, 2 * dx)
        return out

    shifts = measure(y, x)
    for _ in range(3):                              # correct the window by the common (median) shift
        if not shifts:
            break
        dy, dx = np.median(list(shifts.values()), axis=0)
        ny, nx = int(np.clip(y + round(dy), 0, h - jh)), int(np.clip(x + round(dx), 0, w - jw))
        if (ny, nx) == (y, x):
            break
        y, x = ny, nx
        shifts = measure(y, x)
    worst = max((max(abs(a), abs(b)) for a, b in shifts.values()), default=None)
    ok = len(shifts) >= 3 and bool(worst <= MAX_MISALIGN_PX)
    rep = {"aligned_with_raw": ok, "residual_shift_yx_px": {k: [round(float(v), 2) for v in s] for k, s in shifts.items()},
           "worst_shift_px": None if worst is None else round(float(worst), 2)}
    if not ok:
        rep["note"] = ("too little texture to confirm the alignment" if len(shifts) < 3 else
                       f"edges are up to {worst:.1f} px off (in-camera distortion correction or scaling)")
    return ((y, x) if ok else None), rep


def reference_jpeg(path, raw, stem):
    """(JPEG path, pixels in sensor orientation, report) or (None, None, None)."""
    from PIL import Image
    info = eb.extract_jpeg(path, stem)
    if not info:
        return None, None, None
    jpg = Path(f"{stem}.jpg")
    with Image.open(jpg) as im:
        tagged = im.getexif().get(274)
    # An embedded preview without its own orientation tag is stored the way the sensor read it.
    img, geo = d2a.jpeg_to_sensor(jpg, raw["orientation"] if tagged else 1)
    return jpg, img, {"file": jpg.name, "source": "JPEG embedded in the raw file",
                      "jpeg_exif_orientation": geo["jpeg_exif_orientation"] if tagged else None,
                      "stored_wh": geo["stored_wh"]}


# ---------------------------------------------------------------- JSON
def build_record(path, raw, window, name, base_iso):
    """Capture record (inference). Only what the camera knows at capture time."""
    y, x, h, w = window
    H, W = raw["mosaic"].shape
    cfa = np.roll(np.array(raw["cfa"]), (-y % 2, -x % 2), (0, 1))
    bits = max(raw["white"], int(raw["mosaic"].max())).bit_length()
    t = raw["tags"]
    rec = {
        "schema": d2a.RECORD_SCHEMA, "schema_version": d2a.RECORD_VERSION, "record_type": "inference",
        "raw": {"file": name + ".raw", "width": w, "height": h, "frames": 1, "dtype": "uint16",
                "byte_order": "little", "header_bytes": 0, "cfa": "".join(cfa.ravel())},
        "sensor": {"model": d2a._safe(f"{camera_name(t)}_{W}x{H}"), "array_size": [W, H]},
        "readout": {"window_origin": [x, y], "binning": 1, "mirror": False, "flip": False},
        "mode": {"hdr": "none", "output": "linear", "bits": bits, "adc_bits": bits, "linear_bits": None,
                 "black_level": float(raw["black"].mean()), "black_domain": "code",
                 "white_level": float(raw["white"]), "compand_knees": None},
        "exposure": {"time_s": raw["exposure_s"], "analog_gain": raw["iso"] / base_iso, "digital_gain": 1.0},
        "extensions": {"camera_raw": {
            "source_file": path.name, "make": text(t.get("Make")), "model": text(t.get("Model")),
            "lens_model": text(t.get("LensModel")), "f_number": raw["f_number"], "focal_length_mm": raw["focal_mm"],
            "iso": raw["iso"], "base_iso": base_iso,
            "analog_gain_note": "ISO / base ISO; at very high ISO part of it may be digital gain in the camera",
            "orientation_exif": raw["orientation"],
            "black_level_2x2": np.roll(raw["black"], (-y % 2, -x % 2), (0, 1)).tolist(),
            "decoder": f"LibRaw {raw['libraw']}"}},
    }
    ts = timestamp(t)
    if ts:
        rec["conditions"] = {"timestamp": ts}
    return rec


def build_training(rec, raw, ref):
    """Flat sensorsim sidecar: record.to_meta keys + the camera's estimates + the record itself."""
    rec = json.loads(json.dumps({**rec, "record_type": "training"}))
    ext = rec["extensions"]["camera_raw"]
    meta = d2a.to_meta(rec)
    over = raw["mosaic"] >= raw["white"]
    meta.update({
        "black_level_2x2": ext["black_level_2x2"], "saturation_dn": float(raw["white"] - raw["black"].max()),
        "clipped_fraction": float(over.mean()), "iso": raw["iso"], "f_number": raw["f_number"],
        "focal_length_mm": raw["focal_mm"], "orientation": raw["orientation"]})
    truth = {}
    g = np.array(raw["wb"][:3])
    if np.all(np.isfinite(g)) and np.all(g > 0):
        g = g / g[1]
        meta["awb_gains"] = dict(zip("RGB", g.tolist()))
        meta["awb_white_raw"] = dict(zip("RGB", (1 / g).tolist()))
        truth["awb_gains"] = truth["awb_white_raw"] = "camera's as-shot white balance"
        M = raw["cam_xyz"]                           # XYZ -> camera RGB, D65
        if np.linalg.matrix_rank(M) == 3:
            cam = M @ SRGB_TO_XYZ                    # linear sRGB -> camera; rows sum to 1 = white stays white
            meta["ccm_cam_to_srgb"] = np.linalg.inv(cam / cam.sum(1, keepdims=True)).tolist()
            truth["ccm_cam_to_srgb"] = ("LibRaw's D65 colour matrix; applies to white-balanced camera RGB. Not the "
                                        "camera's own colour rendering")
            xy, cct, _ = d2a.white_point(1 / g, M, None, None, None)
            if 1500 <= cct <= 25000 and np.all(xy > 0):
                meta["illuminant_xy"], meta["illuminant_cct"] = [float(v) for v in xy], float(cct)
                meta["illuminant_cct_source"] = "camera estimate"
                truth["illuminant_xy"] = truth["illuminant_cct"] = (
                    "derived: as-shot white balance through the D65 colour matrix, CCT by McCamy")
    if ref:
        meta["reference_output"] = ref
        truth["ref_isp_rgb8"] = "camera JPEG, display-referred sRGB or Adobe RGB - not linear, not scene truth"
    meta["truth_source"] = truth
    meta["source_dataset"] = {"name": "DxO DeepPRIME sample raws", "url": URL, "licence": LICENCE,
                              "file": ext["source_file"], "file_sha256": raw["sha256"]}
    meta["format"] = {
        "raw": "uint16 little-endian, headless, row-major, codes incl. black level, sensor orientation",
        "ref_isp_rgb8": "camera JPEG as (3, h, w) uint8 in sensor orientation, same pixels as the raw"}
    meta["capture_record"] = rec
    return meta


# ---------------------------------------------------------------- one file
def convert(path, out, modes, base_iso, tag=""):
    raw = read_raw(path)
    raw["sha256"] = sha256(path)
    H, W = raw["mosaic"].shape
    name = (f"{d2a._safe(path.stem)}{tag}_t{d2a._fmt_time(raw['exposure_s'])}_g{raw['iso'] / base_iso:.2f}")
    window, ref, img = (0, 0, H, W), None, None
    if "training" in modes:
        (out / "training").mkdir(parents=True, exist_ok=True)
        jpg, img, ref = reference_jpeg(path, raw, str(out / "training" / f"{name}_ref"))
        if ref:
            at, rep = register(raw, img)
            ref.update(rep)
            if at:                                  # both modes use the area the JPEG shows, from an even
                oy, ox = at[0] % 2, at[1] % 2       # row / column: the sidecar's sensor-origin CFA is then also
                h, w = (v // 2 * 2 for v in (img.shape[0] - oy, img.shape[1] - ox))    # the file's CFA
                img = img[oy:oy + h, ox:ox + w]
                window = (at[0] + oy, at[1] + ox, h, w)
                ref["jpeg_crop_yxhw"] = [oy, ox, h, w]
            ref["in_gt_npz"] = at is not None
    y, x, h, w = window
    rec = build_record(path, raw, window, name, base_iso)
    errs = d2a.validate_record(rec)
    if errs:
        raise ValueError("capture record does not validate: " + "; ".join(errs))
    codes = raw["mosaic"][y:y + h, x:x + w].astype("<u2")
    for mode in modes:
        d = out / mode
        d.mkdir(parents=True, exist_ok=True)
        codes.tofile(d / (name + ".raw"))
        meta = rec if mode == "inference" else build_training(rec, raw, ref)
        (d / (name + ".json")).write_text(json.dumps(meta, indent=1, default=d2a._json_default))
    if "training" in modes:
        npz = out / "training" / (name + "_gt.npz")
        npz.unlink(missing_ok=True)
        if ref and ref["in_gt_npz"]:
            np.savez_compressed(npz, ref_isp_rgb8=img.transpose(2, 0, 1))
        state = ("none" if not ref else "aligned" if ref["in_gt_npz"] else f"file only ({ref['note']})")
    print(f"  -> {name}  {w}x{h} {rec['raw']['cfa']}  {rec['sensor']['model']}  black={rec['mode']['black_level']:g} "
          f"white={raw['white']}  ISO {raw['iso']:g}" + (f"  JPEG: {state}" if "training" in modes else ""))
    return {"name": name, "source_file": path.name, "sensor_model": rec["sensor"]["model"], "iso": raw["iso"],
            **{m: f"{m}/{name}.json" for m in modes},
            **({"reference_aligned": bool(ref and ref["in_gt_npz"])} if "training" in modes else {})}


# ---------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description="DxO DeepPRIME sample raws -> sensorsim training / inference captures")
    ap.add_argument("source", nargs="?", default=URL, help="zip, folder, raw file or URL (default: DxO's zip)")
    ap.add_argument("--out-dir", type=Path, default=Path("data/dxo_deepprime"))
    ap.add_argument("--mode", choices=("both", "training", "inference"), default="both")
    ap.add_argument("--base-iso", type=float, default=100.0, help="ISO of analog gain 1 (default 100)")
    ap.add_argument("--sensorsim", help="path to efficient-isp/sensorsim, to validate with sensim.record")
    ap.add_argument("--list", action="store_true", help="unpack and show which raw files convert; no captures written")
    a = ap.parse_args()
    if a.base_iso <= 0:
        ap.error("--base-iso must be positive")

    src, zip_hash = a.source, None
    if str(src).lower().startswith(("http://", "https://")):
        src = download(src, a.out_dir / "deepprime_images.zip")
    src = Path(src)
    if src.is_dir():
        files = sorted(p for p in src.rglob("*") if p.is_file() and is_raw(p.relative_to(src).as_posix()))
    elif zipfile.is_zipfile(src) if src.is_file() else False:
        zip_hash = sha256(src)
        files = unzip(src, a.out_dir / "source")
    elif src.is_file():
        files = [src]
    else:
        sys.exit(f"{src}: not found")
    if not files:
        sys.exit(f"no raw files in {src}")

    if a.list:
        for p in files:
            try:
                r = read_raw(p)
                print(f"ok    {p.name}: {camera_name(r['tags'])}, ISO {r['iso']:g}, {d2a._fmt_time(r['exposure_s'])}, "
                      f"{r['mosaic'].shape[1]}x{r['mosaic'].shape[0]} {''.join(sum(r['cfa'], []))}")
            except Skip as ex:
                print(f"skip  {p.name}: {ex}")
        return

    sr = d2a.load_sensorsim(a.sensorsim)
    print(f"records validated with {'sensim.record (sensorsim)' if sr else 'built-in checks (sensorsim not found)'}")
    modes = ("training", "inference") if a.mode == "both" else (a.mode,)
    stems = [d2a._safe(p.stem).lower() for p in files]
    done, skipped, failed = [], [], []
    for i, p in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {p.name}")
        twin = stems.count(stems[i - 1]) > 1          # same stem, other extension or folder
        try:
            done.append(convert(p, a.out_dir, modes, a.base_iso, f"-{i}" if twin else ""))
        except Skip as ex:
            skipped.append({"file": p.name, "reason": str(ex)})
            print(f"  skipped: {ex}")
        except Exception as ex:                      # keep going; reported at the end and in dataset.json
            failed.append({"file": p.name, "error": f"{type(ex).__name__}: {ex}"})
            print(f"  ERROR {type(ex).__name__}: {ex}", file=sys.stderr)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    for m in modes:
        if done:
            keys = ("name",) if m == "inference" else ("name", "source_file", "iso", "reference_aligned")
            (a.out_dir / m / "manifest.jsonl").write_text("".join(
                json.dumps({k: e[k] for k in keys}) + "\n" for e in done))
    (a.out_dir / "dataset.json").write_text(json.dumps(
        {"source": str(a.source), "source_sha256": zip_hash, "licence": LICENCE, "base_iso": a.base_iso,
         "captures": done, "skipped": skipped, "failed": failed}, indent=1))
    print(f"done: {len(done)} converted, {len(skipped)} skipped, {len(failed)} failed -> {a.out_dir}")
    sys.exit(1 if failed or not done else 0)


if __name__ == "__main__":
    main()
