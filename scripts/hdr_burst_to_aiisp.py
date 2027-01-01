#!/usr/bin/env python3
"""
hdr_burst_to_aiisp.py - Merge a bracketed burst of Open Camera DNG captures (Galaxy S24, Android
Camera2 DngCreator) into ONE companded HDR Bayer raw image plus a sensorsim-compatible JSON.

Needs dng_to_aiisp.py in the same folder: its DNG reader, metadata parser, record builder and
validator are reused, so the output matches the rest of the AI-ISP pipeline.

  python hdr_burst_to_aiisp.py --info IMG_1.dng IMG_2.dng IMG_3.dng
  python hdr_burst_to_aiisp.py IMG_1.dng IMG_2.dng IMG_3.dng --out-dir data/s24/hdr --name hdr_0001
  python hdr_burst_to_aiisp.py DCIM/OpenCamera/burst_folder --out-dir data/s24/hdr

  python hdr_burst_to_aiisp.py --mode training IMG_1.dng IMG_2.dng IMG_3.dng --out-dir data/s24/hdr

--mode training writes the full training JSON (record_type "training"): everything below, plus the scene
light (--cct, or "Test conditions.txt" next to the DNGs, else the phone's estimate), white balance, colour
matrix, noise, lens shading, distortion, every readable DNG/EXIF tag except GPS, per-frame phone estimates,
and Open Camera's HDR JPEG as target (<name>_ref.jpg, <name>_gt.npz) when one is found or given.

Outputs (in --out-dir):
  <name>.raw   headerless uint16 little-endian Bayer codes, row-major, companded (codes incl. black)
  <name>.json  flat sensorsim keys (record.to_meta) + capture_record (schema efficient-isp/raw-capture
               v1.0) + the decompand.py block (so `decompand.py --meta <name>.json` works directly)
               + hdr_burst block (per-frame exposure/ISO/SHA-256, merge parameters, knee table,
               artifact_check result)
  <name>_thumb.jpg  2 x 2 contact sheet to check the merge (needs Pillow; skipped without it):
               longest frame alone | HDR merge (tone-mapped), both without white balance | which frame each area uses |
               ghost check (red where frames disagree after exposure scaling)

Artifact check: block means of every frame that is unclipped there and used by the merge are scaled to reference units and compared with the merged block. Differences
above --ghost-threshold plus noise (4 sigma) and black-level error are flagged. Verdict "clean" needs at most 0.5% of the
compared blocks flagged AND a frame rejected in at most 5% of the image. Areas where deghosting dropped
a frame are yellow in the thumbnail.

Method
  1. Metadata per frame: ExposureTime t_i, ISO_i, black level 2x2, white level, CFA, sensor model.
  2. Relative exposure E_i = t_i * ISO_i. Reference = longest exposure (cleanest shadows).
  3. Radiance in reference units:  u_i = (code - black) / (white - black)   (per frame, 0..1)
                                   x_i = u_i * E_ref / E_i                 (x = 1 at ref white)
  4. Alignment (skip with --no-align): frames are registered in a chain toward the anchor frame (the
     one with the most well-exposed pixels). Phase correlation on a 2x2-binned log image gives the
     whole-pixel shift, least squares on the pixels both frames expose well refines it. A shift is
     applied only if it is at least MIN_SHIFT px and lowers the residual against its neighbour; each
     frame is then resampled without blur (windowed sinc, green carries the detail; bilinear
     only next to clipped pixels). Translation only. Samples interpolated from a clipped
     or outside pixel get no weight.
     A frame that shows another picture (the phone was already moved away) is left out; if only one is left, nothing
     is merged and the exit code is 3.
  5. Deghosting (skip with --no-deghost): block MEANS over all pixels are compared with the block's
     reference (the anchor where it is unclipped, else the nearest unclipped exposure). A frame that
     differs by more than --ghost-threshold plus the expected noise (4 sigma) and black-level error is
     dropped there (grown by one block, feathered). Moving content and light flicker both cause this.
     Where the anchor is clipped and the shorter frames are clearly darker than its clipped value, something bright was
     there only while the anchor was exposed (fireworks): the anchor is used alone, its clipped colours made neutral.
  6. Weighted merge: w_i = 1 / var(x_i), var(u) = S u + O from the DNG NoiseProfile (scaled from ISO if
     absent). The signal in the weight is a local mean, not the pixel's own noisy value, so noise does
     not bias the result, and below-black samples are kept, so blacks are not lifted. Weights fade out as
     the local mean nears clipping; clipped samples get none. All four pixels of a Bayer quad share one
     weight, and a colour that clips in the 3 x 3 quads around counts for all, so moving glints do not
     turn into coloured dots. Where nothing is usable the brightest sample is kept (a clipped sample is a
     lower bound). HDR ceiling = E_ref / E_shortest.
  7. Compand into the reference frame's DN units, pedestal included (efficient-isp convention):
         P = black * 2^(bits - adc_bits)        pedestal of a companded frame scales with its depth
         L = P + x * (white - black)            black added BEFORE companding -> black_domain "lin"
     Codes up to the reference white (P + white - black) are identity, codes above it hold the HDR
     range compressed linearly into [.., 2^bits - 1]. Knee table: (code, linear) pairs with the
     pedestal included, as isp_decomp's SensorSpec and decompand.py read them. Decompanding is
     then  linear = D(code) - P  (efficient-isp: black_domain "lin"; decompand.py: its default).

Limitations: alignment is a single global translation (no rotation, no parallax), deghosted areas
keep the noise of the one frame they come from, and there is no per-frame lens-shading / noise
correction. The output is one exposure's worth of DN with an extended,
companded highlight range; exposure.time_s is the reference (longest) frame's exposure.
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dng_to_aiisp as d2a  # noqa: E402  same folder: DNG reader, metadata, record, validation

HDR_METHOD = ("inverse-variance merge of relative radiance (x = u * E_ref / E_i, var(u) = S * u + O, signal from "
              "a local mean, one weight per Bayer quad); reference = longest exposure; quads next to saturated "
              "samples excluded, below-black samples kept")

# Functions this script takes from dng_to_aiisp.py. Older copies of that file lack some of them.
TOOL_VERSION = 4                    # 2: frames of another scene are left out; no dark holes in moving lights. 3: shifted frames stay sharp
                                    # 4: no dark holes in lamps; dark short exposures are aligned by their lamps
NOT_MERGED = 3                      # exit code: the exposures do not show the same picture

REQUIRED_FROM_D2A = ("extract", "scan", "build_record", "to_meta", "expand", "_first", "_lookup",
                     "find_condition", "label_light")
_SR = None                                   # sensim.record module, when importable


def check_dng_to_aiisp():
    missing = [n for n in REQUIRED_FROM_D2A if not hasattr(d2a, n)]
    if missing:
        sys.exit("dng_to_aiisp.py next to this script is older than it needs (missing: "
                 + ", ".join(missing) + "). Copy the current dng_to_aiisp.py from the project.")


def load_sensorsim(path=None):
    """Find sensorsim (--sensorsim or $SENSORSIM_PATH) and import sim.record; None if not found."""
    global _SR
    import os
    for p in ([path] if path else []) + [os.environ.get("SENSORSIM_PATH")]:
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    try:
        from sensim import record as sr
        _SR = sr
    except Exception:
        _SR = None
    return _SR


def validate(rec):
    """sensim.record.validate when available, otherwise the same built-in checks as dng_to_aiisp."""
    if _SR is not None:
        return _SR.validate(rec)
    errs = [f"record.{k}: required" for k in ("schema", "schema_version", "raw", "sensor", "readout",
                                             "mode", "exposure") if k not in rec]
    m = rec.get("mode", {})
    if m and not (m["black_level"] < m["white_level"] <= 2 ** m["bits"] - 1):
        errs.append("record.mode: need black_level < white_level <= 2^bits - 1")
    return errs


def json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def black_map(b2, h, w):
    """Per-pixel black level from the 2x2 CFA pattern (origin = top-left of the crop)."""
    b2 = np.asarray(b2, np.float32)
    return np.tile(b2, (h // 2 + 1, w // 2 + 1))[:h, :w]


def load_frame(path, crop="active"):
    mosaic, info = d2a.extract(path, crop)
    sc = d2a.scan(path)
    if not sc["exposure_s"] or not sc["iso"]:
        raise ValueError(f"{path.name}: ExposureTime or ISO missing, cannot weight the HDR merge")
    h, w = mosaic.shape
    return {
        "path": path,
        "info": info,
        "scan": sc,
        "mosaic": mosaic.astype(np.float32),
        "black": black_map(info["black_2x2"], h, w),
        "white": float(info["white"]),
        "t": float(sc["exposure_s"]),
        "iso": float(sc["iso"]),
        "E": float(sc["exposure_s"]) * float(sc["iso"]),
        "noise": noise_model(info, float(sc["iso"])),
    }


def noise_model(info, iso):
    """(S, O) of var(u) = S * u + O, u in 0..1: DNG NoiseProfile (mean over planes), else scaled from ISO."""
    npf = d2a._lookup(info["tiff"], info["raw_ifd"], 51041)
    if npf and len(npf) >= 2 and all(v is not None and np.isfinite(v) for v in npf):
        S, O = float(np.mean(npf[0::2])), float(np.mean(npf[1::2]))
        if S > 0 and O > 0:
            return S, O
    # Galaxy S24 values at ISO 1575, scaled; floor = about 1.5 DN of read noise at 10 bits
    return 1.5e-6 * iso, max(1.1e-11 * iso ** 2, 2e-6)


def check_group(frames):
    ref = frames[0]
    for f in frames[1:]:
        if f["mosaic"].shape != ref["mosaic"].shape:
            raise ValueError(f"{f['path'].name}: size {f['mosaic'].shape} differs from {ref['path'].name}")
        if f["info"]["cfa"] != ref["info"]["cfa"]:
            raise ValueError(f"{f['path'].name}: CFA pattern differs from {ref['path'].name}")
        if f["scan"]["sensor_model"] != ref["scan"]["sensor_model"]:
            raise ValueError(f"{f['path'].name}: sensor model {f['scan']['sensor_model']} differs from "
                             f"{ref['scan']['sensor_model']}; they are not one burst")
        if tuple(f["info"]["crop_yxhw"]) != tuple(ref["info"]["crop_yxhw"]):
            raise ValueError(f"{f['path'].name}: crop window differs from {ref['path'].name}")


GHOST_LO = 0.05                     # a frame counts as well exposed above 5% of its range


def _u(f):
    span = np.maximum(f["white"] - f["black"], 1.0).astype(np.float32)
    return np.clip((f["mosaic"] - f["black"]) / span, 0.0, 1.0)


def _u_signed(f):
    """Like _u, but below-black noise stays negative (clipping it would lift the blacks)."""
    return (f["mosaic"] - f["black"]) / np.maximum(f["white"] - f["black"], 1.0).astype(np.float32)


def _local_mean(u, r=2):
    """(2r+1)^2 box mean of same-colour neighbours."""
    out = np.empty_like(u)
    n = 2 * r + 1
    for y0 in (0, 1):
        for x0 in (0, 1):
            c = np.pad(u[y0::2, x0::2], r, mode="edge").astype(np.float64)
            c = np.pad(c.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            out[y0::2, x0::2] = (c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / (n * n)
    return out


def _well(u, f, sat_frac):
    """Well-exposed and covered (inside the frame after alignment)."""
    return (u > GHOST_LO) & (u < sat_frac) & f.get("cover", True)


def pick_anchor(frames, sat_frac):
    """Frame with the most well-exposed pixels: the geometry and deghosting reference."""
    counts = [int(_well(_u(f), f, sat_frac)[::4, ::4].sum()) for f in frames]
    if max(counts) < 0.01 * frames[0]["mosaic"][::4, ::4].size:      # a very dark picture: a few lights must not decide
        return int(np.argmax([f["E"] for f in frames]))
    return int(np.argmax(counts))


MIN_SHIFT = 0.25                    # px; smaller shifts are within the estimate's error, so not resampled


def _proxy(f, e_ref, lo, hi):
    """2x2-binned, 3x3-smoothed log radiance (reference units) clipped to [lo, hi], and the in-range mask."""
    u = _u(f)
    h, w = u.shape[0] // 2 * 2, u.shape[1] // 2 * 2
    b = u[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    x = _box3(b) * np.float32(e_ref / f["E"])
    return np.log(np.clip(x, lo, hi)).astype(np.float32), (x > lo) & (x < hi)


def _sample(p, m, dy, dx):
    v, cov = _shift_bilinear(p, dy, dx)
    return v, cov & (_shift_bilinear(m.astype(np.float32), dy, dx)[0] > 0.999)


def _residual(a, ma, b, mb, dy, dx):
    v, m = _sample(b, mb, dy, dx)
    m &= ma
    n = int(m.sum())
    return (float(np.mean((v[m] - a[m]) ** 2)) if n else np.inf), n


def estimate_shift(f, anchor, e_ref, sat_frac, max_frac=0.1):
    """Shift (dy, dx) in pixels such that f[y + dy, x + dx] ~ anchor[y, x]; plus the share of the squared
    difference the shift explains, and a note."""
    k = [e_ref / g["E"] for g in (f, anchor)]
    lo, hi = GHOST_LO * max(k), sat_frac * min(k)
    if not hi > lo * 1.5:
        return (0.0, 0.0), 0.0, "no common exposure range"
    (a, ma), (b, mb) = _proxy(anchor, e_ref, lo, hi), _proxy(f, e_ref, lo, hi)
    need = 0.01 * a.size
    if (ma & mb).sum() < need:
        return (0.0, 0.0), 0.0, "too little of the frame is well exposed in both: not aligned"
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    fa, fb = np.fft.rfft2((a - a.mean()) * win), np.fft.rfft2((b - b.mean()) * win)
    cross = fb * np.conj(fa)
    r = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-12), s=a.shape)
    ny, nx = r.shape
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    cy, cx = float(iy - ny if iy > ny // 2 else iy), float(ix - nx if ix > nx // 2 else ix)
    r0, n0 = _residual(a, ma, b, mb, 0.0, 0.0)
    best = (r0, 0.0, 0.0)
    if abs(cy) <= max_frac * ny and abs(cx) <= max_frac * nx:
        rc, nc = _residual(a, ma, b, mb, cy, cx)
        if nc >= need and rc < best[0]:
            best = (rc, cy, cx)
    gy, gx = np.gradient(a)
    _, dy, dx = best
    for _ in range(8):                                   # Gauss-Newton on the pixels valid in both
        v, m = _sample(b, mb, dy, dx)
        m &= ma
        if m.sum() < need:
            break
        y, x, e = gy[m], gx[m], (v - a)[m]
        A = np.array([[y @ y, y @ x], [y @ x, x @ x]], np.float64)
        if np.linalg.det(A) <= 1e-6 * np.trace(A) ** 2:  # no texture in one direction
            break
        sy, sx = np.clip(np.linalg.solve(A, [y @ e, x @ e]), -1, 1)
        dy, dx = dy - sy, dx - sx
        rr, n = _residual(a, ma, b, mb, dy, dx)
        if n >= need and rr < best[0]:
            best = (rr, float(dy), float(dx))
        if abs(sy) + abs(sx) < 0.01:
            break
    gain = 1.0 - best[0] / r0 if r0 > 0 else 0.0
    dy, dx = 2.0 * best[1], 2.0 * best[2]
    if max(abs(dy), abs(dx)) < MIN_SHIFT:
        return (0.0, 0.0), gain, "ok"
    if gain < 0.10:
        return (0.0, 0.0), gain, f"shift {dy:.1f},{dx:.1f} px rejected (does not improve the match)"
    return (dy, dx), gain, "ok"


LIGHTS = 200                        # 2x2 quads brighter than the noise that the short frame must show, in both frames


def shift_by_lights(f, target, e_ref, sat_frac, max_frac=0.03):
    """Like estimate_shift(), for a frame that is too dark for it: at night a short exposure shows little more than the lamps, and
    those are burnt out in the longer frame. Cut off at the longer frame's white, both show the same picture: as bright as the longer
    one in the lamps, and noise below `lo` counts as dark. Left unaligned, the dark background of the short frame was cut into the lamps."""
    k = e_ref / f["E"], e_ref / target["E"]
    hi = sat_frac * min(k)
    lo = max(q * (6.0 * np.sqrt(x["noise"][1]) / 6.0 + BLACK_ERR_DN / float(x["white"] - np.mean(x["black"]))) for q, x in zip(k, (f, target)))
    lo = max(lo, 0.02 * hi)
    if not hi > 4.0 * lo:
        return (0.0, 0.0), 0.0, "no common exposure range"
    v = []
    for q, x in zip(k, (f, target)):
        u = np.minimum(_u_signed(x) * np.float32(q), np.float32(hi))
        u = np.where(x.get("inside", True), u, 0.0)
        h, w = u.shape[0] // 2 * 2, u.shape[1] // 2 * 2
        v.append(np.log(np.clip(_box3(u[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))), lo, hi) / lo).astype(np.float32))
    b, a = v
    if min((a > 1.0).sum(), (b > 1.0).sum()) < LIGHTS:
        return (0.0, 0.0), 0.0, "too dark to align"
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    fa, fb = np.fft.rfft2((a - a.mean()) * win), np.fft.rfft2((b - b.mean()) * win)
    r = np.fft.irfft2(fb * np.conj(fa), s=a.shape)               # plain correlation: the dark parts are empty, no whitening
    ny, nx = r.shape
    far = np.ones(r.shape, bool)
    my, mx = int(max_frac * ny), int(max_frac * nx)
    far[np.ix_(np.r_[0:my + 1, ny - my:ny], np.r_[0:mx + 1, nx - mx:nx])] = False
    iy, ix = np.unravel_index(int(np.argmax(np.where(far, -np.inf, r))), r.shape)
    dy, dx = float(iy - ny if iy > ny // 2 else iy), float(ix - nx if ix > nx // 2 else ix)

    def miss(dy, dx):
        s, c = _shift_bilinear(b, dy, dx)
        m = c & ((a > 0.3) | (s > 0.3))
        return (float(np.mean((s[m] - a[m]) ** 2)) if m.any() else np.inf), s, m
    r0 = miss(0.0, 0.0)[0]
    best = (miss(dy, dx)[0], dy, dx)
    gy, gx = np.gradient(a)
    for _ in range(10):
        _, s, m = miss(dy, dx)
        y, x, e = gy[m], gx[m], (s - a)[m]
        A = np.array([[y @ y, y @ x], [y @ x, x @ x]], np.float64)
        if np.linalg.det(A) <= 1e-6 * np.trace(A) ** 2:
            break
        sy, sx = np.clip(np.linalg.solve(A, [y @ e, x @ e]), -1, 1)
        dy, dx = dy - sy, dx - sx
        c = miss(dy, dx)[0]
        if c < best[0]:
            best = (c, float(dy), float(dx))
        if abs(sy) + abs(sx) < 0.01:
            break
    gain = 1.0 - best[0] / r0 if 0 < r0 < np.inf else 0.0
    dy, dx = 2.0 * best[1], 2.0 * best[2]
    if max(abs(dy), abs(dx)) < MIN_SHIFT:
        return (0.0, 0.0), gain, "ok"
    if gain < 0.4:                                               # lights that moved (fireworks, cars) explain less
        return (0.0, 0.0), gain, f"shift {dy:.1f},{dx:.1f} px by the lights rejected (does not improve the match)"
    return (dy, dx), gain, "ok"


def _shift(a, dy, dx, fill):
    """out[y, x] = a[y + dy, x + dx] for integer dy, dx; outside -> fill."""
    out = np.full_like(a, fill)
    h, w = a.shape
    if abs(dy) >= h or abs(dx) >= w:
        return out
    ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    out[yd, xd] = a[ys, xs]
    return out


def _shift_bilinear(p, dy, dx):
    """out[y, x] = p[y + dy, x + dx] (fractional); returns (values, covered mask)."""
    iy, ix = int(np.floor(dy)), int(np.floor(dx))
    fy, fx = np.float32(dy - iy), np.float32(dx - ix)
    out = np.zeros_like(p)
    cov = np.ones(p.shape, bool)
    ones = np.ones(p.shape, bool)
    for oy, wy in ((0, 1 - fy), (1, fy)):
        for ox, wx in ((0, 1 - fx), (1, fx)):
            wgt = wy * wx
            if wgt <= 1e-6:
                continue
            out += wgt * _shift(p, iy + oy, ix + ox, np.float32(0))
            cov &= _shift(ones, iy + oy, ix + ox, False)
    return out, cov


def _shift_sinc(p, dy, dx, a=4):
    """out[y, x] = p[y + dy, x + dx] with a windowed sinc (Lanczos, 2a taps): no blur, unlike bilinear. Edges repeat."""
    for axis, d in ((0, dy), (1, dx)):
        i = int(np.floor(d))
        t = np.arange(-a + 1, a + 1) - (d - i)
        k = np.sinc(t) * np.sinc(t / a)
        if d == i:
            k = (t == 0).astype(float)
        k /= k.sum()
        n, out = p.shape[axis], np.zeros_like(p)
        for j, w in enumerate(k):
            if abs(w) > 1e-7:
                out += np.float32(w) * np.take(p, np.clip(np.arange(n) + i - a + 1 + j, 0, n - 1), axis)
        p = out
    return p


def _box(m, r):
    """(2r + 1)^2 mean, edges repeat."""
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(m, pad, mode="edge"), axis=axis, dtype=np.float64)
        n = m.shape[axis]
        m = ((np.take(c, np.arange(2 * r + 1, n + 2 * r + 1), axis) - np.take(c, np.arange(n), axis)) / (2 * r + 1)).astype(np.float32)
    return m


def _green_everywhere(z, at):
    """Green at every pixel (Hamilton-Adams: along the direction that changes less). z: mosaic in white-balanced units, at: green sites."""
    q = np.pad(z, 2, mode="reflect")
    h, w = z.shape
    s = lambda y, x: q[2 + y:2 + y + h, 2 + x:2 + x + w]
    est, chg = [], []
    for y, x in ((0, 1), (1, 0)):
        a, b, c = s(-y, -x), s(y, x), 2 * z - s(-2 * y, -2 * x) - s(2 * y, 2 * x)
        est.append((a + b) / 2 + c / 4)
        chg.append(_box(np.abs(a - b) + np.abs(c), 1) ** 2 + np.float32(1e-9))
    return np.where(at, z, (chg[1] * est[0] + chg[0] * est[1]) / (chg[0] + chg[1]))


def _shift_sharp(f, dy, dx):
    """The frame's mosaic shifted by (dy, dx) without losing detail. The pixels of one colour are 2 px apart, too far for a good
    interpolation on their own, so green is filled in first and carries the detail; red and blue follow as differences to it, half and
    half with their own interpolation (least false colour)."""
    h, w = f["mosaic"].shape
    cfa = [str(c)[0].upper() for row in f["info"]["cfa"] for c in row]
    site = [(0, 0), (0, 1), (1, 0), (1, 1)]
    z = f["mosaic"] - f["black"]
    n = neutral_of(f["info"])
    if n is None:
        mean = {c: np.mean([z[y::2, x::2].mean() for (y, x), v in zip(site, cfa) if v == c]) for c in "RGB"}
        n = np.maximum(np.array([mean[c] for c in "RGB"], np.float32) / max(mean["G"], 1e-3), 0.05)
    gain = np.tile(np.array([n["RGB".index(c)] for c in cfa], np.float32).reshape(2, 2), (h // 2 + 1, w // 2 + 1))[:h, :w]
    at = np.tile(np.array([c == "G" for c in cfa]).reshape(2, 2), (h // 2 + 1, w // 2 + 1))[:h, :w]
    z = z / gain
    g = _green_everywhere(z, at)
    out = _shift_sinc(g, dy, dx)
    for (y, x), c in zip(site, cfa):
        if c != "G":
            own = _shift_sinc(np.ascontiguousarray(z[y::2, x::2]), dy / 2.0, dx / 2.0)
            dif = _shift_sinc(np.ascontiguousarray((z - g)[y::2, x::2]), dy / 2.0, dx / 2.0)
            out[y::2, x::2] = 0.5 * (own + out[y::2, x::2] + dif)
    return out * gain + f["black"]


def shift_frame(f, dy, dx, sat_frac):
    """The frame moved by (dy, dx) pixels; keeps the Bayer phase for any shift. "inside": the sample exists; "cover": it also has
    no clipped pixel next to it. Detail is kept (_shift_sharp); close to clipped pixels plain bilinear per colour plane, a sinc
    rings there."""
    m = f["mosaic"]
    clipped = (_u(f) >= sat_frac).astype(np.float32)
    clip = np.zeros(m.shape, bool)
    out = np.zeros_like(m)
    cov = np.zeros(m.shape, bool)
    for y0 in (0, 1):
        for x0 in (0, 1):
            v, c = _shift_bilinear(np.ascontiguousarray(m[y0::2, x0::2]), dy / 2.0, dx / 2.0)
            out[y0::2, x0::2] = v
            cov[y0::2, x0::2] = c
            clip[y0::2, x0::2] = _shift_bilinear(np.ascontiguousarray(clipped[y0::2, x0::2]),
                                                 dy / 2.0, dx / 2.0)[0] > 1e-3
    near = _box(clipped, 10) > 1e-6
    near = _shift(near, int(round(dy)), int(round(dx)), True)
    if not near.all():
        out = np.where(near, out, _shift_sharp(f, dy, dx)).astype(np.float32)
    f["mosaic"] = out
    f["inside"] = cov
    f["cover"] = cov & ~clip


def align(frames, anchor_idx, e_ref, sat_frac):
    """Chain registration toward the anchor (frames sorted by exposure): each frame to its aligned
    neighbour on the anchor side. Shifts are reported relative to the anchor."""
    report = {anchor_idx: {"file": frames[anchor_idx]["path"].name, "shift_yx_px": [0.0, 0.0], "anchor": True}}
    order = list(range(anchor_idx - 1, -1, -1)) + list(range(anchor_idx + 1, len(frames)))
    for k in order:
        nb = k + 1 if k < anchor_idx else k - 1                     # neighbour toward the anchor, aligned
        f = frames[k]
        target = frames[nb]
        (dy, dx), gain, note = estimate_shift(f, target, e_ref, sat_frac)
        if note != "ok" and nb != anchor_idx:                       # fall back to the anchor itself
            target = frames[anchor_idx]
            (dy, dx), gain, note2 = estimate_shift(f, target, e_ref, sat_frac)
            note = note2 if note2 == "ok" else note
        lights = False
        if note != "ok":                                             # too dark for that: by its lamps
            for t in ([frames[nb]] if nb == anchor_idx else [frames[nb], frames[anchor_idx]]):
                s2, g2, n2 = shift_by_lights(f, t, e_ref, sat_frac)
                if n2 == "ok":
                    (dy, dx), gain, note, target, lights = s2, g2, "ok", t, True
                    break
        if dy or dx:
            shift_frame(f, dy, dx, sat_frac)
        report[k] = {"file": f["path"].name, "shift_yx_px": [round(dy, 2), round(dx, 2)],
                     "registered_to": target["path"].name, "residual_explained": round(gain, 4), "note": note,
                     **({"by": "lights"} if lights else {})}
    return [report[k] for k in range(len(frames))]


SCENE_BLOCK = 32                    # px; coarse enough for hand rotation, leaves and people that move a little
SAME_SCENE = 0.25                   # correlation of the structure: same scene 0.8 to 1, with fireworks 0.44, another one below 0.2


def same_scene(f, g, e_ref, sat_frac):
    """Do two aligned frames show the same picture? Correlation of the coarse structure (log block means without the wide
    light / dark layout that most pictures share), limited to the range both frames can show. None: too little to compare, as
    in a night where the shorter frame shows only a few lights, and those may move."""
    k = [e_ref / x["E"] for x in (f, g)]
    hi = 0.9 * sat_frac * min(k)
    lo = max(q * (4.0 * np.sqrt(x["noise"][1]) / SCENE_BLOCK + 2.0 * BLACK_ERR_DN / float(x["white"] - np.mean(x["black"])))
             for q, x in zip(k, (f, g)))
    if not hi > 2.0 * lo:
        return None
    n = SCENE_BLOCK ** 2
    seen = np.minimum(*[_bsum(np.broadcast_to(x.get("inside", True), x["mosaic"].shape).astype(np.float32), SCENE_BLOCK) / n
                        for x in (f, g)]) > 0.999
    v, lit = [], []
    for q, x in zip(k, (f, g)):
        m = _bsum(np.minimum(_u_signed(x) * np.float32(q), np.float32(hi)), SCENE_BLOCK) / n
        lit.append(m > 1.5 * lo)
        m = np.log2(np.clip(m, lo, hi))
        w = m
        for _ in range(12):                                          # a blur of about 6 blocks
            w = _box3(w)
        v.append(np.clip(m - w, -1.0, 1.0)[seen])                   # one stop: single lights must not decide
    if v[0].size < 100 or max(q[seen].mean() for q in lit) < 0.25 or min(np.std(q) for q in v) < 0.03:
        return None
    return float(np.corrcoef(v[0], v[1])[0, 1])


def register(frames, crop, sat_frac, do_align=True, middle=False):
    """Align the frames to the anchor and leave out those that show another picture (the phone was moved away).
    -> (frames kept, anchor index, alignment report, scene report). One frame left: nothing to merge."""
    def attempt(fs):
        e_ref = max(f["E"] for f in fs)
        here = [f["path"].name for f in fs]
        a = here.index(mid) if middle and mid in here else pick_anchor(fs, sat_frac)
        rep = align(fs, a, e_ref, sat_frac) if do_align else []
        c = {f["path"].name: same_scene(f, fs[a], e_ref, sat_frac) for i, f in enumerate(fs) if i != a}
        return a, rep, c, [f for i, f in enumerate(fs) if i == a or c[f["path"].name] is None or c[f["path"].name] >= SAME_SCENE]

    def again(fs):                                                  # alignment changes the frames: read them again
        return [load_frame(f["path"], crop) for f in fs]
    names = [f["path"].name for f in frames]
    mid = names[len(names) // 2]
    a, rep, corr, same = attempt(frames)
    first = corr
    if len(same) < len(frames):
        if len(same) == 1 and len(frames) > 2:                      # is the anchor itself the odd one out?
            rest = again([f for i, f in enumerate(frames) if i != a])
            a2, rep2, corr2, same2 = attempt(rest)
            if len(same2) > 1:
                frames, a, rep, corr, same = rest, a2, rep2, corr2, same2
        if 1 < len(same) < len(frames):
            frames = again(same)
            a, rep, corr, _ = attempt(frames)
        elif len(same) == 1:
            frames, a, rep = same, 0, []
    kept = [f["path"].name for f in frames]
    return frames, a, rep, {
        "method": "correlation of the coarse structure with the anchor after alignment, frames below the limit are left out",
        "limit": SAME_SCENE, "correlation": {k: None if v is None else round(v, 3) for k, v in {**first, **corr}.items()},
        "left_out": [n for n in names if n not in kept]}


def _bsum(a, b):
    h, w = a.shape[0] // b * b, a.shape[1] // b * b
    return a[:h, :w].reshape(h // b, b, w // b, b).sum(axis=(1, 3), dtype=np.float64)


def _upsample(m, b, shape):
    """Bilinear block map (block centres at b/2 + i*b) -> per-pixel map of `shape`."""
    h, w = shape

    def axis(n, nb):
        c = np.clip((np.arange(n) + 0.5) / b - 0.5, 0, nb - 1)
        i0 = np.minimum(np.floor(c).astype(int), nb - 1)
        i1 = np.minimum(i0 + 1, nb - 1)
        return i0, i1, (c - i0).astype(np.float32)
    y0, y1, ty = axis(h, m.shape[0])
    x0, x1, tx = axis(w, m.shape[1])
    m = m.astype(np.float32)
    a = m[y0] * (1 - ty)[:, None] + m[y1] * ty[:, None]
    return a[:, x0] * (1 - tx) + a[:, x1] * tx


def _box3(m):
    p = np.pad(m, 1, mode="edge")
    return sum(p[i:i + m.shape[0], j:j + m.shape[1]] for i in range(3) for j in range(3)) / 9.0


def _erode3(m):
    p = np.pad(m, 1, mode="edge")
    return np.min([p[i:i + m.shape[0], j:j + m.shape[1]] for i in range(3) for j in range(3)], axis=0)


BLACK_ERR_DN = 1.0                  # allowance for black-level error when frames are compared


def _block_stats(f, e_ref, sat_frac, b):
    """Per block: mean radiance over ALL pixels, its uncertainty (4 sigma of noise + black-level error),
    whether the frame is unclipped there, and whether it covers the block (a clipped mean is a lower bound).
    Choosing pixels one by one by their own value would bias the means and report false ghosts."""
    n = b * b
    u = _bsum(_u_signed(f), b) / n
    full = np.ones(f["mosaic"].shape, bool)
    unusable = _bsum(((_u(f) >= sat_frac) | ~(full & f.get("cover", True))).astype(np.float32), b) / n
    seen = _bsum((full & f.get("inside", True)).astype(np.float32), b) / n > 0.999
    S, O = f["noise"]
    k = e_ref / f["E"]
    err = k * (4.0 * np.sqrt((S * np.maximum(u, 0) + O) / n) + BLACK_ERR_DN / float(f["white"] - np.mean(f["black"])))
    return u * k, err, seen & (unusable < 0.005), seen


HOLE = 0.6                          # a shorter frame below this share of what a clipped anchor shows at least


def anchor_moment(frames, anchor_idx, xb, seen, ok, err, shape, b):
    """Areas that must come from a frame although it is clipped there, because every usable frame shows less light than the
    clipped one proves. -> [(frame, map in [0, 1])], or None.
    The anchor: something bright (a firework, a car light) was there only while it was exposed. The shorter frames show the dark
    background instead and would cut a hole into it. A lamp that stands still is at least as bright in them and is not touched.
    Another clipped frame: a lamp that flickers (LED) and was off in the shortest exposure, or that lies elsewhere in it."""
    a, n = anchor_idx, len(frames)
    out, taken = [], np.zeros(xb.shape[1:], bool)
    for r in [a] + sorted((i for i in range(n) if i != a), key=lambda i: -frames[i]["E"]):
        burnt = seen[r] & ~ok[r] & ~taken
        others = [i for i in range(n) if frames[i]["E"] < frames[r]["E"]]
        if not others:
            continue
        if r == a:
            best = np.max([np.where(seen[i], xb[i], 0.0) for i in others], axis=0)
            hole = burnt & (best < HOLE * xb[r])
        else:                                                       # only what would be used instead counts, and a longer
            fine = np.any([ok[i] for i in range(n) if frames[i]["E"] > frames[r]["E"]] + [np.zeros_like(burnt)], axis=0)
            best = np.max([np.where(ok[i], xb[i] + err[i], 0.0) for i in others], axis=0)        # frame that is not clipped is right
            hole = burnt & ~fine & np.any([ok[i] for i in others], axis=0) & (best < HOLE * xb[r])
        if not hole.any():
            continue
        lamp = burnt & ~hole
        e = np.pad(hole, 1)
        grown = np.any([e[1 + i:e.shape[0] - 1 + i, 1 + j:e.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)
        taken |= hole
        out.append((r, np.minimum(1.5 * _upsample(_box3((grown & ~lamp).astype(np.float32)), b, shape), 1.0)))
    return out or None


def neutral_of(info):
    """Raw colour of white light (R, G, B; green = 1) from AsShotNeutral, or None."""
    n = d2a._lookup(info["tiff"], info["raw_ifd"], 50728)
    if not n or len(n) != 3 or not all(v and np.isfinite(v) and v > 0 for v in n):
        return None
    return np.asarray(n, np.float32) / np.float32(n[1])


def unclip(f, sat_frac):
    """The frame's signal u with its clipped samples raised, so that a burnt-out area is white and not magenta: a clipped
    colour is at least what neutral light would give for the darker of the other two colours."""
    u, n = _u_signed(f), neutral_of(f["info"])
    if n is None:
        return u
    cfa = [str(c)[0].upper() for row in f["info"]["cfa"] for c in row]
    h, w = u.shape
    p = np.pad(u, ((0, h % 2), (0, w % 2)), mode="edge")
    site = [(0, 0), (0, 1), (1, 0), (1, 1)]
    mean = {c: np.mean([p[y::2, x::2] for (y, x), s in zip(site, cfa) if s == c], axis=0) for c in "RGB"}
    level = {c: mean[c] / n["RGB".index(c)] for c in "RGB"}
    for (y, x), c in zip(site, cfa):
        v = p[y::2, x::2]
        est = n["RGB".index(c)] * np.minimum(*[level[o] for o in "RGB" if o != c])
        t = np.clip((v - (sat_frac - 0.05)) / 0.05, 0.0, 1.0)              # no step where a colour reaches its limit
        p[y::2, x::2] = v + t * np.maximum(est - v, 0.0)
    return p[:h, :w]


def deghost_masks(frames, anchor_idx, e_ref, sat_frac, tol, b):
    """Per-pixel keep maps in [0, 1] for each frame, block-level stats, and the map of anchor_moment()."""
    n = len(frames)
    xb, err, ok, seen = (np.stack(v) for v in zip(*[_block_stats(f, e_ref, sat_frac, b) for f in frames]))
    logE = np.log2([f["E"] for f in frames])
    dist = np.abs(logE - logE[anchor_idx]) - 1e-3 * (logE - logE[0])      # ties: longer exposure
    cand = np.where(ok, dist[:, None, None], np.inf)
    ref = np.where(np.isfinite(cand.min(0)), cand.argmin(0), -1)           # per-block reference frame
    keep = np.ones_like(xb)
    for i in range(n):
        for r in range(n):
            if r == i or not (ref == r).any():
                continue
            limit = tol * np.maximum(xb[r], 0) + err[i] + err[r]
            diff = xb[i] - xb[r]
            bad = (ref == r) & ((ok[i] & (np.abs(diff) > limit)) | (seen[i] & (diff > limit)))
            keep[i][bad] = 0.0
    is_ref = np.stack([ref == i for i in range(n)])
    keep = np.stack([np.where(is_ref[i], 1.0, _erode3(keep[i])) for i in range(n)])   # grow drops one block
    shape = frames[0]["mosaic"].shape
    maps = [_upsample(np.where(is_ref[i], 1.0, _box3(keep[i])), b, shape) for i in range(n)]
    moment = anchor_moment(frames, anchor_idx, xb, seen, ok, err, shape, b)
    for r, mo in moment or []:                                       # the others count neither there nor in the ghost check
        maps = [m if i == r else np.minimum(m, 1.0 - mo) for i, m in enumerate(maps)]
    dropped = (keep < 0.5) & seen
    stats = {"block_px": b, "threshold": tol, "anchor": frames[anchor_idx]["path"].name,
             "blocks_with_a_frame_dropped": int(dropped.any(0).sum()),
             "dropped_fraction": round(float(dropped.any(0).mean()), 6),
             "per_frame_dropped_fraction": {frames[i]["path"].name: round(float(dropped[i].mean()), 6)
                                            for i in range(n)},
             "clipped_anchor_kept_fraction": round(sum(float((mo > 0.5).mean()) for r, mo in moment or [] if r == anchor_idx), 6),
             "clipped_other_kept_fraction": round(sum(float((mo > 0.5).mean()) for r, mo in moment or [] if r != anchor_idx), 6)}
    return maps, dropped.any(0), stats, moment


def _quads(a, op):
    """Combine the four pixels of every Bayer quad: (H, W) -> (H/2, W/2), odd sizes padded."""
    h, w = a.shape
    p = np.pad(a, ((0, h % 2), (0, w % 2)), mode="edge")
    return op(op(p[0::2, 0::2], p[0::2, 1::2]), op(p[1::2, 0::2], p[1::2, 1::2]))


def _grow3(a):
    """Largest value of the 3 x 3 neighbourhood."""
    e = np.pad(a, 1, mode="edge")
    e = np.maximum(np.maximum(e[:-2], e[1:-1]), e[2:])
    return np.maximum(np.maximum(e[:, :-2], e[:, 1:-1]), e[:, 2:])


def _quad_weight(u, mean, usable, f, gain, sat_frac, fade):
    """Weight of one frame, the same for all four pixels of a Bayer quad and without steps between quads.
    A frame is left out for all colours where one colour of the 3 x 3 quads around is unusable (clipped)
    or near clipping. Chosen pixel by pixel, a glint that moves between the frames gets its green from one
    moment and its red and blue from another: green, magenta and blue dots."""
    S, O = f["noise"]
    m = _quads(mean, np.add) / 4
    wt = 1.0 / (gain ** 2 * (np.float32(S) * np.clip(m, 0.0, 1.0) + np.float32(O)))
    if fade:                                                      # fade out before noise reaches the clip point
        t = np.clip((0.92 * sat_frac - _grow3(_quads(mean, np.maximum))) / (0.17 * sat_frac), 0.0, 1.0)
        wt = wt * (t * t * (3.0 - 2.0 * t))
    wt = np.where(_grow3(_quads((~usable).astype(np.float32), np.maximum)) > 0, 0.0, wt)
    # one quad of smoothing: the unusable area was grown by one quad, so no clipped pixel gets weight
    wt = np.repeat(np.repeat(_box3(wt), 2, axis=0), 2, axis=1)
    return wt[:u.shape[0], :u.shape[1]].astype(np.float32)


def merge(frames, sat_frac, keep=None, moment=None, anchor_idx=0):
    """Returns (merged radiance x in reference units, reference frame, HDR ceiling, stats, dominant frame
    index per pixel, mask of pixels without any usable frame). keep: per-frame per-pixel weights (deghost).
    x may be slightly negative (noise below black); compand() adds the pedestal. moment: where a clipped frame is used alone
    (anchor_moment)."""
    ref = max(frames, key=lambda f: f["E"])
    short = min(frames, key=lambda f: f["E"])
    e_ref = ref["E"]
    h_ceil = e_ref / short["E"]

    num = np.zeros_like(ref["mosaic"], dtype=np.float32)
    den = np.zeros_like(num)
    num0, den0 = np.zeros_like(num), np.zeros_like(num)              # without deghosting, fallback
    best = np.zeros_like(num)
    dom = np.full(num.shape, frames.index(short), np.uint8)       # frame with the largest weight
    bound = np.full(num.shape, -np.inf, np.float32)               # brightest sample, usable or not
    for k, f in enumerate(frames):
        u = _u_signed(f)
        gain = np.float32(e_ref / f["E"])
        x = u * gain
        mean = _local_mean(u)
        wt = _quad_weight(u, mean, (u < sat_frac) & f.get("cover", True), f, gain, sat_frac, f is not short)
        bound = np.where(f.get("inside", True), np.maximum(bound, x), bound)
        num0 += wt * x
        den0 += wt
        if keep is not None:
            wt = wt * np.repeat(np.repeat(keep[k][0::2, 0::2], 2, axis=0), 2, axis=1)[:u.shape[0], :u.shape[1]]
        num += wt * x
        den += wt
        better = wt > best
        best = np.where(better, wt, best)
        dom[better] = k

    tiny = 1e-6 * float(den0.max()) if den0.max() > 0 else 1.0
    merged = np.where(den > tiny, num / np.maximum(den, 1e-30),
                      np.where(den0 > tiny, num0 / np.maximum(den0, 1e-30), bound))
    for r, mo in moment or []:
        x = unclip(frames[r], sat_frac) * np.float32(e_ref / frames[r]["E"])
        inside = frames[r].get("inside", True)
        merged = np.where(inside, merged + mo * (x - merged), merged)
        dom[(mo > 0.5) & inside] = r
    merged = np.minimum(merged, h_ceil).astype(np.float32)
    stats = {
        "pixels_without_usable_frame": int((den0 <= tiny).sum()),
        "pixels_at_hdr_ceiling": int((merged >= h_ceil * sat_frac).sum()),
    }
    if keep is not None:
        stats["pixels_deghost_fell_back_to_plain_merge"] = int(((den <= tiny) & (den0 > tiny)).sum())
    return merged, ref, h_ceil, stats, dom, den0 <= tiny


# ----------------------------------------------------------------------------------------
# Artifact check + thumbnail
# ----------------------------------------------------------------------------------------
MAX_DROPPED = 0.05                  # a frame rejected in more of the image than this is never "clean"
CLEAN_FRACTION = 0.005              # verdict "clean" when <= 0.5% of the compared blocks are flagged
PALETTE = [(70, 130, 255), (60, 200, 110), (255, 165, 40), (220, 80, 220), (240, 70, 70), (40, 210, 210)]


MIN_CHECK_BLOCK = 8                 # >= 64 samples per block: averages sensor noise well below 10%


def block_size(w, target=640):
    """Even block edge so the block grid is about `target` wide (the thumbnail panel width)."""
    return max(2, 2 * int(np.ceil(w / (2.0 * target))))


def artifact_check(frames, merged, ref, sat_frac, threshold, b, keep=None, dropped_fraction=0.0):
    """Per b x b block: largest |mean(x_i) - mean(merged)| beyond its uncertainty, relative to the merge,
    over the frames unclipped and kept there. Returns (stats, disagreement map, blocks compared mask)."""
    e_ref = ref["E"]
    ms = _bsum(merged, b) / (b * b)
    dis = np.zeros_like(ms)
    n_valid = np.zeros(ms.shape, np.int32)
    for k, f in enumerate(frames):
        xb, err, ok, _ = _block_stats(f, e_ref, sat_frac, b)
        if keep is not None:
            ok = ok & (_bsum(keep[k], b) / (b * b) >= 0.5)
        ok = ok & (ms > 0)
        d = np.maximum(np.abs(xb - ms) - err, 0.0) / np.maximum(ms, 1e-12)
        dis = np.where(ok, np.maximum(dis, d), dis)
        n_valid += ok
    compared = n_valid >= 2                                     # blocks where 2+ frames overlap
    flagged = compared & (dis > threshold)
    n = int(compared.sum())
    frac = float(flagged.sum()) / n if n else 0.0
    stats = {
        "method": f"{b}x{b}-pixel block means of the frames unclipped (u < {sat_frac:g}) and used "
                  "by the merge there, in reference units, against the merge; flagged when the relative "
                  "difference beyond noise and black-level error exceeds the threshold",
        "rejected_fraction": round(float(dropped_fraction), 6),
        "block_px": b, "threshold": threshold,
        "blocks_compared": n, "blocks_flagged": int(flagged.sum()), "flagged_fraction": round(frac, 6),
        "max_disagreement": round(float(dis[compared].max()), 4) if n else None,
        "verdict": "too few unclipped frames to compare" if not n else
                   "check: possible ghosting / seams (red in thumbnail)" if frac > CLEAN_FRACTION else
                   (f"check: a frame was rejected in {100 * dropped_fraction:.0f}% of the image "
                    "(motion or light flicker, yellow)") if dropped_fraction > MAX_DROPPED else "clean",
    }
    return stats, dis, compared


def _planes(a, cfa, b):
    """(H, W) mosaic -> block-mean R, G, B planes on the b x b block grid. cfa: 2x2 letters."""
    h2 = b // 2
    out = {"R": [], "G": [], "B": []}
    for dy in (0, 1):
        for dx in (0, 1):
            sub = a[dy::2, dx::2]
            out[cfa[dy][dx]].append(_bsum(sub, h2) / (h2 * h2))
    return np.stack([np.mean(out[c], axis=0) for c in "RGB"], -1)


def make_thumbnail(path, frames, merged, ref, h_ceil, dom, no_frame, check, dis, compared, b, title,
                   dropped=None, dropped_b=None):
    """Write the 2 x 2 contact sheet as JPEG. Returns the path, or None without Pillow."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("  thumbnail skipped: install Pillow (pip install pillow) to get <name>_thumb.jpg")
        return None
    cfa = [[str(c)[0].upper() for c in row] for row in ref["info"]["cfa"]]
    ref_rgb = _planes(_u(ref), cfa, b)
    hdr_rgb = _planes(merged, cfa, b)

    def to8(v):
        return (np.clip(v, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)

    # A: the longest frame alone, highlights clip at its white
    pa = to8(ref_rgb)
    # B: HDR merge, extended Reinhard on luminance, white = HDR ceiling
    rgb = np.maximum(hdr_rgb, 0.0)
    lum = np.maximum(rgb @ [0.25, 0.5, 0.25], 1e-9)
    lw = max(float(h_ceil), 1.0)
    ld = lum * (1 + lum / lw ** 2) / (1 + lum)
    pb = to8(rgb * (ld / lum)[..., None])
    grey = (pb.astype(np.float32) @ [0.299, 0.587, 0.114]) / 255.0
    # C: which frame each block takes most of its value from (colour mix by share), shaded by brightness
    share = np.stack([_bsum((dom == k).astype(np.float32), b) / (b * b) for k in range(len(frames))], -1)
    col = share @ np.asarray(PALETTE[:len(frames)] if len(frames) <= len(PALETTE)
                             else [PALETTE[k % len(PALETTE)] for k in range(len(frames))], np.float32)
    pc = np.clip(col * (0.35 + 0.65 * grey)[..., None], 0, 255).astype(np.uint8)
    # D: ghost check, dimmed merge with red where frames disagree, magenta where no frame was usable
    th = check["threshold"]
    r = check["block_px"] // b                                  # check grid -> thumbnail grid
    if r > 1:
        dis = np.repeat(np.repeat(dis, r, 0), r, 1)
        compared = np.repeat(np.repeat(compared, r, 0), r, 1)
    gh, gw = grey.shape
    dis = np.pad(dis, ((0, max(0, gh - dis.shape[0])), (0, max(0, gw - dis.shape[1]))), mode="edge")[:gh, :gw]
    compared = np.pad(compared, ((0, max(0, gh - compared.shape[0])), (0, max(0, gw - compared.shape[1]))),
                      mode="edge")[:gh, :gw]
    pd = np.repeat((grey * 0.55 * 255)[..., None], 3, -1)
    if dropped is not None:                                     # yellow: deghosting dropped a frame here
        rr = dropped_b // b
        dg = np.repeat(np.repeat(dropped, rr, 0), rr, 1) if rr > 1 else dropped
        dg = np.pad(dg, ((0, max(0, gh - dg.shape[0])), (0, max(0, gw - dg.shape[1]))), mode="edge")[:gh, :gw]
        pd[dg] = pd[dg] * 0.45 + np.array([255, 210, 40]) * 0.55
    alpha = np.clip((dis - th) / (2 * th), 0, 1) * compared + (compared & (dis > th)) * 0.35
    alpha = np.clip(alpha, 0, 1)[..., None]
    pd = pd * (1 - alpha) + np.array([255, 40, 40]) * alpha
    nf = _bsum(no_frame.astype(np.float32), b) / (b * b) > 0.25
    pd[nf] = (230, 0, 230)
    pd = pd.astype(np.uint8)

    ph, pw = pa.shape[:2]
    scale = max(1, int(np.ceil(400 / pw)))
    try:
        font = ImageFont.load_default(size=15)
        small = ImageFont.load_default(size=13)
    except TypeError:
        font = small = ImageFont.load_default()
    cap_h, head_h, pad = 22, 46, 8
    W_ = 2 * pw * scale + 3 * pad
    H_ = head_h + 2 * (ph * scale + cap_h) + 3 * pad
    sheet = Image.new("RGB", (W_, H_), (24, 26, 30))
    dr = ImageDraw.Draw(sheet)
    v = check["verdict"]
    vcol = (90, 220, 120) if v == "clean" else (255, 190, 60)
    dr.text((pad, 6), title, fill=(230, 232, 236), font=font)
    extra = f"; a frame rejected in {100 * dropped.mean():.1f}% of the image" if dropped is not None else ""
    dr.text((pad, 25), f"Ghost check: {v}  ({100 * check['flagged_fraction']:.2f}% of {check['blocks_compared']} "
                       f"compared blocks differ by more than {100 * th:g}%{extra})", fill=vcol, font=small)
    evs = [np.log2(f["E"] / ref["E"]) for f in frames]
    panels = [(pa, "Longest frame alone (no white balance)"),
              (pb, "HDR merge, tone-mapped (no white balance)"),
              (pc, "Frame used:"),
              (pd, "Ghost check: red = frames disagree" + (", yellow = frame rejected" if dropped is not None
                                                            and dropped.any() else ""))]
    for i, (img, cap) in enumerate(panels):
        x0 = pad + (i % 2) * (pw * scale + pad)
        y0 = head_h + pad + (i // 2) * (ph * scale + cap_h + pad)
        im = Image.fromarray(img)
        if scale > 1:
            im = im.resize((pw * scale, ph * scale), Image.NEAREST)
        sheet.paste(im, (x0, y0))
        dr.text((x0, y0 + ph * scale + 3), cap, fill=(200, 204, 210), font=small)
        if i == 2:                                          # legend: one swatch per frame
            lx = x0 + int(dr.textlength(cap, font=small)) + 8
            for k, ev in enumerate(evs):
                c = PALETTE[k % len(PALETTE)]
                dr.rectangle([lx, y0 + ph * scale + 6, lx + 10, y0 + ph * scale + 16], fill=c)
                lab = f"EV {ev:+.1f}"
                dr.text((lx + 13, y0 + ph * scale + 3), lab, fill=(200, 204, 210), font=small)
                lx += 13 + int(dr.textlength(lab, font=small)) + 10
        if i == 3 and nf.any():
            dr.text((x0 + pw * scale - 150, y0 + ph * scale + 3), "magenta = no usable frame",
                    fill=(230, 120, 230), font=small)
    sheet.save(path, quality=90)
    return path


def compand(merged, ref, h_ceil, compand_bits):
    """Reference-DN-units HDR radiance -> companded codes with a knee at the reference white."""
    if h_ceil <= 1.01:
        raise ValueError("the frames have no exposure difference, so there is no HDR range to merge")
    b2 = np.asarray(ref["info"]["black_2x2"], np.float64)          # ADC black per site
    bmean = float(b2.mean())
    wref = ref["white"]
    adc_bits = int(wref).bit_length()
    span = wref - bmean                                            # one exposure's signal range
    bits = max(compand_bits, adc_bits + 1)
    while True:
        scale = 2.0 ** (bits - adc_bits)                          # efficient-isp: pedestal x 2^(bits-adc)
        p2 = b2 * scale
        pmean = float(p2.mean())
        knee = pmean + span                                        # code of the reference white
        cmax = (1 << bits) - 1
        if knee < cmax - 1:
            break
        bits += 1
    lmax = pmean + h_ceil * span                                   # linear value of the HDR ceiling

    # (code, linear), pedestal included: identity to the reference white, then the HDR range
    knees = [[0.0, 0.0], [float(knee), float(knee)], [float(cmax), float(lmax)]]

    h, w = merged.shape
    ped = black_map(p2, h, w)
    lin = ped + merged * (wref - ref["black"])                     # black added before companding
    lin = np.minimum(lin, lmax)
    codes = np.interp(lin, [0.0, knee, lmax], [0.0, knee, float(cmax)])
    codes = np.clip(np.rint(codes), 0, cmax).astype("<u2")
    comp = {"bits": bits, "adc_bits": adc_bits, "cmax": cmax, "bmean": pmean, "b2": p2,
            "adc_black_2x2": b2, "pedestal_scale": scale, "wref": float(wref), "white_code": float(knee),
            "span": float(span), "lmax": float(lmax), "knees": knees}
    return codes, comp


def _one(info, tag):
    t, d = info["tiff"], info["raw_ifd"]
    return d2a._first(d2a._lookup(t, d, tag))


def build_outputs(codes, comp, frames, ref, h_ceil, merge_stats, sat_frac, out_dir, name, extra_hdr=None):
    info = ref["info"]
    base_iso = min(f["iso"] for f in frames)
    base_src = f"lowest ISO among the {len(frames)} burst frames"
    raw_name = name + ".raw"
    rec = d2a.build_record(codes, info, ref["scan"], base_iso, base_src, raw_name, "inference")

    hdr = {
        "method": HDR_METHOD,
        "pedestal": {"adc_black_2x2": np.asarray(comp["adc_black_2x2"]).tolist(),
                     "scale": comp["pedestal_scale"], "black_level_2x2": np.asarray(comp["b2"]).tolist(),
                     "note": "pedestal = ADC black x 2^(bits - adc_bits), added before companding"},
        "linear_white_dn": comp["lmax"] - comp["bmean"],
        "reference_frame": ref["path"].name,
        "hdr_ceiling_x_reference": round(float(h_ceil), 4),
        "saturation_fraction": sat_frac,
        "tool_version": TOOL_VERSION,
        "merge_stats": merge_stats,
        "frames": [{
            "file": f["path"].name,
            "sha256": f["info"]["sha256"],
            "exposure_s": f["t"],
            "iso": f["iso"],
            "stops_vs_reference": round(float(np.log2(f["E"] / ref["E"])), 4),
            "white_level": f["white"],
            "black_level_2x2": np.asarray(f["info"]["black_2x2"]).tolist(),
        } for f in sorted(frames, key=lambda f: f["E"])],
    }
    hdr.update(extra_hdr or {})

    rec["mode"] = {
        "hdr": "burst", "output": "companded", "bits": comp["bits"],
        "adc_bits": comp["adc_bits"],
        "linear_bits": int(np.ceil(np.log2(comp["lmax"] + 1))),
        "black_level": comp["bmean"], "black_domain": "lin",
        "white_level": comp["white_code"], "compand_knees": comp["knees"],
    }
    rec["exposure"] = {"time_s": ref["t"], "analog_gain": ref["iso"] / base_iso, "digital_gain": 1.0}
    rec["extensions"]["hdr_burst"] = hdr

    errs = validate(rec)
    if errs:
        raise ValueError("capture record does not validate:\n    " + "\n    ".join(errs))

    meta = d2a.to_meta(rec)                              # flat sensorsim keys (hdr is "none" here)
    meta.update({
        "raw_file": raw_name,
        "hdr": "burst",
        "output": "companded",
        "bits": comp["bits"],
        "companded_bits": comp["bits"],
        "adc_bits": comp["adc_bits"],
        "black_level": comp["bmean"],
        "black_domain": "lin",
        "white_level": comp["white_code"],
        "hdr_white_linear": comp["lmax"] - comp["bmean"],
        "linear_bits": rec["mode"]["linear_bits"],
        "compand_knees": comp["knees"],
        "black_level_2x2": comp["b2"].tolist(),
        "decompand": {                                  # same keys decompand.py reads from extract_bayer meta
            "input_bitdepth": comp["bits"],
            "suggested_decompanded_bitdepth": rec["mode"]["linear_bits"],
            "kneepoints": comp["knees"],
            "black_level_2x2": comp["b2"].tolist(),
            # top of the merged linear range, so decompand.py keeps the recovered highlights
            # (the sensorsim white_level above stays the reference frame's white)
            "white_level": float(comp["knees"][-1][1]),
        },
        "hdr_burst": hdr,
        "dng": {
            "reference_file": ref["path"].name,
            "make": _one(info, 271), "model": _one(info, 272),
            "unique_camera_model": _one(info, 50708), "software": _one(info, 305),
            "as_shot_neutral": d2a._lookup(info["tiff"], info["raw_ifd"], 50728),
        },
        "format": {
            "raw": "uint16 little-endian, headless, row-major, companded codes; codes up to "
                   "black_level + reference white are linear, above that the HDR range is companded",
            "decompress": "decompand.py --meta <name>.json --output-bitdepth 16 (or any output depth)",
        },
        "capture_record": rec,
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / raw_name
    codes.astype("<u2").tofile(raw_path)
    json_path = out_dir / (name + ".json")
    json_path.write_text(json.dumps(meta, indent=1, default=json_default))
    return raw_path, json_path


def find_hdr_jpeg(dngs):
    """Open Camera's HDR JPEG of this burst: same name without the frame number, "HDR" in it."""
    prefix = re.sub(r"[_-]\d{1,2}$", "", dngs[0].stem)
    hits = [p for p in sorted(dngs[0].parent.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg")
            and p.stem.startswith(prefix) and "hdr" in p.stem[len(prefix):].lower()
            and not p.stem.lower().endswith(("_thumb", "_ref"))]
    if len(hits) > 1:
        print("  WARNING: more than one HDR JPEG fits (" + ", ".join(p.name for p in hits)
              + "); choose one with --hdr-jpeg", file=sys.stderr)
    return hits[0] if len(hits) == 1 else None


def training_crop(jpg, scan_info):
    """Raw area the JPEG covers: "default" when it matches the DNG's DefaultCrop, else "active"."""
    if jpg is None or not scan_info["default_hw"]:
        return "active"
    from PIL import Image
    with Image.open(jpg) as im:
        wh = set(im.size)
    fits = wh == set(scan_info["default_hw"]) and wh != set(scan_info["active_hw"])
    return "default" if fits else "active"


def make_training(json_path, frames, ref, jpg, cond, group=None, base_iso=None, base_src=None):
    """Turn the JSON build_outputs wrote into the full training sidecar; write the target files."""
    out, name = json_path.parent, json_path.stem
    base = json.loads(json_path.read_text())
    rec = base["capture_record"]
    if base_iso:                                   # one analog-gain reference across several bursts
        rec["exposure"]["analog_gain"] = base["analog_gain"] = ref["iso"] / base_iso
        rec["extensions"]["android_dng"].update(base_iso=base_iso, base_iso_source=base_src)
    h, w = base["height"], base["width"]
    ref_info, gt = None, {}
    if jpg is not None:
        img, geo = d2a.jpeg_to_sensor(jpg, ref["scan"]["orientation"])
        aligned = tuple(img.shape[:2]) == (h, w)
        shutil.copyfile(jpg, out / (name + "_ref.jpg"))
        ref_info = {"file": name + "_ref.jpg", "source_file": jpg.name, **geo,
                    "sensor_oriented_wh": [img.shape[1], img.shape[0]],
                    "aligned_with_raw": aligned, "in_gt_npz": aligned}
        if aligned:
            gt["ref_isp_rgb8"] = img.transpose(2, 0, 1)
        else:
            print(f"  WARNING {name}: HDR JPEG {img.shape[1]}x{img.shape[0]} != raw {w}x{h}; "
                  "kept as a file only, NOT usable as a pixel target", file=sys.stderr)
    lsc = d2a.lsc_full(ref["info"])
    if lsc is not None:
        gt["lsc_gain"] = lsc
    if gt:
        np.savez_compressed(out / (name + "_gt.npz"), **gt)

    meta = d2a.build_training_sidecar(rec, ref["info"], ref["scan"], ref_info)
    train_dng, train_fmt = meta["dng"], meta["format"]
    meta.update(base)                              # HDR mode / companding keys take precedence
    meta["dng"] = {**train_dng, **base["dng"]}
    meta["format"] = {**train_fmt, **base["format"],
                      "ref_isp_rgb8": "Open Camera HDR JPEG as (3, h, w) uint8 in sensor orientation; "
                                      "display-referred and tone-mapped, not linear scene truth"}
    meta["record_type"] = meta["capture_record"]["record_type"] = "training"
    meta["saturation_dn"] = meta["hdr_white_linear"]
    meta.setdefault("reference_output", None)
    truth = meta["truth_source"]
    if ref_info:
        truth["ref_isp_rgb8"] = "Open Camera HDR output (JPEG), display-referred"
    if "noise" in meta:
        truth["noise"] += "; describes one reference-frame sample, not the merged pixels"
    by_file = {f["path"].name: f for f in frames}
    for e in meta["hdr_burst"]["frames"]:          # what the phone estimated for each exposure
        f = by_file[e["file"]]
        m = d2a.build_training_sidecar(rec, f["info"], f["scan"], None)
        e.update({k: m[k] for k in ("awb_white_raw", "awb_gains", "noise") if k in m})
        if "illuminant_cct" in m:
            e["phone_illuminant_cct"] = m["illuminant_cct"]
        e["tags"] = m["dng"]["tags"]
    meta["capture_record"]["extensions"]["hdr_burst"] = base["capture_record"]["extensions"]["hdr_burst"]
    d2a.label_light(meta, cond, group)
    json_path.write_text(json.dumps(meta, indent=1, default=json_default))
    return meta, ref_info


def show_info(paths):
    rows = []
    for p in paths:
        sc = d2a.scan(p)
        _, info = d2a.extract(p, "active")
        rows.append((p.name, sc, info, sc["exposure_s"] * sc["iso"]))
    e_ref = max(r[3] for r in rows)
    print(f"{'file':<28}{'ISO':>7}{'t (s)':>11}{'EV vs longest':>15}{'white':>8}{'black 2x2':>22}"
          f"  {'active WxH':>11}  sensor model")
    for name, sc, info, E in sorted(rows, key=lambda r: r[3]):
        b = np.asarray(info["black_2x2"]).ravel().round(1).tolist()
        ah, aw = sc["active_hw"]
        print(f"{name:<28}{sc['iso']:>7g}{sc['exposure_s']:>11.6g}{np.log2(E / e_ref):>+15.2f}"
              f"{info['white']:>8}{str(b):>22}  {aw}x{ah:<5}  {sc['sensor_model']}")
    print("\nEV vs longest = log2(E_i / E_longest) with E = ExposureTime * ISO. "
          "Frames with equal E are not an HDR bracket.")


def main():
    ap = argparse.ArgumentParser(description="Bracketed Open Camera DNG burst -> one companded HDR Bayer "
                                             "raw + sensorsim-compatible JSON.")
    ap.add_argument("inputs", nargs="+", help="the burst's DNG files (or a folder holding only the burst)")
    ap.add_argument("--out-dir", default="hdr_out", help="output folder (default: hdr_out)")
    ap.add_argument("--name", help="output stem (default: <reference file stem>_hdr)")
    ap.add_argument("--compand-bits", type=int, default=12,
                    help="bit depth of the companded codes (raised automatically if the sensor white "
                         "level needs more; default 12)")
    ap.add_argument("--sat-frac", type=float, default=0.97,
                    help="normalised code at/above which a sample counts as saturated (default 0.97)")
    ap.add_argument("--ghost-threshold", type=float, default=0.10,
                    help="relative difference between frames that counts as ghosting (default 0.10)")
    ap.add_argument("--mode", choices=("training", "inference"), default="inference",
                    help="training: full JSON with scene light, phone estimates and target; "
                         "inference (default): capture record only")
    ap.add_argument("--cct", type=float, help="training: known colour temperature of the scene light, in K")
    ap.add_argument("--light", help="training: name of the light source")
    ap.add_argument("--conditions", help="training: conditions file (default: 'Test conditions.txt' next to the DNGs)")
    ap.add_argument("--hdr-jpeg", type=Path, help="training: target JPEG (default: the burst's *HDR*.jpg)")
    ap.add_argument("--base-iso", type=float, help="ISO of analog gain 1 (default: lowest ISO in the burst)")
    ap.add_argument("--no-thumbnail", action="store_true", help="do not write <name>_thumb.jpg")
    ap.add_argument("--no-align", action="store_true", help="do not register the frames to each other")
    ap.add_argument("--no-deghost", action="store_true",
                    help="blend every usable frame everywhere (no motion rejection)")
    ap.add_argument("--sensorsim", help="path to efficient-isp/sensorsim, to validate with sensim.record")
    ap.add_argument("--info", action="store_true", help="print the burst's metadata table and exit")
    a = ap.parse_args()

    paths = [p for p, _ in d2a.expand(a.inputs, recursive=False)]
    if len(paths) < 2:
        sys.exit("need at least 2 DNG files for an HDR merge")
    if a.info:
        show_info(paths)
        return

    check_dng_to_aiisp()
    sr = load_sensorsim(a.sensorsim)
    print(f"records validated with {'sensim.record (sensorsim)' if sr else 'built-in checks (sensorsim not found)'}")

    train = a.mode == "training"
    jpg, cond, crop = None, None, "active"
    if train:
        jpg = a.hdr_jpeg or find_hdr_jpeg(paths)
        if jpg and not jpg.is_file():
            sys.exit(f"{jpg}: not found")
        cond = d2a.find_condition(paths[0], a.cct, a.light, a.conditions)
        crop = training_crop(jpg, d2a.scan(paths[0]))
    frames = [load_frame(p, crop) for p in paths]
    check_group(frames)
    frames.sort(key=lambda f: f["E"])
    for f in frames:
        print(f"  {f['path'].name}: t={f['t']:.6g}s ISO={f['iso']:g} white={f['white']:g}")

    middle_name = frames[len(frames) // 2]["path"].name            # the base image of Open Camera's HDR alignment
    frames, anchor, areport, scene = register(frames, crop, a.sat_frac, not a.no_align, middle=bool(jpg))
    if scene["left_out"]:
        print("LEFT OUT, not the same picture as the others: " + ", ".join(scene["left_out"]))
    if jpg and frames[anchor]["path"].name != middle_name:
        print("  WARNING: the middle exposure was left out, so the HDR JPEG does not fit the merge", file=sys.stderr)
    if len(frames) < 2:
        print(f"NOT MERGED: the exposures show different pictures. The best single one is {frames[0]['path'].name}")
        sys.exit(NOT_MERGED)
    e_ref = max(f["E"] for f in frames)
    b = block_size(frames[0]["mosaic"].shape[1])                # thumbnail grid
    bc = b * int(np.ceil(MIN_CHECK_BLOCK / b))                  # check / deghost grid: a multiple of it, >= 8 px
    extra = {"scene_check": scene}
    if areport:
        extra["alignment"] = {"anchor": frames[anchor]["path"].name, "method": "chained phase correlation + least squares "
                              "(2x2-binned log radiance in the common range, sub-pixel), resampled with a windowed "
                              "sinc on green and colour differences, bilinear next to clipped pixels", "frames": areport}
        print("alignment to " + frames[anchor]["path"].name + ": " + ", ".join(
            f"{r['file']} {r['shift_yx_px'][0]:+.1f},{r['shift_yx_px'][1]:+.1f} px" + ("" if r.get("note", "ok") == "ok"
                                                                            else f" ({r['note']})")
            for r in areport if not r.get("anchor")))
    keep, dropped, dstats, moment = None, None, None, None
    if not a.no_deghost:
        keep, dropped, dstats, moment = deghost_masks(frames, anchor, e_ref, a.sat_frac, a.ghost_threshold, bc)
        extra["deghost"] = dstats
        print(f"deghosting: a frame was rejected (motion or flicker) in {100 * dstats['dropped_fraction']:.1f}% of the frame")

    merged, ref, h_ceil, mstats, dom, no_frame = merge(frames, a.sat_frac, keep, moment, anchor)
    codes, comp = compand(merged, ref, h_ceil, a.compand_bits)
    name = a.name or (ref["path"].stem + "_hdr")
    out_dir = Path(a.out_dir)
    check, dis, compared = artifact_check(frames, merged, ref, a.sat_frac, a.ghost_threshold, bc, keep,
                                          dstats["dropped_fraction"] if dstats else 0.0)
    extra["artifact_check"] = check
    thumb = None
    if not a.no_thumbnail:
        out_dir.mkdir(parents=True, exist_ok=True)
        evs = ", ".join(f"{np.log2(f['E'] / ref['E']):+.1f}" for f in frames)
        title = f"{name}: {len(frames)} frames (EV {evs}), HDR ceiling {h_ceil:.1f}x reference"
        thumb = make_thumbnail(out_dir / (name + "_thumb.jpg"), frames, merged, ref, h_ceil, dom, no_frame,
                               check, dis, compared, b, title, dropped, bc)
        if thumb:
            extra["thumbnail"] = thumb.name
    raw_path, json_path = build_outputs(codes, comp, frames, ref, h_ceil, mstats, a.sat_frac,
                                        out_dir, name, extra)
    base_iso = a.base_iso or min(f["iso"] for f in frames)
    if train:
        meta, ref_info = make_training(json_path, frames, ref, jpg, cond, base_iso=base_iso,
                                       base_src="--base-iso" if a.base_iso else "lowest ISO in the burst")
        print("training JSON: " + d2a.describe_cct(meta))
        print("training target: " + (f"{ref_info['source_file']} -> {ref_info['file']}" if ref_info else
                                     "none, no HDR JPEG found for this burst (set it with --hdr-jpeg)"))
    elif a.base_iso:
        meta = json.loads(json_path.read_text())
        rec = meta["capture_record"]
        rec["exposure"]["analog_gain"] = meta["analog_gain"] = ref["iso"] / base_iso
        rec["extensions"]["android_dng"].update(base_iso=base_iso, base_iso_source="--base-iso")
        json_path.write_text(json.dumps(meta, indent=1))

    h, w = codes.shape
    print(f"reference: {ref['path'].name} (longest exposure); HDR ceiling {h_ceil:.2f}x reference")
    print(f"  {mstats['pixels_at_hdr_ceiling']} px at ceiling, {mstats['pixels_without_usable_frame']} px "
          f"without a usable frame")
    print(f"wrote {raw_path}  ({w}x{h}, {comp['bits']}-bit companded, pedestal {comp['bmean']:g} "
          f"(ADC black x{comp['pedestal_scale']:g}, black_domain lin), reference white code {comp['white_code']:g}, "
          f"knees {comp['knees']})")
    print(f"  linear white after black: {comp['lmax'] - comp['bmean']:.0f} DN = {h_ceil:.2f}x one exposure's "
          f"{comp['span']:.0f} DN. The ISP calibration's white_linear must be at least this, or highlights clip.")
    print(f"wrote {json_path}")
    print(f"ghost check: {check['verdict']} - {100 * check['flagged_fraction']:.2f}% of {check['blocks_compared']} "
          f"compared {bc}x{bc} blocks differ by more than {100 * a.ghost_threshold:g}%"
          + (f" (max {100 * check['max_disagreement']:.1f}%)" if check["max_disagreement"] is not None else ""))
    if thumb:
        print(f"wrote {thumb}")


if __name__ == "__main__":
    main()
