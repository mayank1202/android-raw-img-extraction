#!/usr/bin/env python3
"""
hdr_burst_to_aiisp.py - Merge a bracketed burst of Open Camera DNG captures (Galaxy S24, Android
Camera2 DngCreator) into ONE companded HDR Bayer raw image plus a sensorsim-compatible JSON.

Needs dng_to_aiisp.py in the same folder: its DNG reader, metadata parser, record builder and
validator are reused, so the output matches the rest of the AI-ISP pipeline.

  python hdr_burst_to_aiisp.py --info IMG_1.dng IMG_2.dng IMG_3.dng
  python hdr_burst_to_aiisp.py IMG_1.dng IMG_2.dng IMG_3.dng --out-dir data/s24/hdr --name hdr_0001
  python hdr_burst_to_aiisp.py DCIM/OpenCamera/burst_folder --out-dir data/s24/hdr

Outputs (in --out-dir):
  <name>.raw   headerless uint16 little-endian Bayer codes, row-major, companded (codes incl. black)
  <name>.json  flat sensorsim keys (record.to_meta) + capture_record (schema efficient-isp/raw-capture
               v1.0) + the decompand.py block (so `decompand.py --meta <name>.json` works directly)
               + hdr_burst block (per-frame exposure/ISO/SHA-256, merge parameters, knee table,
               artifact_check result)
  <name>_thumb.jpg  2 x 2 contact sheet to check the merge (needs Pillow; skipped without it):
               longest frame alone | HDR merge (tone-mapped) | which frame each area uses |
               ghost check (red where frames disagree after exposure scaling)

Artifact check: on blocks of the frame, every frame that is well exposed there (5% .. --sat-frac of
its range) AND used by the merge there is scaled to reference units and compared with the merged
value. Residual motion, misalignment or a bad seam shows up as a relative difference above
--ghost-threshold (default 10%); block averaging keeps sensor noise below that. Verdict "clean" when
at most 0.5% of the compared blocks are flagged. Areas where deghosting dropped a frame are
reported separately (yellow in the thumbnail).

Method
  1. Metadata per frame: ExposureTime t_i, ISO_i, black level 2x2, white level, CFA, sensor model.
  2. Relative exposure E_i = t_i * ISO_i. Reference = longest exposure (cleanest shadows).
  3. Radiance in reference units:  u_i = (code - black) / (white - black)   (per frame, 0..1)
                                   x_i = u_i * E_ref / E_i                 (x = 1 at ref white)
  4. Alignment (skip with --no-align): frames are registered in a chain toward the anchor frame (the
     one with the most well-exposed pixels), each to its already-aligned neighbour in exposure, so
     every pair shares a usable radiance range. Phase correlation on a 2x2-binned log image clipped
     to that common range, with sub-pixel peak refinement; each CFA colour plane is then resampled
     (bilinear) by the shift, so any shift keeps the Bayer phase. Translation only. Pixels shifted
     in from outside get no weight.
  5. Deghosting (skip with --no-deghost): on blocks, each frame is compared with the block's
     reference: the anchor where it is well exposed, otherwise the usable frame nearest to it in
     exposure. A frame that differs by more than --ghost-threshold is dropped there (dropped area
     grown by one block and feathered), so moving content comes from one frame only.
  6. Weighted merge per pixel: w_i = (1 - |2 u_i - 1|) * E_i / E_ref, zero for u_i >= --sat-frac
     (saturated), x = sum(w x) / sum(w). Where deghosting left no frame, the plain merge is used;
     where no frame is usable at all, the shortest frame. HDR ceiling = E_ref / E_shortest.
  7. Compand into the reference frame's DN units, pedestal included (efficient-isp convention):
         P = black * 2^(bits - adc_bits)        pedestal of a companded frame scales with its depth
         L = P + x * (white - black)            black added BEFORE companding -> black_domain "lin"
     Codes up to the reference white (P + white - black) are identity, codes above it hold the HDR
     range compressed linearly into [.., 2^bits - 1]. Knee table: (code, linear) pairs with the
     pedestal included, as isp_decomp's SensorSpec and decompand.py read them. Decompanding is
     then  linear = D(code) - P  (efficient-isp: black_domain "lin"; decompand.py: its default).

Low light (--merge auto|standard|lowlight): the hat weights of step 6 grow with the signal itself, so
near black they favour positive noise and lift the blacks (colour cast, speckle). When the longest
frame's median is below 5% of its range, auto uses an exposure-weighted mean (w = E_i / E_ref,
below-black samples kept) instead of steps 4-6: no alignment or deghosting, which noise defeats, so
the phone must be still, and the ghost check is reported as not reliable.

Limitations: alignment is a single global translation (no rotation, no parallax), deghosted areas
keep the noise of the one frame they come from, and there is no per-frame lens-shading / noise
correction. The output is one exposure's worth of DN with an extended,
companded highlight range; exposure.time_s is the reference (longest) frame's exposure.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dng_to_aiisp as d2a  # noqa: E402  same folder: DNG reader, metadata, record, validation

HDR_METHOD = ("hat-weighted merge of relative radiance (x = u * E_ref / E_i, w = hat(u) * E_i / E_ref); "
              "reference = longest exposure; saturated samples excluded")

# Functions this script takes from dng_to_aiisp.py. Older copies of that file lack some of them.
REQUIRED_FROM_D2A = ("extract", "scan", "build_record", "to_meta", "expand", "_first", "_lookup")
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
    }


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


def _well(u, f, sat_frac):
    """Well-exposed and covered (inside the frame after alignment)."""
    return (u > GHOST_LO) & (u < sat_frac) & f.get("cover", True)


def pick_anchor(frames, sat_frac):
    """Frame with the most well-exposed pixels: the geometry and deghosting reference."""
    counts = [int(_well(_u(f), f, sat_frac)[::4, ::4].sum()) for f in frames]
    return int(np.argmax(counts))


def _proxy(f, e_ref, lo, hi):
    """2x2-binned radiance (reference units), clipped to [lo, hi] and log-compressed, for registration."""
    u = _u(f)
    h, w = u.shape[0] // 2 * 2, u.shape[1] // 2 * 2
    b = u[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    x = np.clip(b * (e_ref / f["E"]), lo, hi)
    return np.log(x).astype(np.float32)


def _subpixel(rm, r0, rp):
    """Sub-pixel offset of a phase-correlation peak (Foroosh et al. 2002): the peak is a sampled
    sinc, so the larger neighbour r1 gives d = r1 / (r1 +- r0), the root that lies in [0, 1)."""
    s, r1 = (1.0, rp) if rp >= rm else (-1.0, rm)
    if r0 <= 0 or r1 <= 0:
        return 0.0
    for d in (r1 / (r1 + r0), r1 / (r1 - r0) if r1 != r0 else 2.0):
        if 0.0 <= d < 1.0:
            return s * float(d)
    return 0.0


def estimate_shift(f, anchor, e_ref, sat_frac, max_frac=0.1):
    """Shift (dy, dx) in pixels such that f[y + dy, x + dx] ~ anchor[y, x] (sub-pixel); plus the
    correlation peak and a note."""
    k = [e_ref / g["E"] for g in (f, anchor)]
    lo, hi = max(GHOST_LO * k[0], GHOST_LO * k[1]), min(sat_frac * k[0], sat_frac * k[1])
    if not hi > lo * 1.5:
        return (0.0, 0.0), 0.0, "no common exposure range"
    a, b = _proxy(anchor, e_ref, lo, hi), _proxy(f, e_ref, lo, hi)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    fa, fb = np.fft.rfft2((a - a.mean()) * win), np.fft.rfft2((b - b.mean()) * win)
    cross = fb * np.conj(fa)
    r = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-12), s=a.shape)
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    ny, nx = r.shape
    peak = float(r[iy, ix])
    fy = _subpixel(r[(iy - 1) % ny, ix], r[iy, ix], r[(iy + 1) % ny, ix])
    fx = _subpixel(r[iy, (ix - 1) % nx], r[iy, ix], r[iy, (ix + 1) % nx])
    dy = (iy - ny if iy > ny // 2 else iy) + fy
    dx = (ix - nx if ix > nx // 2 else ix) + fx
    if abs(dy) > max_frac * ny or abs(dx) > max_frac * nx:
        return (0.0, 0.0), peak, f"shift {2 * dy:.1f},{2 * dx:.1f} px rejected (over {int(max_frac * 100)}% of the frame)"
    return (2.0 * dy, 2.0 * dx), peak, "ok"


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


def shift_frame(f, dy, dx):
    """Resample each CFA colour plane by (dy, dx) pixels; keeps the Bayer phase for any shift."""
    m = f["mosaic"]
    out = np.zeros_like(m)
    cov = np.zeros(m.shape, bool)
    for y0 in (0, 1):
        for x0 in (0, 1):
            v, c = _shift_bilinear(np.ascontiguousarray(m[y0::2, x0::2]), dy / 2.0, dx / 2.0)
            out[y0::2, x0::2] = v
            cov[y0::2, x0::2] = c
    f["mosaic"] = out
    f["cover"] = cov & f.get("cover", True)


def align(frames, anchor_idx, e_ref, sat_frac):
    """Chain registration toward the anchor (frames sorted by exposure): each frame to its aligned
    neighbour on the anchor side. Shifts are reported relative to the anchor."""
    report = {anchor_idx: {"file": frames[anchor_idx]["path"].name, "shift_yx_px": [0.0, 0.0], "anchor": True}}
    order = list(range(anchor_idx - 1, -1, -1)) + list(range(anchor_idx + 1, len(frames)))
    for k in order:
        nb = k + 1 if k < anchor_idx else k - 1                     # neighbour toward the anchor, aligned
        f = frames[k]
        target = frames[nb]
        (dy, dx), peak, note = estimate_shift(f, target, e_ref, sat_frac)
        if note != "ok" and nb != anchor_idx:                       # fall back to the anchor itself
            target = frames[anchor_idx]
            (dy, dx), peak, note2 = estimate_shift(f, target, e_ref, sat_frac)
            note = note2 if note2 == "ok" else note
        if abs(dy) > 0.05 or abs(dx) > 0.05:
            shift_frame(f, dy, dx)
        report[k] = {"file": f["path"].name, "shift_yx_px": [round(dy, 2), round(dx, 2)],
                     "registered_to": frames[nb]["path"].name, "correlation_peak": round(peak, 4), "note": note}
    return [report[k] for k in range(len(frames))]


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


def deghost_masks(frames, anchor_idx, e_ref, sat_frac, tol, b):
    """Per-pixel keep maps in [0, 1] for each frame, plus block-level stats."""
    n = len(frames)
    us = [_u(f) for f in frames]
    valid = [_well(u, f, sat_frac).astype(np.float32) for u, f in zip(us, frames)]
    xs = [u * np.float32(e_ref / f["E"]) for u, f in zip(us, frames)]
    vf = np.stack([_bsum(v, b) / (b * b) for v in valid])                  # (n, Hb, Wb)
    logE = np.log2([f["E"] for f in frames])
    dist = np.abs(logE - logE[anchor_idx])
    cand = np.where(vf >= 0.5, dist[:, None, None], np.inf)
    ref = np.where(np.isfinite(cand.min(0)), cand.argmin(0), -1)           # per-block reference frame
    keep = np.ones_like(vf)
    for i in range(n):
        for r in range(n):
            if r == i or not (ref == r).any():
                continue
            both = valid[i] * valid[r]
            c = _bsum(both, b)
            si, sr = _bsum(both * xs[i], b), _bsum(both * xs[r], b)
            d = np.abs(si - sr) / np.maximum(sr, 1e-12)
            bad = (ref == r) & (c >= 0.25 * b * b) & (d > tol)
            keep[i][bad] = 0.0
    is_ref = np.stack([ref == i for i in range(n)])
    keep = np.stack([np.where(is_ref[i], 1.0, _erode3(keep[i])) for i in range(n)])   # grow drops one block
    shape = frames[0]["mosaic"].shape
    maps = [_upsample(np.where(is_ref[i], 1.0, _box3(keep[i])), b, shape) for i in range(n)]
    dropped = (keep < 0.5) & (vf >= 0.25)
    stats = {"block_px": b, "threshold": tol, "anchor": frames[anchor_idx]["path"].name,
             "blocks_with_a_frame_dropped": int(dropped.any(0).sum()),
             "dropped_fraction": round(float(dropped.any(0).mean()), 6),
             "per_frame_dropped_fraction": {frames[i]["path"].name: round(float(dropped[i].mean()), 6)
                                            for i in range(n)}}
    return maps, dropped.any(0), stats


LOWLIGHT_MEDIAN = 0.05              # --merge auto: longest frame's median below this share of its range
LOWLIGHT_METHOD = ("exposure-weighted mean of relative radiance (w = E_i / E_ref), below-black samples "
                   "kept, saturated samples excluded; no alignment or deghosting")


def is_low_light(frames):
    f = max(frames, key=lambda f: f["E"])
    return float(np.median(_u(f))) < LOWLIGHT_MEDIAN


def lowlight_merge(frames, sat_frac):
    """Same return values as merge(), for scenes near black. u is NOT clipped at 0."""
    ref = max(frames, key=lambda f: f["E"])
    e_ref = ref["E"]
    h_ceil = e_ref / min(f["E"] for f in frames)
    num = np.zeros_like(ref["mosaic"], dtype=np.float32)
    den = np.zeros_like(num)
    best = np.zeros_like(num)
    dom = np.zeros(num.shape, np.uint8)
    for k, f in enumerate(frames):
        u = (f["mosaic"] - f["black"]) / np.maximum(f["white"] - f["black"], 1.0)
        wt = np.where(u < sat_frac, np.float32(f["E"] / e_ref), np.float32(0))
        num += wt * u * np.float32(e_ref / f["E"])
        den += wt
        better = wt > best
        best = np.where(better, wt, best)
        dom[better] = k
    merged = np.where(den > 0, num / np.maximum(den, 1e-12), h_ceil)
    merged = np.minimum(merged, h_ceil).astype(np.float32)     # negatives stay: compand adds the pedestal
    stats = {"pixels_without_usable_frame": int((den <= 0).sum()),
             "pixels_at_hdr_ceiling": int((merged >= h_ceil - 1e-6).sum())}
    return merged, ref, h_ceil, stats, dom, den <= 0


def merge(frames, sat_frac, keep=None):
    """Returns (merged radiance x in reference units, reference frame, HDR ceiling, stats, dominant frame
    index per pixel, mask of pixels without any usable frame). keep: per-frame per-pixel weights (deghost)."""
    ref = max(frames, key=lambda f: f["E"])
    short = min(frames, key=lambda f: f["E"])
    e_ref = ref["E"]
    h_ceil = e_ref / short["E"]

    num = np.zeros_like(ref["mosaic"], dtype=np.float32)
    den = np.zeros_like(num)
    num0, den0 = np.zeros_like(num), np.zeros_like(num)              # plain merge, fallback
    best = np.zeros_like(num)
    dom = np.full(num.shape, frames.index(short), np.uint8)       # frame with the largest weight
    x_short = None
    for k, f in enumerate(frames):
        u = _u(f)
        x = u * np.float32(e_ref / f["E"])
        hat = np.where(u < sat_frac, 1.0 - np.abs(2.0 * u - 1.0), 0.0).astype(np.float32)
        wt = hat * np.float32(f["E"] / e_ref) * f.get("cover", True)
        num0 += wt * x
        den0 += wt
        if keep is not None:
            wt = wt * keep[k]
        num += wt * x
        den += wt
        better = wt > best
        best = np.where(better, wt, best)
        dom[better] = k
        if f is short:
            x_short = x

    merged = np.where(den > 1e-6, num / np.maximum(den, 1e-12),
                      np.where(den0 > 0, num0 / np.maximum(den0, 1e-12), x_short))
    merged = np.clip(merged, 0.0, h_ceil).astype(np.float32)
    stats = {
        "pixels_without_usable_frame": int((den0 <= 0).sum()),
        "pixels_at_hdr_ceiling": int((merged >= h_ceil - 1e-6).sum()),
    }
    if keep is not None:
        stats["pixels_deghost_fell_back_to_plain_merge"] = int(((den <= 1e-6) & (den0 > 0)).sum())
    return merged, ref, h_ceil, stats, dom, den0 <= 0


# ----------------------------------------------------------------------------------------
# Artifact check + thumbnail
# ----------------------------------------------------------------------------------------
CLEAN_FRACTION = 0.005              # verdict "clean" when <= 0.5% of the compared blocks are flagged
PALETTE = [(70, 130, 255), (60, 200, 110), (255, 165, 40), (220, 80, 220), (240, 70, 70), (40, 210, 210)]


MIN_CHECK_BLOCK = 8                 # >= 64 samples per block: averages sensor noise well below 10%


def block_size(w, target=640):
    """Even block edge so the block grid is about `target` wide (the thumbnail panel width)."""
    return max(2, 2 * int(np.ceil(w / (2.0 * target))))


def artifact_check(frames, merged, ref, sat_frac, threshold, b, keep=None):
    """Per b x b block: max over frames of |mean(x_i) - mean(merged)| / mean(merged), using only the
    pixels where frame i is well exposed and used by the merge (keep >= 0.5).
    Returns (stats, disagreement map, blocks compared mask)."""
    e_ref = ref["E"]
    dis = None
    n_valid = None
    for k, f in enumerate(frames):
        u = _u(f)
        x = u * np.float32(e_ref / f["E"])
        valid = _well(u, f, sat_frac)
        if keep is not None:
            valid = valid & (keep[k] >= 0.5)
        valid = valid.astype(np.float32)
        cnt = _bsum(valid, b)
        xs, ms = _bsum(valid * x, b), _bsum(valid * merged, b)
        ok = (cnt >= 0.5 * b * b) & (ms > 0)
        d = np.where(ok, np.abs(xs - ms) / np.maximum(ms, 1e-12), 0.0)
        dis = d if dis is None else np.maximum(dis, d)
        n_valid = ok.astype(np.int32) if n_valid is None else n_valid + ok
    compared = n_valid >= 2                                     # blocks where 2+ frames overlap
    flagged = compared & (dis > threshold)
    n = int(compared.sum())
    frac = float(flagged.sum()) / n if n else 0.0
    stats = {
        "method": f"{b}x{b}-pixel blocks; frames well exposed ({GHOST_LO:g} < u < {sat_frac:g}) and used by the "
                  "merge there, scaled to reference units and compared with the merge; flagged when the "
                  "relative difference exceeds the threshold",
        "block_px": b, "threshold": threshold,
        "blocks_compared": n, "blocks_flagged": int(flagged.sum()), "flagged_fraction": round(frac, 6),
        "max_disagreement": round(float(dis[compared].max()), 4) if n else None,
        "verdict": "no overlap between frames to compare" if not n else
                   ("clean" if frac <= CLEAN_FRACTION else "check: possible ghosting / seams (red in thumbnail)"),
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


def _wb_gains(ref, rgb_lin):
    neutral = d2a._lookup(ref["info"]["tiff"], ref["info"]["raw_ifd"], 50728)
    try:
        n = np.asarray([float(v) for v in neutral][:3])
        if n.size == 3 and np.all(n > 0):
            g = 1.0 / n
            return g / g[1], "AsShotNeutral"
    except (TypeError, ValueError):
        pass
    m = rgb_lin.reshape(-1, 3).mean(0) + 1e-9
    return m[1] / m, "grey world"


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
    gains, wb_src = _wb_gains(ref, hdr_rgb)

    def to8(v):
        return (np.clip(v, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)

    # A: the longest frame alone, highlights clip at its white
    pa = to8(np.minimum(ref_rgb * gains, 1.0))
    # B: HDR merge, extended Reinhard on luminance, white = HDR ceiling
    rgb = hdr_rgb * gains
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
    extra = f"; motion removed in {100 * dropped.mean():.1f}% of the frame" if dropped is not None else ""
    dr.text((pad, 25), f"Ghost check: {v}  ({100 * check['flagged_fraction']:.2f}% of {check['blocks_compared']} "
                       f"compared blocks differ by more than {100 * th:g}%{extra})", fill=vcol, font=small)
    evs = [np.log2(f["E"] / ref["E"]) for f in frames]
    panels = [(pa, "Longest frame alone (highlights clip)"),
              (pb, f"HDR merge, tone-mapped ({wb_src} WB, camera RGB)"),
              (pc, "Frame used:"),
              (pd, "Ghost check: red = frames disagree" + (", yellow = motion removed" if dropped is not None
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
    ap.add_argument("--merge", choices=("auto", "standard", "lowlight"), default="auto",
                    help="auto (default): lowlight when the longest frame is near black, else standard")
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

    frames = [load_frame(p, "active") for p in paths]
    check_group(frames)
    frames.sort(key=lambda f: f["E"])
    for f in frames:
        print(f"  {f['path'].name}: t={f['t']:.6g}s ISO={f['iso']:g} white={f['white']:g}")

    e_ref = max(f["E"] for f in frames)
    anchor = pick_anchor(frames, a.sat_frac)
    b = block_size(frames[0]["mosaic"].shape[1])                # thumbnail grid
    bc = b * int(np.ceil(MIN_CHECK_BLOCK / b))                  # check / deghost grid: a multiple of it, >= 8 px
    extra = {}
    low = a.merge == "lowlight" or (a.merge == "auto" and is_low_light(frames))
    if low:
        a.no_align = a.no_deghost = True
        extra["method"] = LOWLIGHT_METHOD
        print("low-light merge: exposure-weighted mean, no alignment or deghosting (keep the phone still)")
    if not a.no_align:
        areport = align(frames, anchor, e_ref, a.sat_frac)
        extra["alignment"] = {"anchor": frames[anchor]["path"].name, "method": "chained phase correlation "
                              "(2x2-binned log radiance in the common range, sub-pixel), per-CFA-plane bilinear "
                              "resampling", "frames": areport}
        print("alignment to " + frames[anchor]["path"].name + ": " + ", ".join(
            f"{r['file']} {r['shift_yx_px'][0]:+.1f},{r['shift_yx_px'][1]:+.1f} px" + ("" if r.get("note", "ok") == "ok"
                                                                            else f" ({r['note']})")
            for r in areport if not r.get("anchor")))
    keep, dropped, dstats = None, None, None
    if not a.no_deghost:
        keep, dropped, dstats = deghost_masks(frames, anchor, e_ref, a.sat_frac, a.ghost_threshold, bc)
        extra["deghost"] = dstats
        print(f"deghosting: a frame was dropped for motion in {100 * dstats['dropped_fraction']:.1f}% of the frame")

    merged, ref, h_ceil, mstats, dom, no_frame = (lowlight_merge(frames, a.sat_frac) if low
                                                  else merge(frames, a.sat_frac, keep))
    codes, comp = compand(merged, ref, h_ceil, a.compand_bits)
    name = a.name or (ref["path"].stem + "_hdr")
    out_dir = Path(a.out_dir)
    check, dis, compared = artifact_check(frames, merged, ref, a.sat_frac, a.ghost_threshold, bc, keep)
    if low:
        check["verdict"] = "not reliable in low light"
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
