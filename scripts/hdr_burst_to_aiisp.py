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
               + hdr_burst block (per-frame exposure/ISO/SHA-256, merge parameters, knee table)

Method
  1. Metadata per frame: ExposureTime t_i, ISO_i, black level 2x2, white level, CFA, sensor model.
  2. Relative exposure E_i = t_i * ISO_i. Reference = longest exposure (cleanest shadows).
  3. Radiance in reference units:  u_i = (code - black) / (white - black)   (per frame, 0..1)
                                   x_i = u_i * E_ref / E_i                 (x = 1 at ref white)
  4. Weighted merge per pixel: w_i = (1 - |2 u_i - 1|) * E_i / E_ref, zero for u_i >= --sat-frac
     (saturated), x = sum(w x) / sum(w). Where no frame is usable, the shortest frame is used.
     HDR ceiling = E_ref / E_shortest (the brightest value the shortest frame can still record).
  5. Compand into the reference frame's DN units, pedestal included (efficient-isp convention):
         P = black * 2^(bits - adc_bits)        pedestal of a companded frame scales with its depth
         L = P + x * (white - black)            black added BEFORE companding -> black_domain "lin"
     Codes up to the reference white (P + white - black) are identity, codes above it hold the HDR
     range compressed linearly into [.., 2^bits - 1]. Knee table: (code, linear) pairs with the
     pedestal included, as isp_decomp's SensorSpec and decompand.py read them. Decompanding is
     then  linear = D(code) - P  (efficient-isp: black_domain "lin"; decompand.py: its default).

Limitations: no frame alignment (handheld bursts will ghost on moving content) and no per-frame
lens-shading / noise correction. The output is one exposure's worth of DN with an extended,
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


def merge(frames, sat_frac):
    """Returns (merged radiance x in reference units, reference frame, HDR ceiling, stats)."""
    ref = max(frames, key=lambda f: f["E"])
    short = min(frames, key=lambda f: f["E"])
    e_ref = ref["E"]
    h_ceil = e_ref / short["E"]

    num = np.zeros_like(ref["mosaic"], dtype=np.float32)
    den = np.zeros_like(num)
    x_short = None
    for f in frames:
        span = np.maximum(f["white"] - f["black"], 1.0).astype(np.float32)
        u = np.clip((f["mosaic"] - f["black"]) / span, 0.0, 1.0)
        x = u * np.float32(e_ref / f["E"])
        hat = np.where(u < sat_frac, 1.0 - np.abs(2.0 * u - 1.0), 0.0).astype(np.float32)
        wt = hat * np.float32(f["E"] / e_ref)
        num += wt * x
        den += wt
        if f is short:
            x_short = x

    merged = np.where(den > 0, num / np.maximum(den, 1e-12), x_short)
    merged = np.clip(merged, 0.0, h_ceil).astype(np.float32)
    stats = {
        "pixels_without_usable_frame": int((den <= 0).sum()),
        "pixels_at_hdr_ceiling": int((merged >= h_ceil - 1e-6).sum()),
    }
    return merged, ref, h_ceil, stats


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


def build_outputs(codes, comp, frames, ref, h_ceil, merge_stats, sat_frac, out_dir, name):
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

    merged, ref, h_ceil, mstats = merge(frames, a.sat_frac)
    codes, comp = compand(merged, ref, h_ceil, a.compand_bits)
    name = a.name or (ref["path"].stem + "_hdr")
    raw_path, json_path = build_outputs(codes, comp, frames, ref, h_ceil, mstats, a.sat_frac,
                                        Path(a.out_dir), name)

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


if __name__ == "__main__":
    main()
