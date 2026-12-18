#!/usr/bin/env python3
"""
decompand.py - Black level, decompanding (piecewise-linear knee points) and gamma tone
mapping for a headerless Bayer .raw file, e.g. the mosaic written by extract_bayer.py.

Pipeline (each stage works per pixel on the CFA mosaic; no demosaicing, no white balance):

  1. read       input codes, uint16 little-endian, 0 .. 2**input_bitdepth - 1
  2. decompand  piecewise-linear expansion through the knee points
                  linear = interp(code, [x0, x1, ...], [y0, y1, ...])
                then rounded and clipped to 0 .. 2**decompanded_bitdepth - 1.
                No knee points = identity (data already linear).
  3. black      subtract the black level (1 value, or 4 values for the 2x2 CFA
                positions), clip at 0. Applied to the DECOMPANDED values by default
                (use --black-before-decompand if your black level is a code-domain pedestal).
  4. tone map   v = (pixel) / (white_level - black)   -> clipped to 0..1
                out = round(v ** (1 / gamma) * (2**output_bitdepth - 1))
                gamma = 1 gives a plain linear rescale.

Output: headerless row-major little-endian .raw: uint8 if output_bitdepth <= 8,
otherwise uint16; plus a small JSON with every parameter used and clipping statistics.

Parameters come from the command line, or from extract_bayer.py's <name>_meta.json
(--meta). Values given on the command line override the JSON.

Examples
  # everything (size, bit depths, knee points, black, white) from extract_bayer's JSON:
  python decompand.py --meta free001_meta.json --output-bitdepth 8 --gamma 2.2

  # fully manual:
  python decompand.py free001_4692x3132_RGrGbB.raw --width 4692 --height 3132 \\
      --input-bitdepth 11 --decompanded-bitdepth 15 --output-bitdepth 10 \\
      --kneepoints "0:0,1000:2000,1300:3200,1612.5:5700,1762.5:8100,2047.5:17220" \\
      --black-level 512 --white-level 16380 --gamma 2.2

  # an already-linear file (NEF/ORF/RAF/DNG): no knee points, just black + tone map
  python decompand.py --meta DSC0001_meta.json --output-bitdepth 8 --gamma 2.2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def parse_kneepoints(text):
    """'x0:y0,x1:y1,...'  ->  [[x0, y0], [x1, y1], ...]"""
    pts = []
    for item in text.replace(" ", "").split(","):
        if item:
            x, y = item.split(":")
            pts.append([float(x), float(y)])
    return pts


def parse_black(text):
    vals = [float(v) for v in str(text).replace(" ", "").split(",") if v != ""]
    if len(vals) not in (1, 4):
        raise ValueError("--black-level takes 1 value or 4 values (2x2 CFA positions, "
                         "row-major: top-left, top-right, bottom-left, bottom-right)")
    return vals


def black_map(black, h, w):
    """Per-pixel black level for a 2x2 CFA tile (or a single value)."""
    b = np.asarray(black, dtype=np.float64)
    if b.size == 1:
        return np.full((h, w), b.item())
    return np.tile(b.reshape(2, 2), (h // 2 + 1, w // 2 + 1))[:h, :w]


def load_meta(path):
    m = json.loads(Path(path).read_text())
    d = m.get("decompand", {})
    p = {
        "width": m.get("width"),
        "height": m.get("height"),
        "input_bitdepth": d.get("input_bitdepth"),
        "decompanded_bitdepth": d.get("suggested_decompanded_bitdepth") or d.get("input_bitdepth"),
        "kneepoints": d.get("kneepoints"),
        "black_level": [v for row in d.get("black_level_2x2", m.get("black_level_2x2", [[0]]))
                        for v in (row if isinstance(row, list) else [row])],
        "white_level": d.get("white_level", m.get("white_level")),
        "cfa_pattern": m.get("cfa_pattern"),
        "pixel_domain": m.get("pixel_domain"),
    }
    raw = m.get("raw_file")
    if raw:
        p["input"] = str(Path(path).parent / raw)
    return p


def run(p):
    w, h = int(p["width"]), int(p["height"])
    ib, db, ob = int(p["input_bitdepth"]), int(p["decompanded_bitdepth"]), int(p["output_bitdepth"])
    if not (1 <= ib <= 16 and 1 <= db <= 32 and 1 <= ob <= 16):
        raise ValueError("bit depths: input 1..16, decompanded 1..32, output 1..16")
    gamma = float(p["gamma"])
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    stats = {}

    # 1. read
    src = Path(p["input"])
    n = src.stat().st_size
    if n != w * h * 2:
        raise ValueError(f"{src.name}: {n} bytes, expected {w}x{h}x2 = {w * h * 2} "
                         f"(headerless uint16 little-endian)")
    code = np.fromfile(src, dtype="<u2").reshape(h, w).astype(np.int64)
    in_max = (1 << ib) - 1
    stats["input_min"], stats["input_max"] = int(code.min()), int(code.max())
    stats["input_above_bitdepth"] = int((code > in_max).sum())
    code = np.minimum(code, in_max)

    blk = black_map(p["black_level"], h, w)

    # (optional) black as a code-domain pedestal
    if p.get("black_before_decompand"):
        code = np.maximum(code - blk, 0)

    # 2. decompand
    dec_max = (1 << db) - 1
    kp = p.get("kneepoints")
    if kp:
        kp = np.asarray(kp, dtype=np.float64)
        if kp.ndim != 2 or kp.shape[1] != 2 or len(kp) < 2:
            raise ValueError("knee points must be >= 2 pairs x:y")
        if np.any(np.diff(kp[:, 0]) <= 0):
            raise ValueError("knee point x values must be strictly increasing")
        stats["input_outside_kneepoints"] = int(((code < kp[0, 0]) | (code > kp[-1, 0])).sum())
        lin = np.interp(code, kp[:, 0], kp[:, 1])          # clamps outside the first/last knee
        lin = np.rint(lin).astype(np.int64)
    else:
        lin = code.astype(np.int64)
    stats["decompanded_clipped"] = int((lin > dec_max).sum())
    lin = np.clip(lin, 0, dec_max)
    stats["decompanded_min"], stats["decompanded_max"] = int(lin.min()), int(lin.max())

    # 3. black level (decompanded domain unless done above)
    if not p.get("black_before_decompand"):
        lin_b = np.maximum(lin - blk, 0)
    else:
        lin_b = lin.astype(np.float64)
        blk = np.zeros_like(blk)                            # already removed
    stats["black_clipped_to_zero"] = int((lin_b <= 0).sum())

    # 4. tone map
    white = float(p["white_level"]) if p.get("white_level") is not None else float(dec_max)
    rng = white - blk
    if np.any(rng <= 0):
        raise ValueError(f"white level {white} must be above the black level")
    v = np.clip(lin_b / rng, 0.0, 1.0)
    stats["above_white"] = int((lin_b >= rng).sum())
    out_max = (1 << ob) - 1
    out = np.rint(np.power(v, 1.0 / gamma) * out_max)
    out_dtype = "u1" if ob <= 8 else "<u2"
    out = out.astype(out_dtype)

    # write
    stem = Path(p["output"]) if p.get("output") else src.with_name(
        src.name[:-4] + f"_tonemapped_{w}x{h}_{ob}bit" + (".raw" if ob > 8 else "_u8.raw"))
    stem.parent.mkdir(parents=True, exist_ok=True)
    out.tofile(stem)
    written = {"tonemapped": {"file": stem.name, "width": w, "height": h,
                              "dtype": "uint8" if ob <= 8 else "uint16",
                              "byte_order": "little-endian", "header_bytes": 0,
                              "bytes": int(out.nbytes)}}
    if p.get("save_intermediates"):
        idt = "<u2" if db <= 16 else "<u4"
        for key, arr in (("decompanded", lin), ("black_subtracted", np.rint(lin_b))):
            f = stem.with_name(stem.name.replace(".raw", f"_{key}.raw"))
            a = arr.astype(idt)
            a.tofile(f)
            written[key] = {"file": f.name, "width": w, "height": h,
                            "dtype": "uint16" if db <= 16 else "uint32",
                            "byte_order": "little-endian", "header_bytes": 0,
                            "bytes": int(a.nbytes)}

    report = {
        "input": src.name, "width": w, "height": h,
        "input_bitdepth": ib, "decompanded_bitdepth": db, "output_bitdepth": ob,
        "kneepoints": kp.tolist() if isinstance(kp, np.ndarray) else None,
        "black_level": list(map(float, np.atleast_1d(p["black_level"]))),
        "black_domain": "input codes" if p.get("black_before_decompand") else "decompanded",
        "white_level": white, "gamma": gamma,
        "formula": "out = round(clip((decompand(code) - black) / (white - black), 0, 1) "
                   "** (1/gamma) * (2**output_bitdepth - 1))",
        "cfa_pattern": p.get("cfa_pattern"), "stats": stats, "files": written,
    }
    with open(stem.with_name(stem.name[:-4] + ".json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser(
        description="Black level + decompanding (knee points) + gamma tone mapping for a "
                    "headerless Bayer .raw file.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("Examples")[1])
    ap.add_argument("input", nargs="?", help="headerless uint16 LE .raw (optional with --meta)")
    ap.add_argument("--meta", help="extract_bayer.py _meta.json: supplies every parameter below")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--input-bitdepth", type=int, help="bits of the stored (companded) codes")
    ap.add_argument("--decompanded-bitdepth", type=int,
                    help="bits after decompanding; results are clipped to this")
    ap.add_argument("--output-bitdepth", type=int, required=True,
                    help="bits of the tone-mapped output (<=8 -> uint8 file, else uint16)")
    ap.add_argument("--kneepoints", help='"x0:y0,x1:y1,..." input code -> linear value; '
                                         'omit (and no --meta) for already-linear data')
    ap.add_argument("--no-kneepoints", action="store_true",
                    help="ignore knee points from --meta (treat input as linear)")
    ap.add_argument("--black-level", help="1 value, or 4 values for the 2x2 CFA positions")
    ap.add_argument("--black-before-decompand", action="store_true",
                    help="subtract the black level from the input codes instead of after "
                         "decompanding")
    ap.add_argument("--white-level", type=float,
                    help="saturation level after decompanding (default: 2**decompanded_bitdepth-1)")
    ap.add_argument("--gamma", type=float, required=True, help="tone-map gamma (1 = linear)")
    ap.add_argument("--save-intermediates", action="store_true",
                    help="also write the decompanded and black-subtracted mosaics")
    ap.add_argument("-o", "--output", help="output .raw path")
    a = ap.parse_args()

    p = load_meta(a.meta) if a.meta else {}
    over = {"input": a.input, "width": a.width, "height": a.height,
            "input_bitdepth": a.input_bitdepth, "decompanded_bitdepth": a.decompanded_bitdepth,
            "white_level": a.white_level, "output": a.output}
    p.update({k: v for k, v in over.items() if v is not None})
    if a.kneepoints:
        p["kneepoints"] = parse_kneepoints(a.kneepoints)
    if a.no_kneepoints:
        p["kneepoints"] = None
    if a.black_level is not None:
        p["black_level"] = parse_black(a.black_level)
    p.setdefault("black_level", [0.0])
    p.update(output_bitdepth=a.output_bitdepth, gamma=a.gamma,
             black_before_decompand=a.black_before_decompand,
             save_intermediates=a.save_intermediates)
    if p.get("decompanded_bitdepth") is None and p.get("input_bitdepth") is not None:
        p["decompanded_bitdepth"] = p["input_bitdepth"]
    missing = [k for k in ("input", "width", "height", "input_bitdepth", "decompanded_bitdepth")
               if p.get(k) is None]
    if missing:
        ap.error("missing: " + ", ".join("--" + k.replace("_", "-") for k in missing)
                 + " (or use --meta)")
    try:
        r = run(p)
    except Exception as ex:
        sys.exit(f"ERROR: {ex}")
    s = r["stats"]
    print(f"{r['input']}: {r['width']}x{r['height']}  {r['input_bitdepth']}-bit -> "
          f"{r['decompanded_bitdepth']}-bit linear -> {r['output_bitdepth']}-bit (gamma {r['gamma']})")
    print(f"  decompanded range [{s['decompanded_min']}, {s['decompanded_max']}]  "
          f"black={r['black_level']}  white={r['white_level']}")
    print(f"  clipped: decompand={s['decompanded_clipped']}  above white={s['above_white']}  "
          f"below black={s['black_clipped_to_zero']}")
    for v in r["files"].values():
        print(f"  wrote {v['file']} ({v['dtype']}, {v['bytes']:,} bytes)")


if __name__ == "__main__":
    main()
