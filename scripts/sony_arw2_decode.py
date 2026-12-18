#!/usr/bin/env python3
"""
sony_arw2_decode.py - Transparent, step-by-step decoder for Sony "Compressed RAW"
(ARW 2.x, a.k.a. cRAW; TIFF Compression = 32767, SonyRawFileType = 2), in plain numpy.

It reproduces LibRaw's sony_arw2_load_raw() exactly, but keeps every intermediate
stage so you can see what the camera actually stored.

The format (one row = raw_width bytes = 8 bits per pixel on disk):

  Each row is cut into 32-pixel spans. A span is stored as two 16-byte (128-bit)
  little-endian blocks: block A = the 16 even columns, block B = the 16 odd columns
  (so each block holds 16 pixels of ONE colour of the Bayer row).

  128-bit block layout (bit 0 = LSB of byte 0):
      bits   0..10   max    (11 bits)  largest value in the block
      bits  11..21   min    (11 bits)  smallest value in the block
      bits  22..25   imax   ( 4 bits)  position (0..15) of the max pixel
      bits  26..29   imin   ( 4 bits)  position (0..15) of the min pixel
      bits  30..127  14 x 7-bit deltas, one per remaining position, in order

  Reconstruction of the 11-bit code for each of the 16 positions:
      sh = number of k in 0..3 with (0x80 << k) <= max - min      (shift 0..4)
      pos == imax -> max ;  pos == imin -> min
      else        -> min + (delta << sh), clipped to 2047
  => LOSSY when sh > 0: the low `sh` bits of every non-extreme pixel are dropped.

  Companding: the 11-bit code is then expanded to linear sensor units with the tone
  curve stored in SubIFD tag 0x7010 (SonyToneCurve), 4 knots:
      knots = [0, t0>>2, t1>>2, t2>>2, t3>>2, 4095]
      curve[0] = 0; segment i (i = 0..4) has slope 2**i:
          curve[j] = curve[j-1] + 2**i   for knots[i] < j <= knots[i+1]
      linear = curve[code << 1]
  i.e. a 5-segment piecewise-linear curve with slopes 1, 2, 4, 8, 16 (finer steps in
  the shadows, coarser in the highlights). BlackLevel (0x7310) and WhiteLevel (50717)
  apply to the LINEAR values.

Usage
  python sony_arw2_decode.py photo.ARW                # decode + save stages
  python sony_arw2_decode.py photo.ARW --compare      # also check against rawpy/LibRaw
Outputs (next to the input, or --out-dir)
  <name>_arw2_linear.npy   uint16 linear mosaic (raw_height x raw_width, == LibRaw raw_image)
  <name>_arw2_codes.npy    uint16 11-bit companded codes, before the tone curve
  <name>_arw2_shift.npy    uint8  per-block shift `sh` (0 = lossless block), (rows, blocks)
  <name>_arw2_curve.npy    uint16 LUT: linear = lut[code], code 0..2047
  <name>_arw2_info.json    parameters read from the file
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

_TSZ = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
_TFMT = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 13: "I"}


def _ifd(buf, e, off):
    """Return {tag: list_of_values} for integer-typed tags of one IFD."""
    out = {}
    (n,) = struct.unpack_from(e + "H", buf, off)
    for k in range(n):
        p = off + 2 + 12 * k
        tag, typ, cnt = struct.unpack_from(e + "HHI", buf, p)
        if typ not in _TFMT:
            continue
        size = _TSZ[typ] * cnt
        vo = p + 8 if size <= 4 else struct.unpack_from(e + "I", buf, p + 8)[0]
        if vo + size <= len(buf):
            out[tag] = list(struct.unpack_from(e + str(cnt) + _TFMT[typ], buf, vo))
    return out


def find_raw_ifd(buf):
    e = {b"II": "<", b"MM": ">"}[buf[:2]]
    (off0,) = struct.unpack_from(e + "I", buf, 4)
    ifds = [_ifd(buf, e, off0)]
    for so in ifds[0].get(330, []):
        ifds.append(_ifd(buf, e, so))
    raw = [d for d in ifds if d.get(262, [0])[0] == 32803]
    if not raw:
        raise ValueError("no CFA (raw) IFD found")
    return raw[0]


def build_curve(tone):
    """LibRaw's construction of the Sony companding curve from tag 0x7010."""
    curve = np.arange(0x10000, dtype=np.int64)          # identity outside 0..4095
    knots = [0] + [(v >> 2) & 0xFFF for v in tone] + [4095]
    for i in range(5):
        for j in range(knots[i] + 1, knots[i + 1] + 1):
            curve[j] = curve[j - 1] + (1 << i)
    return curve, knots


def decode_rows(rows, curve):
    """rows: uint8 array (n_rows, raw_width). Returns (linear, codes, shift)."""
    nr, w = rows.shape
    nblk = w // 16
    # pad 2 bytes so the 16-bit reads at the end of a block behave like LibRaw's buffer
    padded = np.zeros((nr, nblk * 16 + 2), np.uint8)
    padded[:, :nblk * 16] = rows[:, :nblk * 16]
    win = np.lib.stride_tricks.sliding_window_view(padded, 18, axis=1)[:, ::16][:, :nblk]
    win = win.astype(np.uint32)                                       # (nr, nblk, 18)

    head = win[..., 0] | win[..., 1] << 8 | win[..., 2] << 16 | win[..., 3] << 24
    vmax = (head & 0x7FF).astype(np.int32)
    vmin = (head >> 11 & 0x7FF).astype(np.int32)
    imax = (head >> 22 & 0xF).astype(np.int32)
    imin = (head >> 26 & 0xF).astype(np.int32)
    diff = vmax - vmin
    sh = sum(((0x80 << k) <= diff).astype(np.int32) for k in range(4))

    # the 7-bit deltas, read exactly like LibRaw: 16-bit LE word at byte bit>>3, >> (bit&7)
    deltas = []
    for d in range(15):                # 15th one only used if imax == imin (degenerate)
        bit = 30 + 7 * d
        k, s = bit >> 3, bit & 7
        deltas.append(((win[..., k] | win[..., k + 1] << 8) >> s & 0x7F).astype(np.int32))
    deltas = np.stack(deltas, -1)                                    # (nr, nblk, 15)

    pos = np.arange(16)[None, None, :]
    imx, imn = imax[..., None], imin[..., None]
    di = pos - (imx < pos) - (imn < pos) + ((imx == imn) & (imx < pos))
    di = np.clip(di, 0, 14)
    dval = np.take_along_axis(deltas, di, axis=-1)
    code = np.minimum((dval << sh[..., None]) + vmin[..., None], 0x7FF)
    code = np.where(pos == imn, vmin[..., None], code)
    code = np.where(pos == imx, vmax[..., None], code)              # imax wins, as in LibRaw

    # scatter: block j -> span j//2, parity j%2, columns span*32 + parity + 2*i
    codes = np.zeros((nr, w), np.uint16)
    j = np.arange(nblk)
    start = (j // 2) * 32 + (j % 2)
    valid = start < w - 30                                           # LibRaw loop condition
    cols = start[valid, None] + 2 * np.arange(16)[None, :]
    codes[:, cols.ravel()] = code[:, valid, :].reshape(nr, -1)
    linear = curve[codes.astype(np.int64) << 1].astype(np.uint16)
    covered = np.zeros(w, bool)
    covered[cols.ravel()] = True
    linear[:, ~covered] = 0
    return linear, codes, sh.astype(np.uint8)


def decode_file(path, chunk=256):
    buf = Path(path).read_bytes()
    d = find_raw_ifd(buf)
    comp = d.get(259, [None])[0]
    w, h = d[256][0], d[257][0]
    off, nbytes = d[273][0], sum(d[279])
    info = {
        "compression": comp,
        "SonyRawFileType_0x7000": d.get(0x7000, [None])[0],
        "raw_width": w, "raw_height": h, "bits_per_sample_tag": d.get(258, [None])[0],
        "strip_offset": off, "stored_bytes": nbytes,
        "bytes_per_pixel_on_disk": nbytes / (w * h),
        "SonyToneCurve_0x7010": d.get(0x7010),
        "BlackLevel_0x7310": d.get(0x7310), "WhiteLevel_50717": d.get(50717),
        "WB_RGGBLevels_0x7313": d.get(0x7313),
    }
    if comp != 32767 or nbytes != w * h:
        raise ValueError(f"not Sony compressed RAW (Compression={comp}, stored={nbytes} bytes "
                         f"for {w}x{h} pixels; this decoder needs exactly 1 byte/pixel)")
    if 0x7010 not in d:
        raise ValueError("SonyToneCurve (0x7010) missing")
    curve, knots = build_curve(d[0x7010])
    info["curve_knots_11bit"] = [k // 2 for k in knots]
    info["curve_knots_index"] = knots
    info["curve_slopes"] = [1, 2, 4, 8, 16]
    info["linear_max"] = int(curve[4094])

    data = np.frombuffer(buf, np.uint8, count=w * h, offset=off).reshape(h, w)
    lin = np.zeros((h, w), np.uint16)
    codes = np.zeros((h, w), np.uint16)
    shift = np.zeros((h, w // 16), np.uint8)
    for r in range(0, h, chunk):
        a, b, c = decode_rows(data[r:r + chunk], curve)
        lin[r:r + chunk], codes[r:r + chunk], shift[r:r + chunk] = a, b, c
    lut = curve[np.arange(2048) << 1].astype(np.uint16)
    hist = np.bincount(shift.ravel(), minlength=5)
    info["blocks_by_shift"] = {f"sh={k}": int(v) for k, v in enumerate(hist)}
    info["lossless_block_fraction"] = float(hist[0] / hist.sum())
    return lin, codes, shift, lut, info


def main():
    ap = argparse.ArgumentParser(description="Decode Sony ARW2 compressed RAW step by step.")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out-dir")
    ap.add_argument("--compare", action="store_true", help="compare with rawpy (LibRaw)")
    args = ap.parse_args()
    bad = 0
    for p in args.inputs:
        p = Path(p)
        out = Path(args.out_dir) if args.out_dir else p.parent
        out.mkdir(parents=True, exist_ok=True)
        stem = out / p.stem
        try:
            lin, codes, shift, lut, info = decode_file(p)
        except Exception as ex:
            bad += 1
            print(f"ERROR {p}: {ex}", file=sys.stderr)
            continue
        np.save(f"{stem}_arw2_linear.npy", lin)
        np.save(f"{stem}_arw2_codes.npy", codes)
        np.save(f"{stem}_arw2_shift.npy", shift)
        np.save(f"{stem}_arw2_curve.npy", lut)
        if args.compare:
            try:
                import rawpy
                with rawpy.imread(str(p)) as r:
                    ref = r.raw_image.copy()
                same = ref.shape == lin.shape and np.array_equal(ref, lin)
                info["matches_libraw"] = bool(same)
                if not same and ref.shape == lin.shape:
                    info["pixels_different"] = int((ref != lin).sum())
            except Exception as ex:
                info["compare_error"] = str(ex)
        with open(f"{stem}_arw2_info.json", "w") as f:
            json.dump(info, f, indent=2)
        print(f"{p.name}: {info['raw_width']}x{info['raw_height']}, "
              f"{info['bytes_per_pixel_on_disk']:.3f} B/px, knots(11-bit)="
              f"{info['curve_knots_11bit']}, linear max={info['linear_max']}, "
              f"lossless blocks={info['lossless_block_fraction']:.1%}"
              + (f", matches LibRaw: {info.get('matches_libraw')}" if args.compare else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
