#!/usr/bin/env python3
"""
extract_bayer.py - Extract the raw sensor mosaic, the embedded JPEG and all metadata
from camera raw files: DNG (e.g. Samsung Galaxy S24 Pro mode / Open Camera),
Sony ARW, Fujifilm RAF, Olympus ORF and Nikon NEF (any other format LibRaw reads,
e.g. CR2/CR3/RW2/PEF, also goes through the same path).

Nothing is demosaiced, white balanced or otherwise processed: the mosaic is written
exactly as stored in the file (black level NOT subtracted unless you ask for --normalize).

  DNG                 rawpy first; falls back to reading the DNG tags directly with
                      tifffile (+imagecodecs) if LibRaw cannot decode the file.
  ARW / ORF / NEF     rawpy (LibRaw) -> Bayer mosaic.
  RAF                 rawpy (LibRaw) -> X-Trans mosaic (6x6 colour filter, NOT Bayer).
  Sony cRAW (ARW)     built-in numpy decoder (bit-exact with LibRaw, checked on every
                      file) -> 11-bit companded codes + the camera's knee points.

Install:  pip install -U rawpy numpy tifffile imagecodecs
Optional: exiftool on PATH adds a complete exiftool dump (MakerNotes etc.) to the JSON.

Every file yields up to three independent results; if one fails (e.g. a compression
LibRaw cannot decode) the others are still written and the failure is reported.

Outputs (written to --out-dir, default: next to the input file) - exactly three:
  <name>_<W>x<H>_<CFA>.raw  the Bayer mosaic: HEADERLESS, row-major, little-endian uint16,
                            W*H*2 bytes. Area chosen with --crop (default: visible).
                            Values: Sony Compressed RAW -> the 11-bit COMPANDED codes as
                            stored by the camera; every other format -> linear values as
                            decoded (black level not subtracted, nothing else applied).
  <name>_meta.json          CFA pattern, black/white level, the "decompand" block (input
                            bit depth, knee points, levels) read by decompand.py, plus every
                            EXIF/GPS/DNG tag stored in the file, verbatim
  <name>_preview.jpg        largest embedded JPEG (unless --no-jpeg), bit-exact

Black-level subtraction, decompanding and tone mapping are done by decompand.py.

Usage
  python extract_bayer.py photo.dng
  python extract_bayer.py DSC0001.NEF DSC0002.ARW DSCF0003.RAF P0004.ORF
  python extract_bayer.py C:\\photos\\raws                 # every raw file in a folder
  python extract_bayer.py C:\\photos -r --out-dir out    # include sub-folders
  python extract_bayer.py "*.NEF" "*.ARW"                   # wildcards (quoted) work on Windows too
  python extract_bayer.py free001.ARW --crop default    # camera's final image area
  python extract_bayer.py photo.nef --info        # diagnose a file that will not decode
"""

import argparse
import glob
import hashlib
import json
import mmap
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

COLOR_NAMES = {0: "R", 1: "G", 2: "B"}  # DNG CFAPattern codes


# --------------------------------------------------------------------------
# Backend 1: rawpy (LibRaw)
# --------------------------------------------------------------------------
def read_with_rawpy(path):
    try:
        import rawpy
    except ImportError as e:
        raise ImportError("rawpy is required for this file type: pip install rawpy") from e

    with rawpy.imread(str(path)) as raw:
        bayer = raw.raw_image_visible.copy().astype(np.uint16)
        colors = raw.raw_colors_visible                # per-pixel colour index
        desc = raw.color_desc.decode()                 # e.g. "RGBG"

        # Smallest repeating colour-filter tile: 2x2 for Bayer, 6x6 for Fujifilm X-Trans.
        rp = raw.raw_pattern
        if rp is not None and rp.shape == (2, 2):
            tile_idx = np.array(rp)
        elif np.array_equal(colors[:6, :6], np.tile(colors[:2, :2], (3, 3))):
            tile_idx = np.array(colors[:2, :2])
        else:
            tile_idx = np.array(colors[:6, :6])
        is_bayer = tile_idx.shape == (2, 2)

        pattern = [[desc[i] for i in row] for row in tile_idx]
        if is_bayer:
            pattern = label_greens(pattern)   # Gr / Gb

        black_per_ch = np.array(raw.black_level_per_channel, dtype=np.float64)
        black_tile = black_per_ch[tile_idx]
        sz = raw.sizes
        full = raw.raw_image.copy().astype(np.uint16)
        origin = (int(sz.top_margin), int(sz.left_margin))

        meta = {
            "backend": "rawpy",
            "libraw_version": ".".join(str(x) for x in rawpy.libraw_version),
            "width": int(bayer.shape[1]),
            "height": int(bayer.shape[0]),
            "cfa_type": "bayer" if is_bayer else "x-trans",
            "cfa_pattern": "".join(sum(pattern, [])),
            "cfa_pattern_tile": pattern,
            "black_level_tile": black_tile.tolist(),
            "white_level": int(raw.white_level),
            "black_level_per_channel": black_per_ch.tolist(),
            "color_desc": desc,
            "camera_wb": [float(x) for x in raw.camera_whitebalance],
            "daylight_wb": [float(x) for x in raw.daylight_whitebalance],
            "color_matrix": np.asarray(raw.color_matrix).tolist(),
            "rgb_xyz_matrix": np.asarray(raw.rgb_xyz_matrix).tolist(),
            "num_colors": int(raw.num_colors),
            "sizes": {k: int(getattr(sz, k)) for k in
                      ("raw_height", "raw_width", "height", "width",
                       "top_margin", "left_margin") if hasattr(sz, k)},
        }
        if is_bayer:
            meta["cfa_pattern_2x2"] = pattern
            meta["black_level_2x2"] = black_tile.tolist()
        meta["_full"], meta["_origin"] = full, origin
    return bayer, black_tile, meta


# --------------------------------------------------------------------------
# Backend 2: tifffile (reads DNG tags directly)
# --------------------------------------------------------------------------
TAG_CFA_REPEAT_DIM = 33421
TAG_CFA_PATTERN = 33422
TAG_BLACK_REPEAT_DIM = 50713
TAG_BLACK_LEVEL = 50714
TAG_WHITE_LEVEL = 50717
TAG_ACTIVE_AREA = 50829
TAG_AS_SHOT_NEUTRAL = 50728
TAG_COLOR_MATRIX1 = 50721
TAG_COLOR_MATRIX2 = 50722

TIFF_COMPRESSION = {
    1: "Uncompressed", 2: "CCITT 1D", 3: "T4/Group 3 Fax", 4: "T6/Group 4 Fax", 5: "LZW",
    6: "JPEG (old-style)", 7: "JPEG (lossless JPEG in raw/DNG)", 8: "Adobe Deflate",
    9: "JBIG B&W or VC-5", 10: "JBIG Color", 99: "JPEG", 262: "Kodak 262",
    32766: "NeXt or Sony ARW Compressed 2", 32767: "Sony ARW Compressed",
    32769: "Packed RAW (Epson, Nikon, Samsung)", 32770: "Samsung SRW Compressed",
    32772: "Samsung SRW Compressed 2", 32773: "PackBits", 32867: "Kodak KDC Compressed",
    32946: "Deflate", 34712: "JPEG 2000", 34713: "Nikon NEF Compressed",
    34892: "Lossy JPEG (DNG)", 34925: "LZMA2", 50000: "Zstd", 50001: "WebP",
    52546: "JPEG XL (DNG 1.7)", 65000: "Kodak DCR Compressed", 65535: "Pentax PEF Compressed",
}
COMPRESSION_NAMES = TIFF_COMPRESSION
NEF_COMPRESSION = {1: "Lossy (type 1)", 2: "Uncompressed", 3: "Lossless", 4: "Lossy (type 2)",
                   5: "Striped packed 12 bits", 6: "Uncompressed (reduced to 12 bit)",
                   7: "Unpacked 12 bits", 8: "Small", 9: "Packed 12 bits",
                   10: "Packed 14 bits", 13: "High Efficiency", 14: "High Efficiency*"}
SONY_RAWFILETYPE = {0: "Compressed RAW", 1: "Uncompressed RAW", 2: "Lossless Compressed RAW",
                    3: "Compressed RAW 2", 65535: "n/a"}
RAF_COMPRESSION = {0: "Uncompressed", 2: "Lossless", 3: "Lossy"}
SONY_RAW_TYPE_0x7000 = {0: "Sony Uncompressed 14-bit RAW", 1: "Sony Uncompressed 12-bit RAW",
                        2: "Sony Compressed RAW (lossy cRAW / ARW2)",
                        3: "Sony Lossless Compressed RAW", 4: "Sony Lossless Compressed RAW 2",
                        6: "Sony Compressed RAW 2"}
PHOTOMETRIC_NAMES = {32803: "CFA", 34892: "LinearRaw", 2: "RGB", 6: "YCbCr", 1: "gray", 0: "WhiteIsZero"}


def print_info_generic(path):
    """--info for non-DNG raws: what LibRaw sees, plus every embedded JPEG."""
    path = Path(path)
    print(f"{path.name}: {path.stat().st_size:,} bytes")
    with open(path, "rb") as f:
        print(f"  header bytes: {f.read(16)!r}")
    try:
        import rawpy
        print(f"  rawpy {rawpy.__version__}, LibRaw {rawpy.libraw_version}")
        with rawpy.imread(str(path)) as raw:
            sz = raw.sizes
            print(f"  LibRaw: raw {sz.raw_width}x{sz.raw_height}, visible {sz.width}x{sz.height}, "
                  f"colors={raw.color_desc.decode()}, pattern="
                  f"{None if raw.raw_pattern is None else raw.raw_pattern.tolist()} "
                  f"(None = X-Trans), black={list(raw.black_level_per_channel)}, "
                  f"white={raw.white_level}")
    except ImportError:
        print("  rawpy not installed")
    except Exception as e:
        print(f"  LibRaw cannot decode this file: {type(e).__name__}: {e}")
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for a, b in carve_jpegs(data):
            d = _jpeg_dims(bytes(data[a:min(b, a + 70000)]))
            print(f"  embedded JPEG @ {a:,}: {b - a:,} bytes" + (f", {d[0]}x{d[1]}" if d else ""))
    try:
        rep = read_all_tags(path)[0].get("compression_report")
        if rep:
            print("  compression report:")
            for r in rep.get("ifds", []):
                print(f"    {r['ifd']}: Compression={r['Compression']} ({r['Compression_name']}) "
                      f"{r['width'] or '?'}x{r['height'] or '?'} bits={r['BitsPerSample']} "
                      f"photometric={r['PhotometricInterpretation']} ({r['photometric_name']}) "
                      f"bytes={r['stored_bytes']}" + ("   <== RAW IMAGE" if r.get("is_raw_image") else ""))
            for k, v in rep.get("vendor", {}).items():
                print(f"    {k}: {v}")
            if "inferred" in rep:
                print(f"    inferred: {rep['inferred']['result']}")
            if rep.get("note"):
                print(f"    note: {rep['note']}")
    except Exception as ex:
        print(f"  (could not read compression info: {ex})")
    print(f"  exiftool: {shutil.which('exiftool') or 'not found (optional)'}")


def print_info(path):
    """Print the file's structure, to diagnose files that fail to decode."""
    if Path(path).suffix.lower() != ".dng":
        return print_info_generic(path)
    import tifffile

    path = Path(path)
    print(f"{path.name}: {path.stat().st_size:,} bytes, tifffile {tifffile.__version__}")
    try:
        import imagecodecs
        print(f"  imagecodecs {imagecodecs.__version__}")
    except ImportError:
        print("  imagecodecs NOT installed (needed for compressed DNGs)")
    try:
        import rawpy
        print(f"  rawpy {rawpy.__version__}, LibRaw {rawpy.libraw_version}")
    except ImportError:
        print("  rawpy not installed")

    with tifffile.TiffFile(str(path)) as tif:
        ver = tif.pages[0].tags.get(50706)
        print(f"  DNGVersion: {ver.value if ver else '?'}")
        model = tif.pages[0].tags.get(50708)
        if model:
            print(f"  UniqueCameraModel: {model.value}")

        def show(p, label):
            comp = int(_tag(p, 259, 1))
            phot = int(_tag(p, 262, 0))
            tiled = "tiled " + str(p.tilewidth) + "x" + str(p.tilelength) if p.is_tiled else "strips"
            print(f"  {label}: {p.imagewidth}x{p.imagelength}  "
                  f"bits={p.bitspersample}  spp={p.samplesperpixel}  "
                  f"photometric={phot} ({PHOTOMETRIC_NAMES.get(phot, '?')})  "
                  f"compression={comp} ({COMPRESSION_NAMES.get(comp, '?')})  "
                  f"subfile={int(_tag(p, 254, 0))}  {tiled}  "
                  f"data_end={max((o + n for o, n in zip(p.dataoffsets, p.databytecounts)), default=0):,}")

        for i, p in enumerate(tif.pages):
            show(p, f"IFD{i}")
            for j, s in enumerate(getattr(p, "pages", None) or []):
                show(s, f"IFD{i}.SubIFD{j}")


def _tag(page, code, default=None):
    t = page.tags.get(code)
    return t.value if t is not None else default


def _rational_list(v):
    """tifffile may return rationals as flat (num, den, num, den...) tuples."""
    if v is None:
        return None
    arr = np.atleast_1d(np.asarray(v, dtype=np.float64))
    return arr.tolist()


def _find_cfa_page(tif):
    """Find the full-resolution CFA image (PhotometricInterpretation 32803)."""
    candidates = []
    for page in tif.pages:
        candidates.append(page)
        for sub in getattr(page, "pages", []) or []:
            candidates.append(sub)
    for p in candidates:
        photometric = int(_tag(p, 262, 0))  # PhotometricInterpretation
        subfile = int(_tag(p, 254, 0))      # NewSubfileType (0 = main image)
        if photometric == 32803 and subfile == 0:
            return p
    for p in candidates:
        if int(_tag(p, 262, 0)) == 32803:
            return p
    raise RuntimeError("No CFA (Bayer) image found in this DNG.")


def read_with_tifffile(path):
    import tifffile

    with tifffile.TiffFile(str(path)) as tif:
        page = _find_cfa_page(tif)
        comp = int(_tag(page, 259, 1))
        try:
            raw = page.asarray().astype(np.uint16)
        except Exception as e:
            raise RuntimeError(
                f"tifffile could not decode the CFA image (compression={comp}"
                f"{' = ' + COMPRESSION_NAMES[comp] if comp in COMPRESSION_NAMES else ''}): {e}. "
                f"Run 'pip install -U imagecodecs tifffile' and retry; "
                f"run with --info and share the output if it still fails."
            ) from e
        ifd0 = tif.pages[0]

        # Crop to ActiveArea (top, left, bottom, right) if present.
        aa = _tag(page, TAG_ACTIVE_AREA)
        top = left = 0
        full = raw
        if aa is not None:
            top, left, bottom, right = [int(x) for x in aa]
            raw = raw[top:bottom, left:right]

        # CFA pattern
        dims = _tag(page, TAG_CFA_REPEAT_DIM, (2, 2))
        rows, cols = int(dims[0]), int(dims[1])
        codes = np.frombuffer(bytes(_tag(page, TAG_CFA_PATTERN)), dtype=np.uint8)
        codes = codes.reshape(rows, cols)
        # ActiveArea offset can shift the pattern phase.
        codes = np.roll(codes, (-top % rows, -left % cols), axis=(0, 1))
        pattern = [[COLOR_NAMES.get(int(c), "?") for c in row] for row in codes]
        pattern = label_greens(pattern)

        # Black level: may be a single value or a repeat-dim grid.
        bl = np.atleast_1d(np.asarray(_rational_list(_tag(page, TAG_BLACK_LEVEL, [0]))))
        bdims = _tag(page, TAG_BLACK_REPEAT_DIM, (1, 1))
        br, bc = int(bdims[0]), int(bdims[1])
        if bl.size == br * bc:
            bgrid = bl.reshape(br, bc)
        else:
            bgrid = np.full((1, 1), bl.flat[0])
        bgrid = np.roll(bgrid, (-top % br, -left % bc), axis=(0, 1))
        black_2x2 = np.tile(bgrid, (rows // br or 1, cols // bc or 1))[:rows, :cols]

        white = _tag(page, TAG_WHITE_LEVEL, None)
        white = int(np.atleast_1d(white)[0]) if white is not None else int(raw.max())

        neutral = _rational_list(_tag(ifd0, TAG_AS_SHOT_NEUTRAL))
        cm1 = _rational_list(_tag(ifd0, TAG_COLOR_MATRIX1))
        cm2 = _rational_list(_tag(ifd0, TAG_COLOR_MATRIX2))

        meta = {
            "backend": "tifffile",
            "width": int(raw.shape[1]),
            "height": int(raw.shape[0]),
            "cfa_pattern": "".join(sum(pattern, [])),
            "cfa_pattern_2x2": pattern,
            "black_level_2x2": black_2x2.tolist(),
            "white_level": white,
            "as_shot_neutral": neutral,
            "color_matrix1": cm1,
            "color_matrix2": cm2,
            "compression": int(_tag(page, 259, 1)),
            "bits_per_sample": int(np.atleast_1d(_tag(page, 258, 16))[0]),
            "_full": full, "_origin": (top, left),
        }
    return raw, black_2x2.astype(np.float64), meta


# --------------------------------------------------------------------------
# Embedded JPEG
# --------------------------------------------------------------------------
_LOSSLESS_SOF = (0xC3, 0xC7, 0xCB, 0xCF)   # lossless JPEG (raw data / DNG previews): not viewable


def _jpeg_end(data, i, n):
    """If a viewable JPEG starts at data[i], return the offset just past its EOI."""
    p, lossless = i + 2, False
    while p + 4 <= n:
        if data[p] != 0xFF:
            return None
        m = data[p + 1]
        if m == 0xFF:
            p += 1
            continue
        if m == 0x01 or 0xD0 <= m <= 0xD8:
            p += 2
            continue
        if m == 0xD9:
            return None
        if m in _LOSSLESS_SOF:
            lossless = True
        seg = (data[p + 2] << 8) | data[p + 3]
        if m == 0xDA:                       # start of scan: entropy data until first EOI
            if lossless:
                return None
            e = data.find(b"\xff\xd9", p + 2 + seg)
            return e + 2 if e >= 0 else None
        p += 2 + seg
    return None


def carve_jpegs(data):
    """Find every complete, viewable JPEG stream inside a raw file: [(start, end), ...]."""
    out, i, n = [], 0, len(data)
    while True:
        i = data.find(b"\xff\xd8\xff", i)
        if i < 0:
            return out
        end = _jpeg_end(data, i, n)
        if end:
            out.append((i, end))
            i = end            # skip anything nested inside (e.g. the EXIF thumbnail)
        else:
            i += 3


def _jpeg_dims(b):
    """(width, height) from the first baseline/progressive SOF marker, or None."""
    p = 2
    while p + 9 <= len(b) and b[p] == 0xFF:
        m = b[p + 1]
        if m in (0xC0, 0xC1, 0xC2):
            return (b[p + 7] << 8) | b[p + 8], (b[p + 5] << 8) | b[p + 6]
        if m == 0xDA:
            return None
        p += 2 + ((b[p + 2] << 8) | b[p + 3])
    return None


def extract_jpeg(path, out_stem):
    """Write the largest embedded JPEG, byte-for-byte. Returns a metadata dict or None."""
    cands = []                                   # (size, bytes, how)
    try:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            t = raw.extract_thumb()
            if t.format == rawpy.ThumbFormat.JPEG:
                cands.append((len(t.data), bytes(t.data), "rawpy"))
    except Exception:
        pass
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for a, b in carve_jpegs(data):
            cands.append((b - a, bytes(data[a:b]), "scan"))
    if not cands:
        return None
    size, blob, how = max(cands, key=lambda c: c[0])
    out = Path(f"{out_stem}.jpg")
    out.write_bytes(blob)
    info = {"file": out.name, "bytes": size, "found_by": how, "candidates": len(cands)}
    dims = _jpeg_dims(blob)
    if dims:
        info["width"], info["height"] = dims
    return info



# --------------------------------------------------------------------------
# Built-in decoder for Sony "Compressed RAW" (ARW2 / cRAW, Compression=32767,
# SonyRawFileType=2). Bit-exact with LibRaw's sony_arw2_load_raw().
#
# It reproduces LibRaw's sony_arw2_load_raw() exactly, but keeps every intermediate
# stage so you can see what the camera actually stored.
#
# The format (one row = raw_width bytes = 8 bits per pixel on disk):
#
#   Each row is cut into 32-pixel spans. A span is stored as two 16-byte (128-bit)
#   little-endian blocks: block A = the 16 even columns, block B = the 16 odd columns
#   (so each block holds 16 pixels of ONE colour of the Bayer row).
#
#   128-bit block layout (bit 0 = LSB of byte 0):
#       bits   0..10   max    (11 bits)  largest value in the block
#       bits  11..21   min    (11 bits)  smallest value in the block
#       bits  22..25   imax   ( 4 bits)  position (0..15) of the max pixel
#       bits  26..29   imin   ( 4 bits)  position (0..15) of the min pixel
#       bits  30..127  14 x 7-bit deltas, one per remaining position, in order
#
#   Reconstruction of the 11-bit code for each of the 16 positions:
#       sh = number of k in 0..3 with (0x80 << k) <= max - min      (shift 0..4)
#       pos == imax -> max ;  pos == imin -> min
#       else        -> min + (delta << sh), clipped to 2047
#   => LOSSY when sh > 0: the low `sh` bits of every non-extreme pixel are dropped.
#
#   Companding: the 11-bit code is then expanded to linear sensor units with the tone
#   curve stored in SubIFD tag 0x7010 (SonyToneCurve), 4 knots:
#       knots = [0, t0>>2, t1>>2, t2>>2, t3>>2, 4095]
#       curve[0] = 0; segment i (i = 0..4) has slope 2**i:
#           curve[j] = curve[j-1] + 2**i   for knots[i] < j <= knots[i+1]
#       linear = curve[code << 1]
#   i.e. a 5-segment piecewise-linear curve with slopes 1, 2, 4, 8, 16 (finer steps in
#   the shadows, coarser in the highlights). BlackLevel (0x7310) and WhiteLevel (50717)
#   apply to the LINEAR values.
# --------------------------------------------------------------------------
_ARW2_TSZ = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
_ARW2_TFMT = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 13: "I"}


def _arw2_ifd(buf, e, off):
    """Return {tag: list_of_values} for integer-typed tags of one IFD."""
    out = {}
    (n,) = struct.unpack_from(e + "H", buf, off)
    for k in range(n):
        p = off + 2 + 12 * k
        tag, typ, cnt = struct.unpack_from(e + "HHI", buf, p)
        if typ not in _ARW2_TFMT:
            continue
        size = _ARW2_TSZ[typ] * cnt
        vo = p + 8 if size <= 4 else struct.unpack_from(e + "I", buf, p + 8)[0]
        if vo + size <= len(buf):
            out[tag] = list(struct.unpack_from(e + str(cnt) + _ARW2_TFMT[typ], buf, vo))
    return out


def arw2_find_raw_ifd(buf):
    e = {b"II": "<", b"MM": ">"}[buf[:2]]
    (off0,) = struct.unpack_from(e + "I", buf, 4)
    ifds = [_arw2_ifd(buf, e, off0)]
    for so in ifds[0].get(330, []):
        ifds.append(_arw2_ifd(buf, e, so))
    raw = [d for d in ifds if d.get(262, [0])[0] == 32803]
    if not raw:
        raise ValueError("no CFA (raw) IFD found")
    return raw[0]


def arw2_build_curve(tone):
    """LibRaw's construction of the Sony companding curve from tag 0x7010."""
    curve = np.arange(0x10000, dtype=np.int64)          # identity outside 0..4095
    knots = [0] + [(v >> 2) & 0xFFF for v in tone] + [4095]
    for i in range(5):
        for j in range(knots[i] + 1, knots[i + 1] + 1):
            curve[j] = curve[j - 1] + (1 << i)
    return curve, knots


def arw2_decode_rows(rows, curve):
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


def arw2_decode_file(path, chunk=256):
    buf = Path(path).read_bytes()
    d = arw2_find_raw_ifd(buf)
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
        "CFAPattern": d.get(33422),
    }
    if comp != 32767 or nbytes != w * h:
        raise ValueError(f"not Sony compressed RAW (Compression={comp}, stored={nbytes} bytes "
                         f"for {w}x{h} pixels; this decoder needs exactly 1 byte/pixel)")
    if 0x7010 not in d:
        raise ValueError("SonyToneCurve (0x7010) missing")
    curve, knots = arw2_build_curve(d[0x7010])
    info["curve_knots_11bit"] = [k // 2 for k in knots]
    info["curve_knots_index"] = knots
    info["curve_slopes"] = [1, 2, 4, 8, 16]
    info["linear_max"] = int(curve[4094])

    data = np.frombuffer(buf, np.uint8, count=w * h, offset=off).reshape(h, w)
    lin = np.zeros((h, w), np.uint16)
    codes = np.zeros((h, w), np.uint16)
    shift = np.zeros((h, w // 16), np.uint8)
    for r in range(0, h, chunk):
        a, b, c = arw2_decode_rows(data[r:r + chunk], curve)
        lin[r:r + chunk], codes[r:r + chunk], shift[r:r + chunk] = a, b, c
    lut = curve[np.arange(2048) << 1].astype(np.uint16)
    hist = np.bincount(shift.ravel(), minlength=5)
    info["blocks_by_shift"] = {f"sh={k}": int(v) for k, v in enumerate(hist)}
    info["lossless_block_fraction"] = float(hist[0] / hist.sum())
    return lin, codes, shift, lut, info



# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def label_greens(pattern):
    """Rename greens in a 2x2 pattern to Gr (on a red row) / Gb (on a blue row)."""
    out = [row[:] for row in pattern]
    for r, row in enumerate(pattern):
        other = [c for c in row if c not in ("G",)]
        tag = "Gr" if "R" in other else "Gb" if "B" in other else "G"
        for c, ch in enumerate(row):
            if ch == "G":
                out[r][c] = tag
    return out


_DT_TAG = {"<u2": "u16le", "<f4": "f32le", "u1": "u8"}


def write_raw(stem, label, arr, dtype, meta, extra_name=""):
    """Write `arr` as a headerless, row-major, little-endian file and record it in
    meta["files"]. File name carries WxH (and planes) plus the data type, e.g.
    photo_4692x3132_RGrGbB.raw  /  photo_norm_4692x3132_f32le.raw"""
    a = np.ascontiguousarray(arr).astype(dtype, copy=False)
    shape = a.shape
    dims = f"{shape[1]}x{shape[0]}" + (f"x{shape[2]}" if a.ndim == 3 else "")
    dt = _DT_TAG[np.dtype(dtype).str if np.dtype(dtype).str in _DT_TAG else dtype]
    name = (f"{stem}{('_' + label) if label else ''}_{dims}"
            f"{('_' + extra_name) if extra_name else ''}{'' if dt == 'u16le' else '_' + dt}.raw")
    a.tofile(name)
    meta.setdefault("files", {})[label or "mosaic"] = {
        "file": Path(name).name, "width": int(shape[1]), "height": int(shape[0]),
        **({"planes": int(shape[2])} if a.ndim == 3 else {}),
        "dtype": {"u16le": "uint16", "f32le": "float32", "u8": "uint8"}[dt],
        "byte_order": "little-endian", "layout": "row-major" + (", planes interleaved"
                                                                if a.ndim == 3 else ""),
        "header_bytes": 0, "bytes": int(a.nbytes)}
    return name


# --------------------------------------------------------------------------
# Verbatim metadata dump (TIFF / EXIF / GPS / DNG tags). Nothing is computed:
# values are reported as stored in the file. Rationals appear as the decimal
# of the stored numerator/denominator.
# --------------------------------------------------------------------------
_TYPES = {1: ("B", 1), 2: ("c", 1), 3: ("H", 2), 4: ("I", 4), 5: ("I", 8),
          6: ("b", 1), 7: ("B", 1), 8: ("h", 2), 9: ("i", 4), 10: ("i", 8),
          11: ("f", 4), 12: ("d", 8), 13: ("I", 4)}

IFD0_NAMES = {
    254: "NewSubfileType", 256: "ImageWidth", 257: "ImageLength", 258: "BitsPerSample",
    259: "Compression", 262: "PhotometricInterpretation", 270: "ImageDescription",
    271: "Make", 272: "Model", 274: "Orientation", 277: "SamplesPerPixel",
    282: "XResolution", 283: "YResolution", 284: "PlanarConfiguration",
    296: "ResolutionUnit", 305: "Software", 306: "DateTime", 315: "Artist",
    322: "TileWidth", 323: "TileLength", 330: "SubIFDs", 700: "XMP",
    33421: "CFARepeatPatternDim", 33422: "CFAPattern", 33432: "Copyright",
    34665: "ExifIFD", 34853: "GPSInfo",
    50706: "DNGVersion", 50707: "DNGBackwardVersion", 50708: "UniqueCameraModel",
    50709: "LocalizedCameraModel", 50710: "CFAPlaneColor", 50711: "CFALayout",
    50712: "LinearizationTable", 50713: "BlackLevelRepeatDim", 50714: "BlackLevel",
    50715: "BlackLevelDeltaH", 50716: "BlackLevelDeltaV", 50717: "WhiteLevel",
    50718: "DefaultScale", 50719: "DefaultCropOrigin", 50720: "DefaultCropSize",
    50721: "ColorMatrix1", 50722: "ColorMatrix2", 50723: "CameraCalibration1",
    50724: "CameraCalibration2", 50725: "ReductionMatrix1", 50726: "ReductionMatrix2",
    50727: "AnalogBalance", 50728: "AsShotNeutral", 50729: "AsShotWhiteXY",
    50730: "BaselineExposure", 50731: "BaselineNoise", 50732: "BaselineSharpness",
    50733: "BayerGreenSplit", 50734: "LinearResponseLimit", 50735: "CameraSerialNumber",
    50736: "LensInfo", 50737: "ChromaBlurRadius", 50738: "AntiAliasStrength",
    50739: "ShadowScale", 50740: "DNGPrivateData", 50741: "MakerNoteSafety",
    50778: "CalibrationIlluminant1", 50779: "CalibrationIlluminant2",
    50780: "BestQualityScale", 50781: "RawDataUniqueID", 50827: "OriginalRawFileName",
    50829: "ActiveArea", 50830: "MaskedAreas", 50879: "ColorimetricReference",
    50931: "CameraCalibrationSignature", 50932: "ProfileCalibrationSignature",
    50934: "AsShotProfileName", 50935: "NoiseReductionApplied", 50936: "ProfileName",
    50937: "ProfileHueSatMapDims", 50938: "ProfileHueSatMapData1",
    50939: "ProfileHueSatMapData2", 50940: "ProfileToneCurve",
    50941: "ProfileEmbedPolicy", 50942: "ProfileCopyright",
    50964: "ForwardMatrix1", 50965: "ForwardMatrix2", 50966: "PreviewApplicationName",
    50970: "PreviewColorSpace", 50971: "PreviewDateTime",
    51008: "OpcodeList1", 51009: "OpcodeList2", 51022: "OpcodeList3",
    51041: "NoiseProfile", 51089: "OriginalDefaultFinalSize",
    51090: "OriginalBestQualityFinalSize", 51091: "OriginalDefaultCropSize",
    51107: "ProfileHueSatMapEncoding", 51108: "ProfileLookTableEncoding",
    51109: "BaselineExposureOffset", 51110: "DefaultBlackRender",
    51125: "DefaultUserCrop",
    278: "RowsPerStrip", 513: "JPEGInterchangeFormat", 514: "JPEGInterchangeFormatLength",
    531: "YCbCrPositioning", 50341: "PrintIM",
    # Sony ARW raw SubIFD
    0x7000: "SonyRawFileType", 0x7001: "Sony_0x7001", 0x7010: "SonyToneCurve",
    0x7011: "Sony_0x7011", 0x7020: "Sony_0x7020", 0x7031: "VignettingCorrection",
    0x7032: "VignettingCorrParams", 0x7034: "ChromaticAberrationCorrection",
    0x7035: "ChromaticAberrationCorrParams", 0x7036: "DistortionCorrection",
    0x7037: "DistortionCorrParams", 0x7310: "SonyBlackLevel", 0x7313: "SonyWB_RGGBLevels",
    0x7316: "Sony_0x7316", 0x74C7: "SonyCropTopLeft", 0x74C8: "SonyCropSize",
}
EXIF_NAMES = {
    33434: "ExposureTime", 33437: "FNumber", 34850: "ExposureProgram",
    34852: "SpectralSensitivity", 34855: "ISOSpeedRatings", 34856: "OECF",
    34864: "SensitivityType", 34865: "StandardOutputSensitivity",
    34866: "RecommendedExposureIndex", 34867: "ISOSpeed",
    36864: "ExifVersion", 36867: "DateTimeOriginal", 36868: "DateTimeDigitized",
    36880: "OffsetTime", 36881: "OffsetTimeOriginal", 36882: "OffsetTimeDigitized",
    37121: "ComponentsConfiguration", 37122: "CompressedBitsPerPixel",
    37377: "ShutterSpeedValue", 37378: "ApertureValue", 37379: "BrightnessValue",
    37380: "ExposureBiasValue", 37381: "MaxApertureValue", 37382: "SubjectDistance",
    37383: "MeteringMode", 37384: "LightSource", 37385: "Flash", 37386: "FocalLength",
    37396: "SubjectArea", 37500: "MakerNote", 37510: "UserComment",
    37520: "SubSecTime", 37521: "SubSecTimeOriginal", 37522: "SubSecTimeDigitized",
    40960: "FlashpixVersion", 40961: "ColorSpace", 40962: "PixelXDimension",
    40963: "PixelYDimension", 40965: "InteroperabilityIFD",
    41486: "FocalPlaneXResolution", 41487: "FocalPlaneYResolution",
    41488: "FocalPlaneResolutionUnit", 41495: "SensingMethod", 41728: "FileSource",
    41729: "SceneType", 41730: "CFAPattern", 41985: "CustomRendered",
    41986: "ExposureMode", 41987: "WhiteBalance", 41988: "DigitalZoomRatio",
    41989: "FocalLengthIn35mmFilm", 41990: "SceneCaptureType", 41991: "GainControl",
    41992: "Contrast", 41993: "Saturation", 41994: "Sharpness",
    41996: "SubjectDistanceRange", 42016: "ImageUniqueID", 42032: "CameraOwnerName",
    42033: "BodySerialNumber", 42034: "LensSpecification", 42035: "LensMake",
    42036: "LensModel", 42037: "LensSerialNumber", 42080: "CompositeImage", 42240: "Gamma",
}
GPS_NAMES = {
    0: "GPSVersionID", 1: "GPSLatitudeRef", 2: "GPSLatitude", 3: "GPSLongitudeRef",
    4: "GPSLongitude", 5: "GPSAltitudeRef", 6: "GPSAltitude", 7: "GPSTimeStamp",
    8: "GPSSatellites", 9: "GPSStatus", 10: "GPSMeasureMode", 11: "GPSDOP",
    12: "GPSSpeedRef", 13: "GPSSpeed", 16: "GPSImgDirectionRef", 17: "GPSImgDirection",
    18: "GPSMapDatum", 27: "GPSProcessingMethod", 29: "GPSDateStamp",
}
OPCODE_NAMES = {1: "WarpRectilinear", 2: "WarpFisheye", 3: "FixVignetteRadial",
                4: "FixBadPixelsConstant", 5: "FixBadPixelsList", 6: "TrimBounds",
                7: "MapTable", 8: "MapPolynomial", 9: "GainMap", 10: "DeltaPerRow",
                11: "DeltaPerColumn", 12: "ScalePerRow", 13: "ScalePerColumn"}
_SKIP_TAGS = {273, 324}  # strip/tile offsets (byte counts are summarised below)


def _decode_tag(data, e, typ, cnt, vo, tag):
    """Decode one IFD entry to a JSON-friendly value, exactly as stored."""
    ch, sz = _TYPES[typ]
    if typ == 2:
        return bytes(data[vo:vo + cnt]).split(b"\0")[0].decode("utf-8", "replace").strip()
    if typ in (1, 7):
        raw = bytes(data[vo:vo + cnt])
        if cnt <= 16:
            if raw and all(32 <= b < 127 for b in raw.rstrip(b"\0")):
                return raw.rstrip(b"\0").decode("ascii")
            return list(raw) if cnt > 1 else raw[0]
        return {"bytes": cnt, "head_hex": raw[:16].hex()}
    if cnt > 4096:
        return {"count": cnt, "note": "large array omitted"}
    if typ in (5, 10):
        v = struct.unpack_from(e + str(2 * cnt) + ch, data, vo)
        vals = [(v[i] / v[i + 1]) if v[i + 1] else None for i in range(0, 2 * cnt, 2)]
    else:
        vals = list(struct.unpack_from(e + str(cnt) + ch, data, vo))
    return vals[0] if cnt == 1 else vals


def _parse_opcodes(blob):
    """Decode an OpcodeList (always big-endian). Returns (summary, gainmap arrays)."""
    out, maps = [], []
    try:
        (n,) = struct.unpack_from(">I", blob, 0)
        p = 4
        for _ in range(n):
            oid, ver, flags, nbytes = struct.unpack_from(">4I", blob, p)
            body = blob[p + 16:p + 16 + nbytes]
            entry = {"id": oid, "name": OPCODE_NAMES.get(oid, f"Opcode{oid}"),
                     "dng_version": ".".join(str(b) for b in ver.to_bytes(4, "big")),
                     "flags": flags, "bytes": nbytes}
            if oid == 9 and len(body) >= 76:
                (top, left, bottom, right, plane, planes, rowp, colp, pv, ph) = struct.unpack_from(">10I", body, 0)
                spv, sph, orv, orh = struct.unpack_from(">4d", body, 40)
                (mplanes,) = struct.unpack_from(">I", body, 72)
                gain = np.frombuffer(body, dtype=">f4", count=pv * ph * mplanes, offset=76)
                entry.update({"top": top, "left": left, "bottom": bottom, "right": right,
                              "plane": plane, "planes": planes, "row_pitch": rowp,
                              "col_pitch": colp, "map_points_v": pv, "map_points_h": ph,
                              "map_spacing_v": spv, "map_spacing_h": sph,
                              "map_origin_v": orv, "map_origin_h": orh,
                              "map_planes": mplanes})
                maps.append(gain.astype(np.float32).reshape(pv, ph, mplanes))
            elif oid == 4 and len(body) >= 8:
                entry["constant"], entry["bayer_phase"] = struct.unpack_from(">II", body, 0)
            elif oid == 5 and len(body) >= 12:
                entry["bayer_phase"], entry["bad_points"], entry["bad_rects"] = struct.unpack_from(">3I", body, 0)
            out.append(entry)
            p += 16 + nbytes
    except Exception as ex:
        out.append({"error": f"could not parse opcode list: {ex}"})
    return out, maps


def _read_ifd(data, e, off, names, extras, prefix):
    vals, ptrs = {}, {}
    (n,) = struct.unpack_from(e + "H", data, off)
    for i in range(n):
        p = off + 2 + 12 * i
        tag, typ, cnt = struct.unpack_from(e + "HHI", data, p)
        if typ not in _TYPES or tag in _SKIP_TAGS:
            continue
        total = _TYPES[typ][1] * cnt
        vo = p + 8 if total <= 4 else struct.unpack_from(e + "I", data, p + 8)[0]
        if vo + total > len(data):
            continue
        name = names.get(tag, f"Tag{tag}")
        if tag in (330, 34665, 34853, 40965):
            ptrs[tag] = list(struct.unpack_from(e + str(cnt) + "I", data, vo))
            continue
        if tag in (279, 325):   # strip/tile byte counts -> number of pieces and total size
            ch = _TYPES[typ][0]
            bc = struct.unpack_from(e + str(cnt) + ch, data, vo)
            vals["StripByteCounts" if tag == 279 else "TileByteCounts"] = {"pieces": cnt, "total_bytes": int(sum(bc))}
            continue
        if tag == 37500:
            extras["makernote"] = (vo, cnt)
        if tag == 700:
            extras["xmp"] = bytes(data[vo:vo + cnt]).decode("utf-8", "replace")
            continue
        if tag in (51008, 51009, 51022):
            summ, maps = _parse_opcodes(bytes(data[vo:vo + cnt]))
            vals[name] = summ
            for k, m in enumerate(maps):
                extras["gainmaps"][f"{prefix}_{name}_gainmap{k}"] = m
            continue
        vals[name] = _decode_tag(data, e, typ, cnt, vo, tag)
    return vals, ptrs



def _ifd_entries(data, e, off, base=0):
    """Yield (tag, type, count, address_of_value) for every entry of an IFD."""
    (n,) = struct.unpack_from(e + "H", data, off)
    for i in range(n):
        p = off + 2 + 12 * i
        tag, typ, cnt = struct.unpack_from(e + "HHI", data, p)
        if typ not in _TYPES:
            continue
        total = _TYPES[typ][1] * cnt
        yield tag, typ, cnt, (p + 8 if total <= 4 else base + struct.unpack_from(e + "I", data, p + 8)[0])


def _vendor_compression(data, e, make, mn):
    """Raw-compression setting stored in the vendor MakerNote (Nikon, Sony)."""
    out = {}
    if not mn:
        return out
    vo, cnt = mn
    head = bytes(data[vo:vo + 16])
    try:
        if head.startswith(b"Nikon\0") and head[6] == 2:        # Nikon type-3 MakerNote
            base = vo + 10                                       # embedded TIFF header
            me = {b"II": "<", b"MM": ">"}[bytes(data[base:base + 2])]
            off = struct.unpack_from(me + "I", data, base + 4)[0]
            for tag, typ, c, v in _ifd_entries(data, me, base + off, base):
                if tag == 0x93 and typ == 3:                     # NEFCompression (most models)
                    val = struct.unpack_from(me + "H", data, v)[0]
                    out["NEFCompression"] = {"value": val, "name": NEF_COMPRESSION.get(val, "unknown"),
                                             "stored_in": "Nikon MakerNote tag 0x0093"}
                elif tag == 0x51 and c >= 12:                    # Z8 / Z9 / newer: block, int16u at +10
                    val = struct.unpack_from(me + "H", data, v + 10)[0]
                    out["NEFCompression"] = {"value": val, "name": NEF_COMPRESSION.get(val, "unknown"),
                                             "stored_in": "Nikon MakerNote tag 0x0051 (offset 10), Z-series"}
        elif head.startswith(b"SONY "):                         # "SONY DSC", "SONY CAM", ...
            for tag, typ, c, v in _ifd_entries(data, e, vo + 12):
                if tag == 0x2029 and typ == 3:
                    val = struct.unpack_from(e + "H", data, v)[0]
                    out["RAWFileType"] = {"value": val, "name": SONY_RAWFILETYPE.get(val, "unknown"),
                                          "stored_in": "Sony MakerNote tag 0x2029"}
    except Exception as ex:
        out["error"] = f"{type(ex).__name__}: {ex}"
    return out


def _first(v):
    return v[0] if isinstance(v, list) and v else v


def build_compression_report(tags, vendor):
    """Which IFD is the raw image, what its TIFF Compression tag says, and what the
    vendor-specific field says. `inferred` is a labelled interpretation, not a stored value."""
    blocks = [("IFD0", tags.get("ifd0", {}))] + \
             [(f"SubIFD{i}", d) for i, d in enumerate(tags.get("subifds", []))]
    rows = []
    for name, d in blocks:
        if "Compression" not in d and "StripByteCounts" not in d and "TileByteCounts" not in d:
            continue
        comp = _first(d.get("Compression"))
        sb = d.get("StripByteCounts") or d.get("TileByteCounts")
        photo = _first(d.get("PhotometricInterpretation"))
        rows.append({
            "ifd": name, "Compression": comp,
            "Compression_name": TIFF_COMPRESSION.get(comp, "unknown") if comp is not None else None,
            "PhotometricInterpretation": photo, "photometric_name": PHOTOMETRIC_NAMES.get(photo),
            "width": d.get("ImageWidth"), "height": d.get("ImageLength"),
            "BitsPerSample": d.get("BitsPerSample"), "SamplesPerPixel": d.get("SamplesPerPixel"),
            "NewSubfileType": d.get("NewSubfileType"),
            "stored_bytes": sb.get("total_bytes") if isinstance(sb, dict) else None,
        })
    by_name = dict(blocks)
    raw = [r for r in rows if r["PhotometricInterpretation"] in (32803, 34892)]
    if not raw and rows:
        raw = [max(rows, key=lambda r: r["stored_bytes"] or 0)]
    rep = {"ifds": rows, "vendor": vendor,
           "note": ("IFD0's Compression tag usually describes the small thumbnail, NOT the raw "
                    "image. Look at the row with is_raw_image=true.")}
    if raw:
        r = raw[0]
        r["is_raw_image"] = True
        rep["raw_ifd"] = r["ifd"]
        rd = by_name.get(r["ifd"], {})
        if "SonyRawFileType" in rd:
            v = _first(rd["SonyRawFileType"])
            vendor["SonyRawFileType"] = {"value": v, "name": SONY_RAW_TYPE_0x7000.get(v, "unknown"),
                                         "stored_in": f"{r['ifd']} tag 0x7000"}
        if "SonyToneCurve" in rd:
            vendor["SonyToneCurve"] = {"value": rd["SonyToneCurve"],
                                       "stored_in": f"{r['ifd']} tag 0x7010",
                                       "meaning": "4 knots of the companding curve applied "
                                                  "after decompression (see sony_arw2_decode.py)"}
        w, h, bits, spp, st = (r["width"], r["height"], _first(r["BitsPerSample"]),
                               _first(r["SamplesPerPixel"]) or 1, r["stored_bytes"])
        if r["Compression"] == 1 and all(isinstance(x, (int, float)) for x in (w, h, bits, st)):
            px = w * h * spp
            if st * 2 == px * 3:
                what = "uncompressed, 12-bit packed (2 pixels in 3 bytes)"
            elif st == px * 2:
                what = "uncompressed, 16-bit words (unpacked)"
            elif st * 8 == px * bits:
                what = f"uncompressed, {bits}-bit packed"
            elif st < px * 2:
                what = (f"stored size is only {st / (px * 2):.0%} of an uncompressed 16-bit frame: "
                        "the data is compressed with a vendor-specific method even though the "
                        "TIFF tag says 1 (typical for Olympus/OM System ORF)")
            else:
                what = "stored size does not match a known uncompressed layout"
            rep["inferred"] = {"from": "Compression=1 plus stored byte count vs width x height "
                                       "(the same test LibRaw uses)", "result": what,
                               "stored_bytes": st, "pixels": px}
        elif r["Compression"] == 32767 and all(isinstance(x, (int, float)) for x in (w, h, st)):
            px = w * h
            rep["inferred"] = {"from": "Sony ARW: stored byte count vs width x height",
                               "result": ("1 byte/pixel: lossy ARW2 cRAW - 16-pixel blocks of "
                                          "11-bit max/min + 7-bit deltas, then the SonyToneCurve "
                                          "expands 11-bit codes to ~14-bit linear"
                                          if st == px else "uncompressed 14-bit (2 bytes/pixel)"
                                          if st == px * 2 else "older/other ARW compression"),
                               "stored_bytes": st, "pixels": px}
    return rep


def compression_summary(rep):
    """One-line human summary of a compression_report."""
    if not rep:
        return ""
    bits = []
    r = next((x for x in rep.get("ifds", []) if x.get("is_raw_image")), None)
    if r:
        bits.append(f"{r['ifd']} Compression={r['Compression']} ({r['Compression_name']})")
    for k, v in rep.get("vendor", {}).items():
        if isinstance(v, dict) and "name" in v:
            bits.append(f"{k}={v['value']} ({v['name']})")
    if "inferred" in rep:
        bits.append("=> " + rep["inferred"]["result"])
    return "; ".join(bits)


def _tags_from_buffer(data, extras):
    """Parse a TIFF structure (II/MM header + IFDs) held in `data`."""
    e = {b"II": "<", b"MM": ">"}[bytes(data[:2])]
    # Classic TIFF magic is 42; Olympus ORF ("IIRO"/"IIRS"), Panasonic RW2 etc. use
    # other magic numbers but the same IFD layout. BigTIFF (43) is not supported.
    magic, off0 = struct.unpack_from(e + "HI", data, 2)
    if magic == 43:
        raise ValueError("BigTIFF is not supported")
    out = {}
    any_names = {**EXIF_NAMES, **IFD0_NAMES}  # some writers put EXIF tags straight into IFD0
    ifd0, ptrs = _read_ifd(data, e, off0, any_names, extras, "IFD0")
    out["ifd0"] = ifd0
    if 34665 in ptrs:
        exif, p2 = _read_ifd(data, e, ptrs[34665][0], EXIF_NAMES, extras, "Exif")
        out["exif"] = exif
        if 40965 in p2:
            out["exif_interop"], _ = _read_ifd(data, e, p2[40965][0],
                                                  {1: "InteropIndex", 2: "InteropVersion"}, extras, "Interop")
    if 34853 in ptrs:
        out["gps"], _ = _read_ifd(data, e, ptrs[34853][0], GPS_NAMES, extras, "GPS")
    subs = []
    for k, so in enumerate(ptrs.get(330, [])):
        try:
            sv, sp = _read_ifd(data, e, so, any_names, extras, f"SubIFD{k}")
            if 34665 in sp:  # EXIF IFD hanging off a SubIFD
                sv["_ExifIFD"], _ = _read_ifd(data, e, sp[34665][0], EXIF_NAMES, extras, f"SubIFD{k}_Exif")
            subs.append(sv)
        except Exception as ex:
            subs.append({"_error": f"{type(ex).__name__}: {ex}"})
    if subs:
        out["subifds"] = subs
    make = str(ifd0.get("Make", ""))
    vendor = _vendor_compression(data, e, make, extras.get("makernote"))
    out["compression_report"] = build_compression_report(out, vendor)
    return out


def read_all_tags(path):
    """Dump every TIFF/EXIF/GPS/DNG tag in the file, verbatim. Returns (dict, gainmaps).

    TIFF-based raws (DNG, NEF, ARW, ORF, CR2, RW2, ...) are parsed directly. Containers
    that are not TIFF (Fujifilm RAF) are read through the EXIF block of their largest
    embedded JPEG instead.
    """
    extras = {"gainmaps": {}}
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if bytes(data[:2]) in (b"II", b"MM"):
            out = _tags_from_buffer(data, extras)
        else:
            out = None
            # largest JPEG that carries an EXIF block
            for a, b in sorted(carve_jpegs(data), key=lambda ab: ab[0] - ab[1]):
                j = bytes(data[a:b])
                k = j.find(b"Exif\0\0", 2, 70000)
                if k > 0:
                    out = _tags_from_buffer(j[k + 6:], extras)
                    out["note"] = ("container is not TIFF; tags read from the EXIF block of "
                                   f"the embedded JPEG at byte {a}. Install exiftool for "
                                   "the camera-specific MakerNote/RAF header fields.")
                    break
            if out is None:
                raise ValueError("no TIFF structure or embedded EXIF found")
            vendor = {}
            if bytes(data[:15]) == b"FUJIFILMCCD-RAW" and bytes(data[0x6c:0x6f]) == b"\0\0\0":
                val = int.from_bytes(data[0x6c:0x70], "big")
                vendor["RAFCompression"] = {"value": val, "name": RAF_COMPRESSION.get(val, "unknown"),
                                            "stored_in": "RAF file header, byte offset 0x6C"}
            out["compression_report"] = {
                "vendor": vendor,
                "note": ("Fujifilm RAF is not a TIFF file: the raw data has its own header. The "
                         "compression setting is RAFCompression above. The IFDs of the embedded "
                         "JPEG describe only the preview.")}
        if "xmp" in extras:
            out["xmp"] = extras["xmp"]
    return out, extras["gainmaps"]


CAPTURE_KEYS = [  # copied verbatim from EXIF for quick access
    "ExposureTime", "ISOSpeedRatings", "FNumber", "FocalLength", "FocalLengthIn35mmFilm",
    "ExposureBiasValue", "ExposureProgram", "ExposureMode", "ShutterSpeedValue",
    "ApertureValue", "BrightnessValue", "MeteringMode", "LightSource", "Flash",
    "WhiteBalance", "DigitalZoomRatio", "SensitivityType", "DateTimeOriginal",
    "SubSecTimeOriginal", "OffsetTimeOriginal", "LensMake", "LensModel",
    "LensSpecification",
]


def collect_metadata(path, out_stem):
    path = Path(path)
    st = path.stat()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    md = {"file": {"name": path.name, "size_bytes": st.st_size, "sha256": h.hexdigest()}}
    tags, gain = read_all_tags(path)
    places = [("exif", tags.get("exif", {})), ("ifd0", tags["ifd0"])]
    for i, sv in enumerate(tags.get("subifds", [])):
        places += [(f"subifd{i}", sv), (f"subifd{i}_exif", sv.get("_ExifIFD", {}))]
    cap = {}
    for k in CAPTURE_KEYS + ["Make", "Model", "Software", "Orientation"]:
        for _, d in places:
            if k in d:
                cap[k] = d[k]
                break
    md["capture"] = cap
    if "ExposureTime" not in cap or "ISOSpeedRatings" not in cap:
        found = {w: sorted(d) for w, d in places if d}
        md["capture_warning"] = ("ExposureTime and/or ISO tag not found in this file; "
                                 "tags present per IFD are listed here")
        md["tags_present"] = found
        print("  warning: exposure/ISO tags not found in this DNG. Tags present: "
              + "; ".join(f"{w}: {len(v)}" for w, v in found.items()), file=sys.stderr)
    md.update(tags)
    if gain:
        md["gainmaps"] = {k: {"points_v": m.shape[0], "points_h": m.shape[1],
                              "map_planes": m.shape[2]} for k, m in gain.items()}
    et = shutil.which("exiftool")
    if et:  # exiftool output, if installed: everything incl. MakerNotes, numeric values
        try:
            r = subprocess.run([et, "-j", "-n", "-G1", "-a", "-u", str(path)],
                               capture_output=True, text=True, timeout=60)
            md["exiftool"] = json.loads(r.stdout)[0]
        except Exception as ex:
            md["exiftool_error"] = str(ex)
    return md

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

CROP_MODES = ("visible", "full", "default")


def _default_crop_box(path):
    """DefaultCropOrigin/Size of the raw IFD as (y, x, h, w), relative to the visible
    (active) area, or None. Tag order in the file is (x, y) and (w, h)."""
    tags, _ = read_all_tags(path)
    for d in [tags.get("ifd0", {})] + list(tags.get("subifds", [])):
        if _first(d.get("PhotometricInterpretation")) in (32803, None) and \
                "DefaultCropOrigin" in d and "DefaultCropSize" in d:
            (x, y), (w, h) = d["DefaultCropOrigin"][:2], d["DefaultCropSize"][:2]
            return int(round(y)), int(round(x)), int(round(h)), int(round(w))
    return None


def apply_crop(bayer, black_tile, meta, mode, path):
    """Return (mosaic, black_tile, box_in_full_frame) for the requested crop and fix the
    CFA pattern / black-level phase so they describe pixel (0, 0) of the result."""
    full = meta.pop("_full", None)
    oy, ox = meta.pop("_origin", (0, 0))
    vh, vw = bayer.shape
    if mode == "full" and full is None:
        print("  note: full frame not available from this backend; using visible area",
              file=sys.stderr)
        mode = "visible"
    if mode == "default":
        box = _default_crop_box(path)
        if box is None:
            print("  note: no DefaultCrop tags in this file; using visible area", file=sys.stderr)
            mode = "visible"
        else:
            y, x, h, w = box
            if y < 0 or x < 0 or y + h > vh or x + w > vw:
                raise ValueError(f"DefaultCrop {box} does not fit the {vw}x{vh} visible area")
    if mode == "visible":
        out, dy, dx, fbox = bayer, 0, 0, (oy, ox, vh, vw)
    elif mode == "full":
        out, dy, dx, fbox = full, -oy, -ox, (0, 0) + tuple(full.shape)
    else:
        out, dy, dx, fbox = bayer[y:y + h, x:x + w], y, x, (oy + y, ox + x, h, w)

    tile = np.array(meta.get("cfa_pattern_tile") or meta["cfa_pattern_2x2"], dtype=object)
    th, tw = tile.shape
    tile = np.roll(tile, (-dy % th, -dx % tw), axis=(0, 1))
    bt = np.roll(black_tile, (-dy % black_tile.shape[0], -dx % black_tile.shape[1]), axis=(0, 1))
    pattern = tile.tolist()
    meta.update({"width": int(out.shape[1]), "height": int(out.shape[0]),
                 "cfa_pattern": "".join(sum(pattern, [])), "cfa_pattern_tile": pattern,
                 "black_level_tile": bt.tolist(),
                 "crop": {"mode": mode, "box_in_full_frame_yxhw": list(fbox),
                          "full_frame_hw": list(full.shape) if full is not None else None}})
    if "cfa_pattern_2x2" in meta:
        meta["cfa_pattern_2x2"] = pattern
        meta["black_level_2x2"] = bt.tolist()
    return np.ascontiguousarray(out), bt, fbox


def process(path, out_dir, backend, want_jpeg=True, crop="visible"):
    path = Path(path)
    out_dir = Path(out_dir) if out_dir else path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / path.stem
    is_dng = path.suffix.lower() == ".dng"

    # ---- 1. raw mosaic (independent of the JPEG / metadata steps below) ----
    bayer = black_tile = None
    raw_error = None
    meta = {}
    try:
        if backend == "builtin":
            if path.suffix.lower() not in (".arw", ".srf", ".sr2"):
                raise ValueError("--backend builtin only decodes Sony Compressed RAW (.arw)")
        elif not is_dng:
            if backend == "tifffile":
                raise ValueError("the tifffile backend only reads DNG; use --backend rawpy (or auto)")
            bayer, black_tile, meta = read_with_rawpy(path)
        elif backend == "rawpy":
            bayer, black_tile, meta = read_with_rawpy(path)
        elif backend == "tifffile":
            bayer, black_tile, meta = read_with_tifffile(path)
        else:  # auto: try rawpy, fall back to tifffile on ANY failure
            try:
                bayer, black_tile, meta = read_with_rawpy(path)
            except Exception as e:
                print(f"  rawpy could not read {path.name} ({type(e).__name__}: {e}); "
                      f"trying tifffile backend...", file=sys.stderr)
                bayer, black_tile, meta = read_with_tifffile(path)
    except Exception as e:
        raw_error = f"{type(e).__name__}: {e}"
        meta = {"raw_error": raw_error}

    # ---- 1b. Sony Compressed RAW: the built-in decoder recovers the companded codes ----
    is_sony = path.suffix.lower() in (".arw", ".srf", ".sr2")
    arw2 = None
    if is_sony:
        try:
            lin, codes, shift, lut, info = arw2_decode_file(path)
            arw2 = info
        except ValueError as ex:          # not cRAW (uncompressed / lossless ARW ...)
            if backend == "builtin":
                print(f"  note: built-in ARW2 decoder not applicable: {ex}", file=sys.stderr)
        except Exception as ex:
            print(f"  warning: built-in ARW2 decoder failed: {ex}", file=sys.stderr)
    if arw2 is not None and (bayer is None or backend == "builtin"):
        # visible area = LibRaw's, if LibRaw can at least read the file's geometry
        try:
            import rawpy
            with rawpy.imread(str(path)) as r:
                sz = r.sizes
                vis = (int(sz.top_margin), int(sz.left_margin), int(sz.height), int(sz.width))
        except Exception:
            vis = (0, 0) + tuple(lin.shape)
        codes_ = arw2.get("CFAPattern") or [0, 1, 1, 2]
        pattern = label_greens([[COLOR_NAMES.get(c, "?") for c in codes_[:2]],
                                [COLOR_NAMES.get(c, "?") for c in codes_[2:4]]])
        bl = (arw2.get("BlackLevel_0x7310") or [0, 0, 0, 0])[:4]
        black_tile = np.array(bl, dtype=np.float64).reshape(2, 2)
        # pattern/black above are for pixel (0,0) of the FULL frame -> shift to visible origin
        black_tile = np.roll(black_tile, (-vis[0] % 2, -vis[1] % 2), axis=(0, 1))
        pattern = np.roll(np.array(pattern, dtype=object), (-vis[0] % 2, -vis[1] % 2),
                          axis=(0, 1)).tolist()
        bayer = lin[vis[0]:vis[0] + vis[2], vis[1]:vis[1] + vis[3]]
        meta = {"backend": "builtin-arw2", "width": int(bayer.shape[1]), "height": int(bayer.shape[0]),
                "cfa_type": "bayer", "cfa_pattern": "".join(sum(pattern, [])),
                "cfa_pattern_tile": pattern, "cfa_pattern_2x2": pattern,
                "black_level_tile": black_tile.tolist(), "black_level_2x2": black_tile.tolist(),
                "white_level": int((arw2.get("WhiteLevel_50717") or [arw2["linear_max"]])[0]),
                "_full": lin, "_origin": vis[:2]}
        if raw_error:
            meta["libraw_error"] = raw_error
            raw_error = None

    if bayer is None and raw_error is None:
        raw_error = "built-in ARW2 decoder not applicable to this file"
        meta["raw_error"] = raw_error
    meta["source"] = path.name
    meta["format"] = path.suffix.lstrip(".").upper()

    fbox = None
    if bayer is not None:
        saved = {k: meta.get(k) for k in ("_full", "_origin")}
        try:
            bayer, black_tile, fbox = apply_crop(bayer, black_tile, meta, crop, path)
        except Exception as ex:
            print(f"  warning: --crop {crop} failed ({ex}); writing the visible area",
                  file=sys.stderr)
            meta.update({k: v for k, v in saved.items() if v is not None})
            bayer, black_tile, fbox = apply_crop(bayer, black_tile, meta, "visible", path)
            meta["crop"]["error"] = f"--crop {crop}: {ex}"

    # ---- 1c. pixel domain + everything decompand.py needs ----
    if bayer is not None:
        black_lin = meta["black_level_2x2"] if "black_level_2x2" in meta else meta["black_level_tile"]
        use_codes = False
        if arw2 is not None:
            y, x, h, w = fbox
            same = np.array_equal(bayer, lin[y:y + h, x:x + w])
            arw2["linear_matches_libraw"] = same if meta["backend"] == "rawpy" else None
            if same:
                use_codes = True
            else:
                print("  WARNING: built-in ARW2 decode differs from LibRaw - writing LibRaw's "
                      "linear values instead of companded codes", file=sys.stderr)
        if use_codes:
            curve, knots = arw2_build_curve(arw2["SonyToneCurve_0x7010"])
            # exact as piecewise-linear knee points in CODE units: code c -> curve[2c]
            kp = [[k / 2, int(curve[k])] for k in knots]
            bayer = np.ascontiguousarray(codes[y:y + h, x:x + w])
            meta["pixel_domain"] = "companded"
            meta["decompand"] = {
                "companded": True, "input_bitdepth": 11,
                "kneepoints": kp,
                "kneepoints_note": ("[input_code, linear_value] pairs; linear interpolation "
                                    "between them reproduces Sony's/LibRaw's curve exactly "
                                    "(half-integer x positions are intentional)"),
                "decompanded_max": int(curve[4094]),
                "suggested_decompanded_bitdepth": int(int(curve[4094]).bit_length()),
                "black_level_2x2": black_lin, "white_level": meta["white_level"],
                "levels_domain": "linear (after decompanding)",
                "source": "Sony SonyToneCurve tag 0x7010"}
            meta["arw2"] = {k: arw2[k] for k in ("SonyToneCurve_0x7010", "curve_knots_11bit",
                            "linear_max", "blocks_by_shift", "lossless_block_fraction",
                            "linear_matches_libraw") if k in arw2}
        else:
            bits = max(int(meta["white_level"]).bit_length(), 1)
            meta["pixel_domain"] = "linear"
            meta["decompand"] = {
                "companded": False, "input_bitdepth": bits, "kneepoints": None,
                "black_level_2x2": black_lin, "white_level": meta["white_level"],
                "levels_domain": "linear",
                "note": ("values are already linear (no companding stored in the file, or the "
                         "decoder already applied the file's linearization curve)")}

        meta.setdefault("cfa_type", "bayer")
        meta["min_value"] = int(bayer.min())
        meta["max_value"] = int(bayer.max())
        tag = meta["cfa_pattern"] if len(meta["cfa_pattern"]) <= 8 \
            else meta["cfa_type"].upper().replace("-", "")
        write_raw(str(stem), "", bayer, "<u2", meta, extra_name=tag)
        meta["raw_file"] = meta["files"]["mosaic"]["file"]

    # ---- 2. embedded JPEG ----
    if want_jpeg:
        try:
            j = extract_jpeg(path, f"{stem}_preview")
            if j:
                meta["embedded_jpeg"] = j
            else:
                meta["embedded_jpeg"] = None
        except Exception as ex:
            meta["embedded_jpeg_error"] = f"{type(ex).__name__}: {ex}"

    # ---- 3. metadata ----
    try:
        meta.update(collect_metadata(path, str(stem)))
    except Exception as ex:
        meta["metadata_error"] = f"{type(ex).__name__}: {ex}"
        print(f"  warning: could not read EXIF/DNG tags: {ex}", file=sys.stderr)

    with open(f"{stem}_meta.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)

    # ---- report ----
    c = meta.get("capture", {})
    if c:
        print("  capture: " + "  ".join(f"{k}={c[k]}" for k in
              ("ExposureTime", "ISOSpeedRatings", "FNumber", "FocalLength") if k in c))
    if bayer is not None:
        print(f"{path.name}: {meta['width']}x{meta['height']}  {meta['cfa_type']}  "
              f"CFA={meta['cfa_pattern'] if len(meta['cfa_pattern']) <= 8 else '6x6'}  "
              f"black={np.unique(black_tile).tolist()}  "
              f"white={meta['white_level']}  range=[{meta['min_value']}, {meta['max_value']}]  "
              f"({meta['backend']})")
    a2 = meta.get("arw2")
    if a2 and "blocks_by_shift" in a2:
        print(f"  Sony cRAW: written as 11-bit companded codes; knee points="
              f"{meta['decompand']['kneepoints']}  lossless blocks="
              f"{a2['lossless_block_fraction']:.1%}  checked vs LibRaw="
              f"{a2.get('linear_matches_libraw')}")
    cs = compression_summary(meta.get("compression_report"))
    if cs:
        print(f"  compression: {cs}")
    j = meta.get("embedded_jpeg")
    if j:
        dims = f"{j['width']}x{j['height']}, " if "width" in j else ""
        print(f"  jpeg: {j['file']} ({dims}{j['bytes'] / 1024:,.0f} KB)")
    elif want_jpeg:
        print("  jpeg: no viewable embedded JPEG found")
    if raw_error:
        raise RuntimeError(f"raw mosaic NOT extracted ({raw_error}); "
                           f"JPEG and metadata were still written")


RAW_EXTS = {".dng", ".arw", ".raf", ".orf", ".nef", ".nrw", ".cr2", ".cr3",
            ".rw2", ".pef", ".srw", ".raw"}


def expand_inputs(inputs, recursive=False):
    """Turn files, folders and wildcard patterns into [(file, relative_parent), ...].

    Folders are scanned for raw files (optionally including sub-folders). Wildcards are
    expanded here because Windows shells (cmd, PowerShell) do not expand them for Python.
    """
    found, seen = [], set()

    def add(f, rel):
        key = str(f.resolve()).lower()
        if key not in seen:
            seen.add(key)
            found.append((f, rel))

    for arg in inputs:
        pth = Path(arg)
        if pth.is_dir():
            it = pth.rglob("*") if recursive else pth.glob("*")
            for f in sorted(it):
                if f.is_file() and f.suffix.lower() in RAW_EXTS:
                    add(f, f.parent.relative_to(pth))
        elif pth.exists():
            add(pth, Path("."))
        else:
            hits = sorted(glob.glob(arg, recursive=recursive))
            if not hits:
                print(f"warning: nothing matches {arg}", file=sys.stderr)
            for h in hits:
                if Path(h).is_file():
                    add(Path(h), Path("."))
    return found


def main():
    ap = argparse.ArgumentParser(description="Extract the raw mosaic, embedded JPEG and metadata from DNG / ARW / RAF / ORF / NEF files.")
    ap.add_argument("inputs", nargs="+", help="raw files, folders (all raw files inside), or wildcards such as \"*.NEF\"")
    ap.add_argument("-r", "--recursive", action="store_true",
                    help="descend into sub-folders when an input is a folder")
    ap.add_argument("--out-dir", help="output directory (default: next to each input); sub-folder layout is mirrored")
    ap.add_argument("--backend", choices=["auto", "rawpy", "tifffile", "builtin"], default="auto",
                    help="mosaic reader (default: auto). tifffile: DNG only. builtin: Sony Compressed "
                         "RAW only, numpy decoder without LibRaw")
    ap.add_argument("--crop", choices=CROP_MODES, default="visible",
                    help="area written to every mosaic output (default: visible). visible: "
                         "LibRaw visible / DNG ActiveArea; full: whole sensor incl. masked "
                         "pixels; default: the camera's DefaultCrop (final image size)")
    ap.add_argument("--no-jpeg", dest="jpeg", action="store_false",
                    help="do not extract the embedded JPEG preview")
    ap.add_argument("--raw", action="store_true", help=argparse.SUPPRESS)  # always on now
    ap.add_argument("--info", action="store_true",
                    help="only print the DNG structure (compression, size, IFDs) and exit")
    args = ap.parse_args()

    files = expand_inputs(args.inputs, args.recursive)
    if not files:
        sys.exit("no raw files found")

    if args.info:
        for f, _ in files:
            print_info(f)
        return

    failed = 0
    for i, (f, rel) in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f}")
        out = Path(args.out_dir) / rel if args.out_dir else None
        try:
            process(f, out, args.backend, want_jpeg=args.jpeg, crop=args.crop)
        except Exception as e:  # keep going on batch runs
            failed += 1
            print(f"ERROR {f}: {e}", file=sys.stderr)
    print(f"done: {len(files) - failed} ok, {failed} with errors, {len(files)} total")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
