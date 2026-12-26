#!/usr/bin/env python3
"""
dng_to_aiisp.py - Turn Open Camera DNG (+ JPEG) captures from a Samsung Galaxy S24 (Android Camera2
DngCreator) into the AI-ISP project's sensorsim capture format, for training or for inference.

The two output kinds follow sensorsim's `generate.py --mode` (efficient-isp, branch isp-pipeline):

  --mode inference   what a real sensor delivers, nothing the ISP has to estimate:
      <name>.raw          headless uint16 little-endian Bayer codes incl. black level, row-major
      <name>.json         capture record, schema efficient-isp/raw-capture v1.0 (sensim/record.py):
                          raw layout, CFA, sensor model, readout window, sensor mode, exposure, gains

  --mode training    the same raw, plus everything the phone knew or decided, as training targets:
      <name>.raw
      <name>.json         flat sidecar in the simulator's key names (record.to_meta keys) + the capture
                          record under "capture_record" (record_type "training") + phone-ISP values:
                          awb_white_raw / awb_gains (AsShotNeutral), illuminant_xy / illuminant_cct and
                          ccm_cam_to_srgb (derived from the DNG colour matrices), noise (NoiseProfile),
                          lens shading (OpcodeList2), distortion (OpcodeList3), reference_output (JPEG)
      <name>_gt.npz       lsc_gain (3,h,w) float32 - Android lens-shading gain at every pixel
                          ref_isp_rgb8 (3,h,w) uint8 - the phone's JPEG, turned to sensor orientation,
                          when it covers exactly the same pixels as the raw
      <name>_ref.jpg      the phone's JPEG, byte-for-byte copy

  Scene light (training): illuminant_cct is the light's known colour temperature when there is one, from
  --cct or from "Test conditions.txt" next to the DNG (a line such as "IMG_20261221_083701 3500K LED"),
  otherwise the phone's estimate. illuminant_cct_source says which; phone_illuminant_cct always holds the
  phone's own estimate. dng.tags holds every readable DNG/EXIF tag except GPS position.

  Both modes append one line per capture to <out-dir>/manifest.jsonl (inference: names only).

Phone-ISP values are the phone's ESTIMATES (its AWB, its tone mapping), not physical truth. The JPEG is
display-referred (tone-mapped, denoised, sharpened, gamma-encoded): it is stored as ref_isp_rgb8, NOT as
gt_srgb (which the pipeline treats as linear, scene-referred sRGB) and not as gt_cam.

Everything comes from the DNG: sensor.model = UniqueCameraModel + active-array size + focal length (one
calibration package per camera module); analog_gain = ISO / base ISO, where the base ISO is the lowest
ISO among the inputs of the same sensor.model (a DNG has no base-ISO tag; override with --base-iso).

Pairing: the JPEG with the same file stem next to the DNG (Open Camera's RAW+JPEG naming), or in --jpeg-dir.

    pip install numpy pillow          # pillow only needed for --mode training with JPEGs
    python dng_to_aiisp.py --mode training  DCIM/OpenCamera --out-dir data/s24/train
    python dng_to_aiisp.py --mode inference DCIM/OpenCamera --out-dir data/s24/infer
    python dng_to_aiisp.py photo.dng --info

If sensorsim is importable (on PYTHONPATH, or --sensorsim PATH/TO/sensorsim), every record is checked with
sensim.record.validate before it is written.
"""

import argparse
import glob
import hashlib
import json
import mmap
import os
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

TOOL_VERSION = "2.0"
RECORD_SCHEMA = "efficient-isp/raw-capture"
RECORD_VERSION = "1.0"

# ----------------------------------------------------------------------------------------
# Minimal TIFF / DNG reader (no third-party dependency)
# ----------------------------------------------------------------------------------------
_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 5: ("I", 8), 6: ("b", 1),
          7: ("B", 1), 8: ("h", 2), 9: ("i", 4), 10: ("i", 8), 11: ("f", 4), 12: ("d", 8),
          13: ("I", 4)}

TAG_NAMES = {
    254: "NewSubfileType", 256: "ImageWidth", 257: "ImageLength", 258: "BitsPerSample",
    259: "Compression", 262: "PhotometricInterpretation", 270: "ImageDescription",
    271: "Make", 272: "Model", 273: "StripOffsets", 274: "Orientation",
    277: "SamplesPerPixel", 278: "RowsPerStrip", 279: "StripByteCounts",
    282: "XResolution", 283: "YResolution", 284: "PlanarConfiguration",
    296: "ResolutionUnit", 305: "Software", 306: "DateTime", 322: "TileWidth",
    323: "TileLength", 324: "TileOffsets", 325: "TileByteCounts", 330: "SubIFDs",
    33421: "CFARepeatPatternDim", 33422: "CFAPattern", 33432: "Copyright",
    34665: "ExifIFD", 34853: "GPSInfo",
    # EXIF (Android may also put these directly into IFD0)
    33434: "ExposureTime", 33437: "FNumber", 34850: "ExposureProgram",
    34855: "ISOSpeedRatings", 34864: "SensitivityType", 34866: "RecommendedExposureIndex",
    36864: "ExifVersion", 36867: "DateTimeOriginal", 36868: "DateTimeDigitized",
    36880: "OffsetTime", 36881: "OffsetTimeOriginal", 37377: "ShutterSpeedValue",
    37378: "ApertureValue", 37379: "BrightnessValue", 37380: "ExposureBiasValue",
    37381: "MaxApertureValue", 37382: "SubjectDistance", 37383: "MeteringMode",
    37384: "LightSource", 37385: "Flash", 37386: "FocalLength", 37396: "SubjectArea",
    37520: "SubSecTime", 37521: "SubSecTimeOriginal", 37522: "SubSecTimeDigitized",
    41486: "FocalPlaneXResolution", 41487: "FocalPlaneYResolution",
    41488: "FocalPlaneResolutionUnit", 41495: "SensingMethod", 41985: "CustomRendered",
    41986: "ExposureMode", 41987: "WhiteBalance", 41988: "DigitalZoomRatio",
    41989: "FocalLengthIn35mmFilm", 41990: "SceneCaptureType", 42016: "ImageUniqueID",
    42033: "BodySerialNumber", 42034: "LensSpecification", 42035: "LensMake",
    42036: "LensModel",
    # DNG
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
    50736: "LensInfo", 50740: "DNGPrivateData", 50778: "CalibrationIlluminant1",
    50779: "CalibrationIlluminant2", 50781: "RawDataUniqueID", 50829: "ActiveArea",
    50830: "MaskedAreas", 50931: "CameraCalibrationSignature",
    50932: "ProfileCalibrationSignature", 50936: "ProfileName",
    50964: "ForwardMatrix1", 50965: "ForwardMatrix2",
    51008: "OpcodeList1", 51009: "OpcodeList2", 51022: "OpcodeList3",
    51041: "NoiseProfile", 51125: "DefaultUserCrop",
}
GPS_NAMES = {0: "GPSVersionID", 1: "GPSLatitudeRef", 2: "GPSLatitude", 3: "GPSLongitudeRef",
             4: "GPSLongitude", 5: "GPSAltitudeRef", 6: "GPSAltitude", 7: "GPSTimeStamp",
             27: "GPSProcessingMethod", 29: "GPSDateStamp"}
ILLUMINANTS = {0: "Unknown", 1: "Daylight", 2: "Fluorescent", 3: "Tungsten", 4: "Flash",
               9: "Fine weather", 10: "Cloudy", 11: "Shade", 12: "Daylight fluorescent",
               13: "Day white fluorescent", 14: "Cool white fluorescent",
               15: "White fluorescent", 16: "Warm white fluorescent", 17: "Standard light A",
               18: "Standard light B", 19: "Standard light C", 20: "D55", 21: "D65",
               22: "D75", 23: "D50", 24: "ISO studio tungsten", 255: "Other"}
COMPRESSION = {1: "Uncompressed", 7: "Lossless JPEG", 8: "Deflate", 34892: "Lossy JPEG",
               52546: "JPEG XL"}
CFA_COLORS = {0: "R", 1: "G", 2: "B", 3: "C", 4: "M", 5: "Y", 6: "W"}
_POINTER_TAGS = {330, 34665, 34853, 40965}
_BULK_TAGS = {273, 279, 324, 325, 50740, 37500}          # not dumped verbatim


class Tiff:
    """Parse the IFD tree of a TIFF/DNG held in memory. Values are decoded on demand."""

    def __init__(self, buf):
        self.buf = buf
        if buf[:2] not in (b"II", b"MM"):
            raise ValueError("not a TIFF/DNG file (no II/MM header)")
        self.e = "<" if buf[:2] == b"II" else ">"
        magic, off0 = struct.unpack_from(self.e + "HI", buf, 2)
        if magic != 42:
            raise ValueError(f"unsupported TIFF magic {magic} (BigTIFF is not supported)")
        self.ifd0 = self._ifd(off0)
        self.chain = []                       # IFD1, IFD2 ... (next-IFD links)
        nxt, seen = self.ifd0["_next"], {off0}
        while nxt and nxt not in seen and len(self.chain) < 8:
            seen.add(nxt)
            d = self._ifd(nxt)
            self.chain.append(d)
            nxt = d["_next"]
        self.subifds = [self._ifd(o) for o in self.get(self.ifd0, 330, [])]
        self.exif = self._ifd(self.get(self.ifd0, 34665)[0]) if 34665 in self.ifd0 else {}
        self.gps = self._ifd(self.get(self.ifd0, 34853)[0]) if 34853 in self.ifd0 else {}

    def _ifd(self, off):
        b, e = self.buf, self.e
        (n,) = struct.unpack_from(e + "H", b, off)
        d = {}
        for i in range(n):
            p = off + 2 + 12 * i
            tag, typ, cnt = struct.unpack_from(e + "HHI", b, p)
            if typ not in _TYPES:
                continue
            total = _TYPES[typ][1] * cnt
            addr = p + 8 if total <= 4 else struct.unpack_from(e + "I", b, p + 8)[0]
            if addr + total <= len(b):
                d[tag] = (typ, cnt, addr)
        (d["_next"],) = struct.unpack_from(e + "I", b, off + 2 + 12 * n)
        return d

    def get(self, d, tag, default=None):
        """Decoded value: list (numbers; rationals as floats), str (ASCII) or bytes
        (UNDEFINED)."""
        if tag not in d:
            return default
        typ, cnt, addr = d[tag]
        b, e = self.buf, self.e
        if typ == 2:
            return bytes(b[addr:addr + cnt]).split(b"\0")[0].decode("utf-8", "replace").strip()
        if typ == 7:
            return bytes(b[addr:addr + cnt])
        ch = _TYPES[typ][0]
        if typ in (5, 10):
            v = struct.unpack_from(f"{e}{2 * cnt}{ch}", b, addr)
            return [v[i] / v[i + 1] if v[i + 1] else None for i in range(0, 2 * cnt, 2)]
        return list(struct.unpack_from(f"{e}{cnt}{ch}", b, addr))

    def one(self, d, tag, default=None):
        v = self.get(d, tag)
        if v is None:
            return default
        return v[0] if isinstance(v, list) else v

    def dump(self, d, names=TAG_NAMES):
        """Verbatim, JSON-friendly dump of one IFD (bulk data summarised)."""
        out = {}
        for tag in sorted(k for k in d if k != "_next"):
            name = names.get(tag, f"Tag{tag}")
            typ, cnt, _ = d[tag]
            if tag in _POINTER_TAGS:
                continue
            if tag in _BULK_TAGS or tag in (51008, 51009, 51022):
                out[name] = {"type": typ, "count": cnt, "note": "binary/bulk, see parsed fields"}
                continue
            v = self.get(d, tag)
            if isinstance(v, bytes):
                v = (v.rstrip(b"\0").decode("ascii") if v and all(32 <= c < 127 for c in v.rstrip(b"\0"))
                     else list(v) if len(v) <= 64 else {"bytes": len(v)})
            elif isinstance(v, list):
                v = v[0] if len(v) == 1 else (v if len(v) <= 4096 else {"count": len(v)})
            out[name] = v
        return out


def find_raw_ifd(t):
    """The full-resolution CFA image: PhotometricInterpretation 32803, NewSubfileType 0."""
    cands = [("IFD0", t.ifd0)] + [(f"SubIFD{i}", d) for i, d in enumerate(t.subifds)] + \
            [(f"IFD{i + 1}", d) for i, d in enumerate(t.chain)]
    cfa = [(n, d) for n, d in cands if t.one(d, 262) == 32803]
    if not cfa:
        raise ValueError("no CFA (Bayer) image in this DNG (LinearRaw/RGB DNGs are not raw mosaics)")
    main = [(n, d) for n, d in cfa if t.one(d, 254, 0) & 1 == 0] or cfa
    return max(main, key=lambda nd: t.one(nd[1], 256, 0) * t.one(nd[1], 257, 0))


def _lookup(t, raw, tag, default=None):
    """Find a tag in the raw IFD, IFD0 or ExifIFD (Android writes some EXIF tags in IFD0)."""
    for d in (raw, t.ifd0, t.exif):
        if tag in d:
            return t.get(d, tag)
    return default


def _unpack_bits(chunk, nrows, w, bps):
    """Unpack MSB-first packed samples (TIFF/DNG convention); rows start on byte boundaries."""
    row_bytes = (w * bps + 7) // 8
    a = np.frombuffer(chunk, np.uint8, count=nrows * row_bytes).reshape(nrows, row_bytes)
    bits = np.unpackbits(a, axis=1, bitorder="big")[:, :w * bps].reshape(nrows, w, bps)
    weights = (1 << np.arange(bps - 1, -1, -1)).astype(np.uint32)
    return (bits.astype(np.uint32) * weights).sum(axis=2).astype(np.uint16)


def _decode_block(t, chunk, nrows, w, bps):
    if bps == 16:
        return np.frombuffer(chunk, t.e + "u2", count=nrows * w).reshape(nrows, w).astype(np.uint16)
    if bps == 8:
        return np.frombuffer(chunk, np.uint8, count=nrows * w).reshape(nrows, w).astype(np.uint16)
    if 8 < bps < 16:
        out = np.empty((nrows, w), np.uint16)
        step = max(1, (1 << 24) // max(w * bps, 1))     # bound memory of unpackbits
        rb = (w * bps + 7) // 8
        for r in range(0, nrows, step):
            n = min(step, nrows - r)
            out[r:r + n] = _unpack_bits(chunk[r * rb:(r + n) * rb], n, w, bps)
        return out
    raise ValueError(f"unsupported BitsPerSample {bps}")


def read_mosaic_builtin(t, d):
    w, h = t.one(d, 256), t.one(d, 257)
    bps, comp, spp = t.one(d, 258, 1), t.one(d, 259, 1), t.one(d, 277, 1)
    if comp != 1 or spp != 1:
        raise ValueError(f"built-in reader handles uncompressed single-plane CFA only "
                         f"(Compression={comp} {COMPRESSION.get(comp, '')}, SamplesPerPixel={spp})")
    buf = t.buf
    img = np.zeros((h, w), np.uint16)
    if 273 in d:
        offs, cnts = t.get(d, 273), t.get(d, 279)
        rps = min(t.one(d, 278, h), h)
        for i, (o, c) in enumerate(zip(offs, cnts)):
            r0 = i * rps
            if r0 >= h:
                break
            n = min(rps, h - r0)
            img[r0:r0 + n] = _decode_block(t, bytes(buf[o:o + c]), n, w, bps)
    elif 324 in d:
        tw, tl = t.one(d, 322), t.one(d, 323)
        offs, cnts = t.get(d, 324), t.get(d, 325)
        across = (w + tw - 1) // tw
        for i, (o, c) in enumerate(zip(offs, cnts)):
            ty, tx = divmod(i, across)
            blk = _decode_block(t, bytes(buf[o:o + c]), tl, tw, bps)
            y0, x0 = ty * tl, tx * tw
            hh, ww = min(tl, h - y0), min(tw, w - x0)
            img[y0:y0 + hh, x0:x0 + ww] = blk[:hh, :ww]
    else:
        raise ValueError("raw IFD has neither strips nor tiles")
    return img


def read_mosaic(path, t, d):
    """Returns (mosaic uint16 [h, w] of the whole stored raw image, decoder name)."""
    try:
        return read_mosaic_builtin(t, d), "builtin"
    except ValueError as first:
        err = [f"builtin: {first}"]
    w, h = t.one(d, 256), t.one(d, 257)
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as tf:
            pages = list(tf.pages) + [s for p in tf.pages for s in (getattr(p, "pages", None) or [])]
            for p in pages:
                if p.photometric == 32803 and p.imagewidth == w and p.imagelength == h:
                    return p.asarray().astype(np.uint16), "tifffile"
        err.append("tifffile: CFA page not found")
    except Exception as ex:
        err.append(f"tifffile: {type(ex).__name__}: {ex}")
    try:
        import rawpy
        with rawpy.imread(str(path)) as r:
            a = r.raw_image.copy().astype(np.uint16)
            if a.shape == (h, w):
                return a, "rawpy"
            err.append(f"rawpy: unexpected shape {a.shape}")
    except Exception as ex:
        err.append(f"rawpy: {type(ex).__name__}: {ex}")
    raise RuntimeError("could not decode the CFA image -> " + " | ".join(err))


# ----------------------------------------------------------------------------------------
# DNG opcode lists (always big-endian, whatever the file byte order)
# ----------------------------------------------------------------------------------------
OPCODES = {1: "WarpRectilinear", 2: "WarpFisheye", 3: "FixVignetteRadial",
           4: "FixBadPixelsConstant", 5: "FixBadPixelsList", 6: "TrimBounds", 7: "MapTable",
           8: "MapPolynomial", 9: "GainMap", 10: "DeltaPerRow", 11: "DeltaPerColumn",
           12: "ScalePerRow", 13: "ScalePerColumn", 14: "WarpRectilinear2"}


def parse_opcodes(blob):
    """Returns a list of dicts. GainMap entries carry their float32 array in '_array'."""
    out = []
    try:
        (n,) = struct.unpack_from(">I", blob, 0)
        p = 4
        for _ in range(n):
            oid, ver, flags, nbytes = struct.unpack_from(">4I", blob, p)
            body = blob[p + 16:p + 16 + nbytes]
            op = {"id": oid, "name": OPCODES.get(oid, f"Opcode{oid}"),
                  "dng_version": ".".join(str(x) for x in ver.to_bytes(4, "big")),
                  "optional": bool(flags & 1), "preview_skip": bool(flags & 2)}
            if oid == 9:                                            # GainMap
                (top, left, bottom, right, plane, planes, rowp, colp,
                 pv, ph) = struct.unpack_from(">10I", body, 0)
                spv, sph, orv, orh = struct.unpack_from(">4d", body, 40)
                (mp,) = struct.unpack_from(">I", body, 72)
                g = np.frombuffer(body, ">f4", count=pv * ph * mp, offset=76)
                op.update(top=top, left=left, bottom=bottom, right=right, plane=plane,
                          planes=planes, row_pitch=rowp, col_pitch=colp, map_points_v=pv,
                          map_points_h=ph, map_spacing_v=spv, map_spacing_h=sph,
                          map_origin_v=orv, map_origin_h=orh, map_planes=mp,
                          _array=g.astype(np.float32).reshape(pv, ph, mp))
            elif oid in (1, 14) and len(body) >= 4:                # WarpRectilinear
                (planes,) = struct.unpack_from(">I", body, 0)
                k = 6 if oid == 1 else 15
                coeffs = [list(struct.unpack_from(f">{k}d", body, 4 + 8 * k * i))
                          for i in range(planes)]
                cx, cy = struct.unpack_from(">2d", body, 4 + 8 * k * planes)
                op.update(planes=planes, coefficients=coeffs, center_x=cx, center_y=cy,
                          coefficient_order=("kr0,kr1,kr2,kr3,kt0,kt1" if oid == 1 else
                                             "kr0..kr7 (radial), kt0..kt6 (tangential)"),
                          center_units="relative to the image, 0..1")
            elif oid == 4 and len(body) >= 8:
                op["constant"], op["bayer_phase"] = struct.unpack_from(">II", body, 0)
            elif oid == 5 and len(body) >= 12:
                phase, npts, nrect = struct.unpack_from(">3I", body, 0)
                pts = np.frombuffer(body, ">u4", count=2 * npts, offset=12).reshape(-1, 2)
                rects = np.frombuffer(body, ">u4", count=4 * nrect,
                                      offset=12 + 8 * npts).reshape(-1, 4)
                op.update(bayer_phase=phase, bad_points=int(npts), bad_rects=int(nrect))
                if npts <= 20000:
                    op["points_row_col"] = pts.tolist()
                if nrect <= 5000:
                    op["rects_top_left_bottom_right"] = rects.tolist()
            out.append(op)
            p += 16 + nbytes
    except Exception as ex:
        out.append({"error": f"could not parse opcode list: {type(ex).__name__}: {ex}"})
    return out


# ----------------------------------------------------------------------------------------
# Extraction
# ----------------------------------------------------------------------------------------
def label_greens(p):
    out = [r[:] for r in p]
    for r, row in enumerate(p):
        tag = "Gr" if "R" in row else "Gb" if "B" in row else "G"
        out[r] = [tag if c == "G" else c for c in row]
    return out


def _mat(v, rows=3):
    if not v:
        return None
    a = np.asarray(v, dtype=np.float64)
    return a.reshape(rows, -1) if a.size % rows == 0 else None


def areas(t, d):
    """(raw_hw, active (top, left, bottom, right), default crop (y, x, h, w) in raw coords or None)."""
    fh, fw = t.one(d, 257), t.one(d, 256)
    aa = t.get(d, 50829)
    at, al, ab, ar = [int(x) for x in aa] if aa else [0, 0, fh, fw]
    dco = t.get(d, 50719) or t.get(t.ifd0, 50719)          # (x, y), relative to ActiveArea
    dcs = t.get(d, 50720) or t.get(t.ifd0, 50720)          # (w, h)
    dc = None
    if dco and dcs:
        dc = (at + int(round(dco[1])), al + int(round(dco[0])), int(round(dcs[1])), int(round(dcs[0])))
    return (fh, fw), (at, al, ab, ar), dc


def extract(path, crop="active"):
    """Decode one DNG. Returns (mosaic for the chosen crop, info dict)."""
    path = Path(path)
    buf = path.read_bytes()
    t = Tiff(buf)
    raw_name, d = find_raw_ifd(t)
    full, decoder = read_mosaic(path, t, d)
    (fh, fw), (at, al, ab, ar), dc = areas(t, d)
    if full.shape != (fh, fw):
        raise ValueError(f"decoded {full.shape}, tags say {(fh, fw)}")

    rdim = t.get(d, 33421) or t.get(t.ifd0, 33421) or [2, 2]
    codes = t.get(d, 33422) or t.get(t.ifd0, 33422)
    if isinstance(codes, (bytes, bytearray)):
        codes = list(codes)
    if not codes or [int(rdim[0]), int(rdim[1])] != [2, 2]:
        raise ValueError(f"expected a 2x2 Bayer CFA, found repeat {rdim} pattern {codes}")
    cfa_full = np.array([[CFA_COLORS.get(int(c), "?") for c in codes[i * 2:i * 2 + 2]] for i in range(2)],
                        dtype=object)        # origin: top-left of the stored raw image

    if crop == "full":
        y, x, h, w = 0, 0, fh, fw
    elif crop == "default" and dc:
        y, x, h, w = dc
    else:
        if crop == "default":
            print("  note: no DefaultCrop tags; using the active area", file=sys.stderr)
        crop = "active"
        y, x, h, w = at, al, ab - at, ar - al
    if y < 0 or x < 0 or y + h > fh or x + w > fw:
        raise ValueError(f"crop box {(y, x, h, w)} outside the {fw}x{fh} raw image")
    mosaic = np.ascontiguousarray(full[y:y + h, x:x + w])
    cfa = np.roll(cfa_full, (-y % 2, -x % 2), axis=(0, 1))

    # black level pattern: origin = top-left of the ActiveArea (DNG spec)
    bl = np.asarray(t.get(d, 50714) or t.get(t.ifd0, 50714) or [0], dtype=np.float64)
    bdim = t.get(d, 50713) or t.get(t.ifd0, 50713) or [1, 1]
    br, bc = int(bdim[0]), int(bdim[1])
    bgrid = bl.reshape(br, bc) if bl.size == br * bc else np.full((1, 1), bl.flat[0])
    bgrid = np.tile(bgrid, (2 // br if br <= 2 else 1, 2 // bc if bc <= 2 else 1))
    black2 = np.roll(bgrid, (-(y - at) % bgrid.shape[0], -(x - al) % bgrid.shape[1]), axis=(0, 1))[:2, :2]
    wl = t.get(d, 50717) or t.get(t.ifd0, 50717)
    white = int(wl[0]) if wl else int((1 << t.one(d, 258, 16)) - 1)

    ops = {}
    for tag, nm in ((51008, "OpcodeList1"), (51009, "OpcodeList2"), (51022, "OpcodeList3")):
        blob = t.get(d, tag) if tag in d else t.get(t.ifd0, tag)
        if blob:
            ops[nm] = parse_opcodes(bytes(blob))

    return mosaic, {
        "path": path, "tiff": t, "raw_ifd": d, "raw_ifd_name": raw_name, "decoder": decoder,
        "byte_order": "big-endian" if t.e == ">" else "little-endian",
        "full_hw": (fh, fw), "active_tlbr": (at, al, ab, ar), "default_crop_yxhw": dc,
        "crop_mode": crop, "crop_yxhw": (y, x, h, w),
        "cfa": cfa.tolist(), "cfa_labels": label_greens(cfa.tolist()),
        "cfa_active_labels": label_greens(np.roll(cfa_full, (-at % 2, -al % 2), axis=(0, 1)).tolist()),
        "black_2x2": black2, "white": white, "opcodes": ops,
        "sha256": hashlib.sha256(buf).hexdigest(),
    }


# ----------------------------------------------------------------------------------------
# Per-file metadata pass (cheap: tags only) - needed first for the batch's base ISO
# ----------------------------------------------------------------------------------------
def _safe(s):
    return "".join(c if c.isalnum() or c in ".-" else "-" for c in str(s)).strip("-.") or "x"


def scan(path):
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        t = Tiff(m)
        _, d = find_raw_ifd(t)
        L = lambda tag: _lookup(t, d, tag)                                   # noqa: E731
        first = lambda tag: (lambda v: v[0] if isinstance(v, list) and v else v)(L(tag))  # noqa: E731
        (fh, fw), (at, al, ab, ar), dc = areas(t, d)
        ucm = first(50708) or f"{first(271) or 'unknown'}-{first(272) or 'unknown'}"
        focal = first(37386)
        model = _safe(f"{ucm}_{ar - al}x{ab - at}" + (f"_f{focal:.3g}mm" if focal else ""))
        return {"iso": first(34855), "exposure_s": first(33434), "sensor_model": model,
                "orientation": first(274) or 1, "active_hw": (ab - at, ar - al),
                "default_hw": dc[2:] if dc else None}


# ----------------------------------------------------------------------------------------
# Colour: DNG SDK neutral -> white point, CCT, camera -> sRGB matrix
# ----------------------------------------------------------------------------------------
ILLUMINANT_K = {1: 5500, 2: 4150, 3: 2850, 4: 5500, 9: 5500, 10: 6500, 11: 7500, 12: 6430,
                13: 5000, 14: 4150, 15: 3525, 16: 2925, 17: 2856, 18: 4874, 19: 6774, 20: 5503,
                21: 6504, 22: 7504, 23: 5003, 24: 3200}
M_XYZ_TO_SRGB = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
M_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
XYZ_D50 = np.array([0.9642, 1.0, 0.8249])
XYZ_D65 = np.array([0.95047, 1.0, 1.08883])


def bradford(src, dst):
    s, d = M_BRADFORD @ (src / src[1]), M_BRADFORD @ (dst / dst[1])
    return np.linalg.inv(M_BRADFORD) @ np.diag(d / s) @ M_BRADFORD


def cct_mccamy(xy):
    n = (xy[0] - 0.3320) / (0.1858 - xy[1])
    return float(449 * n ** 3 + 3525 * n ** 2 + 6823.3 * n + 5520.33)


def _weight(T, t1, t2):
    """Weight of matrix 1, linear in 1/T between the two calibration illuminants (DNG SDK)."""
    if t1 is None or t2 is None or t1 == t2:
        return 1.0
    w = (1 / T - 1 / t2) / (1 / t1 - 1 / t2)
    return float(np.clip(w, 0.0, 1.0))


def white_point(neutral, cm1, cm2, t1, t2, cc1=None, cc2=None, ab=None):
    """AsShotNeutral -> (xy, CCT, weight of matrix 1). XYZtoCamera = AB * CC * CM (DNG spec)."""
    nt = np.asarray(neutral, float)
    xy = np.array([0.3457, 0.3585])                                     # start at D50
    T, w = 5003.0, 1.0
    I = np.eye(3)
    for _ in range(50):
        T = float(np.clip(cct_mccamy(xy), 1500, 25000))
        w = _weight(T, t1, t2) if cm2 is not None else 1.0
        cm = cm1 if cm2 is None else w * cm1 + (1 - w) * cm2
        cc = (cc1 if cc1 is not None else I) if cc2 is None else w * cc1 + (1 - w) * cc2
        xyz_to_cam = (ab if ab is not None else I) @ cc @ cm
        XYZ = np.linalg.solve(xyz_to_cam, nt)
        new = XYZ[:2] / XYZ.sum()
        if np.abs(new - xy).max() < 1e-7:
            xy = new
            break
        xy = new
    return xy, cct_mccamy(xy), w


# ----------------------------------------------------------------------------------------
# Lens shading: DNG GainMap -> per-pixel gain (C=3: R, G (mean of Gr/Gb), B)
# ----------------------------------------------------------------------------------------
def _bilinear(M, fy, fx):
    pv, ph = M.shape
    fy, fx = np.clip(fy, 0, pv - 1), np.clip(fx, 0, ph - 1)
    y0, x0 = np.minimum(fy.astype(int), pv - 2 if pv > 1 else 0), np.minimum(fx.astype(int), ph - 2 if ph > 1 else 0)
    y1, x1 = np.minimum(y0 + 1, pv - 1), np.minimum(x0 + 1, ph - 1)
    wy, wx = (fy - y0)[:, None], (fx - x0)[None, :]
    return ((M[np.ix_(y0, x0)] * (1 - wx) + M[np.ix_(y0, x1)] * wx) * (1 - wy)
            + (M[np.ix_(y1, x0)] * (1 - wx) + M[np.ix_(y1, x1)] * wx) * wy).astype(np.float32)


def lsc_full(info):
    """(3, h, w) float32 gain over the output crop, or None. Map coordinates are relative to the
    ActiveArea (0..1); pixel centres at (i + 0.5) / size."""
    maps = [op for op in info["opcodes"].get("OpcodeList2", []) if op.get("name") == "GainMap"]
    if not maps:
        return None
    y, x, h, w = info["crop_yxhw"]
    at, al, ab, ar = info["active_tlbr"]
    ah, aw = ab - at, ar - al
    ry = (np.arange(h) + (y - at) + 0.5) / ah
    rx = (np.arange(w) + (x - al) + 0.5) / aw
    by_ch = {}
    for op in maps:
        M = op["_array"][..., 0].astype(np.float64)
        g = _bilinear(M, (ry - op["map_origin_v"]) / op["map_spacing_v"] if op["map_points_v"] > 1 else ry * 0,
                      (rx - op["map_origin_h"]) / op["map_spacing_h"] if op["map_points_h"] > 1 else rx * 0)
        if op["row_pitch"] == 2 and op["col_pitch"] == 2:
            ch = info["cfa_active_labels"][op["top"] % 2][op["left"] % 2]
        else:
            ch = "all"
        by_ch.setdefault(ch, []).append(g)
    if "all" in by_ch and len(by_ch) == 1:
        g = by_ch["all"][0]
        return np.stack([g, g, g])
    try:
        G = by_ch.get("G") or (by_ch["Gr"] + by_ch["Gb"])
        return np.stack([by_ch["R"][0], np.mean(G, axis=0).astype(np.float32), by_ch["B"][0]])
    except KeyError:
        return None


# ----------------------------------------------------------------------------------------
# Phone JPEG -> sensor orientation
# ----------------------------------------------------------------------------------------
_ORIENT = {1: lambda a: a, 2: lambda a: a[:, ::-1], 3: lambda a: a[::-1, ::-1], 4: lambda a: a[::-1],
           5: lambda a: a.transpose(1, 0, 2), 6: lambda a: np.rot90(a, -1),
           7: lambda a: a[::-1, ::-1].transpose(1, 0, 2), 8: lambda a: np.rot90(a, 1)}
_INVERSE = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 8, 7: 7, 8: 6}


def find_jpeg(dng, jpeg_dir=None):
    folders = [Path(jpeg_dir)] if jpeg_dir else []
    folders.append(dng.parent)
    for f in folders:
        for ext in (".jpg", ".jpeg", ".JPG", ".JPEG"):
            p = f / (dng.stem + ext)
            if p.exists():
                return p
    return None


def jpeg_exif(im):
    """Readable EXIF of an open PIL image, by name; GPS and binary blobs left out."""
    ex = im.getexif()
    out = {}
    for d in (dict(ex), dict(ex.get_ifd(34665))):
        for tag, v in d.items():
            if tag in _POINTER_TAGS or tag in _BULK_TAGS or isinstance(v, (bytes, dict)):
                continue
            if isinstance(v, tuple):
                v = [x if isinstance(x, (int, str)) else _finite(x) for x in v]
            elif not isinstance(v, (int, str)):
                v = _finite(v)
            out[TAG_NAMES.get(tag, f"Tag{tag}")] = v
    return out


def _finite(v):
    try:
        v = float(v)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return v if np.isfinite(v) else None


def jpeg_to_sensor(jpg, dng_orient):
    """Decode the JPEG and turn its pixels to the raw's (sensor) orientation.
    displayed = T_jpegexif(stored jpeg) = T_dng(raw)  =>  raw-oriented = T_dng^-1(T_jpegexif(stored))."""
    from PIL import Image
    with Image.open(jpg) as im:
        jo = int(im.getexif().get(274, 1) or 1)
        exif = jpeg_exif(im)
        a = np.asarray(im.convert("RGB"))
    jo = jo if jo in _ORIENT else 1
    do = dng_orient if dng_orient in _ORIENT else 1
    out = _ORIENT[_INVERSE[do]](_ORIENT[jo](a))
    return np.ascontiguousarray(out), {"jpeg_exif_orientation": jo, "dng_orientation": do,
                                       "stored_wh": [a.shape[1], a.shape[0]], "exif": exif}


# ----------------------------------------------------------------------------------------
# Capture record (inference) and training sidecar
# ----------------------------------------------------------------------------------------
def _fmt_time(t):
    if t >= 1:
        return f"{t:.3g}s"
    return f"{t * 1e3:.3g}ms" if t >= 1e-3 else f"{t * 1e6:.3g}us"


def _timestamp(t, d):
    dt = _first(_lookup(t, d, 36867)) or _first(_lookup(t, d, 306))
    if not dt or len(dt) < 19:
        return None
    s = dt[:10].replace(":", "-") + "T" + dt[11:19]
    sub = _first(_lookup(t, d, 37521))
    if sub and str(sub).strip().isdigit():
        s += "." + str(sub).strip()
    off = _first(_lookup(t, d, 36881))
    if off and len(str(off)) == 6:
        s += str(off)
    return s


def _first(v):
    return v[0] if isinstance(v, list) and v else v


def build_record(mosaic, info, scan_info, base_iso, base_iso_source, raw_file, record_type):
    t, d = info["tiff"], info["raw_ifd"]
    h, w = mosaic.shape
    y, x, _, _ = info["crop_yxhw"]
    at, al, ab, ar = info["active_tlbr"]
    if info["crop_mode"] == "full":       # whole stored image: treat it as the array
        array = [info["full_hw"][1], info["full_hw"][0]]
        origin = [x, y]
    else:
        array = [ar - al, ab - at]
        origin = [x - al, y - at]
    white = int(info["white"])
    bits = max(white.bit_length(), 1)
    black = float(np.mean(info["black_2x2"]))
    exp_s = scan_info["exposure_s"]
    iso = scan_info["iso"]
    if not exp_s or exp_s <= 0:
        raise ValueError("ExposureTime missing from the DNG: a capture record needs exposure.time_s")
    if not iso:
        raise ValueError("ISO missing from the DNG: analog gain cannot be derived")
    rec = {
        "schema": RECORD_SCHEMA, "schema_version": RECORD_VERSION, "record_type": record_type,
        "raw": {"file": raw_file, "width": int(w), "height": int(h), "frames": 1, "dtype": "uint16",
                "byte_order": "little", "header_bytes": 0, "cfa": "".join(sum(info["cfa"], []))},
        "sensor": {"model": scan_info["sensor_model"], "array_size": [int(v) for v in array]},
        "readout": {"window_origin": [int(v) for v in origin], "binning": 1, "mirror": False, "flip": False},
        "mode": {"hdr": "none", "output": "linear", "bits": bits, "adc_bits": bits, "linear_bits": None,
                 "black_level": black, "black_domain": "code", "white_level": float(white),
                 "compand_knees": None},
        "exposure": {"time_s": float(exp_s), "analog_gain": float(iso) / float(base_iso), "digital_gain": 1.0},
        "conditions": {},
        "extensions": {"android_dng": {
            "source_file": info["path"].name, "iso": iso, "base_iso": base_iso,
            "base_iso_source": base_iso_source,
            "analog_gain_note": "ISO / base ISO; Android's post-RAW sensitivity boost is not in the DNG",
            "orientation": scan_info["orientation"],
            "black_level_2x2": info["black_2x2"].tolist()}},
    }
    ts = _timestamp(t, d)
    if ts:
        rec["conditions"]["timestamp"] = ts
    if not rec["conditions"]:
        del rec["conditions"]
    return rec


def to_meta(rec):
    """The simulator-style flat keys of a record (mirrors sensim.record.to_meta)."""
    raw, mode, ro = rec["raw"], rec["mode"], rec["readout"]
    x0, y0 = (int(v) for v in ro["window_origin"])
    c = raw["cfa"]
    p = [[c[0], c[1]], [c[2], c[3]]]
    pattern = [[p[(i - y0) % 2][(j - x0) % 2] for j in range(2)] for i in range(2)]
    return {
        "width": raw["width"], "height": raw["height"], "frames": 1, "dtype": raw["dtype"],
        "crop_origin": [x0, y0], "sensor_size": list(rec["sensor"]["array_size"]),
        "cfa": "".join(pattern[0] + pattern[1]), "channels": ["R", "G", "B"], "cfa_pattern": pattern,
        "bits": mode["bits"], "black_level": mode["black_level"], "black_level_nominal": mode["black_level"],
        "white_level": mode["white_level"], "adc_bits": mode["adc_bits"], "hdr": "none", "black_domain": "code",
        "exposure_s": rec["exposure"]["time_s"], "analog_gain": rec["exposure"]["analog_gain"],
        "digital_gain": rec["exposure"]["digital_gain"], "temperature_c": None,
        "sensor_model": rec["sensor"]["model"], "record_type": rec["record_type"],
    }


# ----------------------------------------------------------------------------------------
# Scene light: known colour temperature from the user or from "Test conditions.txt"
# ----------------------------------------------------------------------------------------
CONDITIONS_NAME = "test conditions.txt"
COLOUR_KEYS = ("awb_white_raw", "awb_gains", "illuminant_xy", "illuminant_cct", "ccm_cam_to_srgb")
STAMP = re.compile(r"\d{8}_\d{6}")


def parse_conditions(path):
    """One dict per line that holds "<n>K" or lowlight / off / dark."""
    path = Path(path)
    data = path.read_bytes()
    text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig", "replace")
    out = []
    for line in text.splitlines():
        k = re.search(r"(?<!\d)(\d{4,5})\s*K\b", line, re.I)
        low = re.search(r"\b(low[ _-]?light|off|dark)\b", line, re.I)
        if k and low:
            raise ValueError(f"{path.name}: line says both a CCT and lowlight: {line!r}")
        if k or low:
            out.append({"line": line.strip(), "cct": int(k.group(1)) if k else None, "lowlight": bool(low),
                        "light": line[k.end():].strip(" ,;:-") if k else "", "source": path.name})
    return out


def names_capture(line, stamp, folder_name=None):
    """True when a conditions line names this capture: its timestamp, the hhmmss part, or its folder."""
    tokens = ([stamp, stamp[-6:]] if stamp else []) + ([folder_name] if folder_name else [])
    return any(re.search(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", line) for t in tokens)


def find_condition(dng, cct=None, light=None, conditions=None):
    """The scene light of one capture, or None if unknown. --cct / --light win over the conditions file."""
    dng = Path(dng)
    cond = None
    if conditions:
        cpath = Path(conditions)
    else:
        cpath = next((p for p in dng.parent.iterdir() if p.name.lower() == CONDITIONS_NAME), None)
    if cpath:
        m = STAMP.search(dng.name)
        hits = [c for c in parse_conditions(cpath) if names_capture(c["line"], m.group(0) if m else None)]
        if len(hits) == 1:
            cond = hits[0]
        else:
            print(f"  WARNING: {len(hits)} lines of {cpath.name} name {dng.name}; none used", file=sys.stderr)
    if cct:
        cond = {"line": None, "cct": float(cct), "lowlight": False, "source": "entered by the user",
                "light": light or (cond["light"] if cond else "")}
    elif light:
        cond = {**(cond or {"line": None, "cct": None, "lowlight": False, "source": "entered by the user"}),
                "light": light}
    return cond


def describe_cct(meta):
    v = meta.get("illuminant_cct")
    if v is None:
        return "CCT unknown (the DNG has no colour data; enter it with --cct)"
    phone = meta.get("phone_illuminant_cct")
    return f"CCT {v:.0f}K ({meta['illuminant_cct_source']}" + (
        f"; phone estimate {phone:.0f}K)" if phone and meta["illuminant_cct_source"] != "phone estimate" else ")")


def label_light(meta, cond, group=None):
    """Put the scene light into a training sidecar, in place."""
    truth = meta.setdefault("truth_source", {})
    if "illuminant_cct" in meta:
        meta["phone_illuminant_cct"] = meta["illuminant_cct"]
        meta["illuminant_cct_source"] = "phone estimate"
        truth["phone_illuminant_cct"] = truth.get("illuminant_cct")
    if not cond:
        return
    extra = {"lowlight": cond["lowlight"], "led_cct_setting_k": cond["cct"], "light_source": cond["light"] or None,
             "conditions_line": cond["line"], "source": cond["source"]}
    if group:
        extra["group"] = group
    meta["capture_conditions"] = extra
    meta["capture_record"].setdefault("extensions", {})["capture_conditions"] = extra
    if cond["lowlight"]:
        for k in COLOUR_KEYS:
            if k in meta:
                truth[k] = f"{truth.get(k, 'phone estimate')}; low light, no reference illuminant"
    if cond["cct"]:
        meta["illuminant_cct"] = float(cond["cct"])
        meta["illuminant_cct_source"] = f"light setting, {cond['source']}"
        truth["illuminant_cct"] = f"colour temperature setting of the light ({cond['source']}); nominal, not measured"


def all_tags(info):
    """Every readable tag of the DNG, by name. GPS position is left out; bulk data is summarised."""
    t, d = info["tiff"], info["raw_ifd"]
    out = {"ifd0": t.dump(t.ifd0)}
    if d is not t.ifd0:
        out["raw_ifd"] = t.dump(d)
    if t.exif:
        out["exif"] = t.dump(t.exif)
    out["gps_omitted"] = bool(t.gps)
    return out


def build_training_sidecar(rec, info, scan_info, ref_info):
    t, d = info["tiff"], info["raw_ifd"]
    L = lambda tag: _lookup(t, d, tag)                                       # noqa: E731
    one = lambda tag: _first(L(tag))                                         # noqa: E731
    meta = to_meta(rec)
    black2 = info["black_2x2"]
    white = info["white"]
    meta.update({
        "black_level": float(np.mean(black2)),
        "black_level_2x2": black2.tolist(),
        "saturation_dn": float(white - np.max(black2)),
        "iso": scan_info["iso"],
        "f_number": one(33437), "focal_length_mm": one(37386), "orientation": scan_info["orientation"],
    })
    truth = {}

    # --- phone AWB ---
    neutral = L(50728)
    if neutral and all(v for v in neutral):
        nt = np.asarray(neutral, float)
        meta["awb_white_raw"] = dict(zip("RGB", (nt / nt[1]).tolist()))
        meta["awb_gains"] = dict(zip("RGB", (nt[1] / nt).tolist()))
        truth["awb_white_raw"] = truth["awb_gains"] = "phone ISP AWB (DNG AsShotNeutral)"

    # --- white point, CCT, CCM from the DNG colour matrices ---
    cm1, cm2 = _mat(L(50721)), _mat(L(50722))
    i1, i2 = one(50778), one(50779)
    t1, t2 = ILLUMINANT_K.get(i1), ILLUMINANT_K.get(i2)
    if neutral and cm1 is not None:
        xy, cct, w1 = white_point(neutral, cm1, cm2, t1, t2, _mat(L(50723)), _mat(L(50724)),
                                  np.diag(L(50727)) if L(50727) and len(L(50727)) == 3 else None)
        meta["illuminant_xy"] = [float(xy[0]), float(xy[1])]
        meta["illuminant_cct"] = float(cct)
        truth["illuminant_xy"] = truth["illuminant_cct"] = (
            "derived: AsShotNeutral through ColorMatrix1/2 (DNG SDK iteration), CCT by McCamy")
        fm1, fm2 = _mat(L(50964)), _mat(L(50965))
        if fm1 is not None:
            fm = fm1 if fm2 is None else w1 * fm1 + (1 - w1) * fm2
            meta["ccm_cam_to_srgb"] = (M_XYZ_TO_SRGB @ bradford(XYZ_D50, XYZ_D65) @ fm).tolist()
            truth["ccm_cam_to_srgb"] = ("derived: ForwardMatrix1/2 interpolated at the CCT, D50->D65 Bradford, "
                                        "XYZ->linear sRGB; applies to white-balanced camera RGB (awb_gains). "
                                        "Not the phone's own per-frame CCM (not stored in the DNG)")

    # --- noise model: var(x) = S*x + O on 0..1  ->  var(DN) = a*mu + b above black ---
    npf = L(51041)
    if npf and len(npf) >= 2:
        pairs = [npf[i:i + 2] for i in range(0, len(npf) - 1, 2)]
        planes = L(50710) or [0, 1, 2]
        names = [CFA_COLORS.get(int(c), "?") for c in planes]
        rng = float(white - np.mean(black2))
        per = {}
        for n, (S, O) in zip(names if len(pairs) == len(names) else ["all"], pairs):
            per[n] = {"a": S * rng, "b": O * rng ** 2, "S": S, "O": O}
        ref = per.get("G") or next(iter(per.values()))
        meta["noise"] = {"a": ref["a"], "b": ref["b"], "K_dn_per_e": ref["a"], "per_channel": per,
                         "model": "var = a * mu + b, DN above black (a = S*(white-black), b = O*(white-black)^2)"}
        truth["noise"] = "phone noise model (DNG NoiseProfile, android.sensor.noiseProfile)"

    # --- lens shading, distortion, other opcodes ---
    gm = []
    for name, ops in info["opcodes"].items():
        for i, op in enumerate(ops):
            if op.get("name") == "GainMap":
                e = {k: v for k, v in op.items() if not k.startswith("_")}
                e["cfa_channel"] = (info["cfa_active_labels"][op["top"] % 2][op["left"] % 2]
                                    if op["row_pitch"] == 2 and op["col_pitch"] == 2 else "all")
                e["gain"] = op["_array"][..., 0].tolist()
                gm.append(e)
    if gm:
        meta["lens_shading"] = {"source": "DNG OpcodeList2 GainMap (Android lens shading map)",
                                "coordinates": "map origin / spacing relative to the ActiveArea, 0..1",
                                "per_pixel": "lsc_gain in <name>_gt.npz (R, G, B), same meaning as the "
                                             "simulator's: gain that flattens a white field", "maps": gm}
        truth["lsc_gain"] = "phone lens-shading map (OpcodeList2), interpolated to every pixel"
    dist = [{k: v for k, v in op.items() if not k.startswith("_")}
            for ops in info["opcodes"].values() for op in ops if op.get("name", "").startswith("WarpRectilinear")]
    if dist:
        meta["distortion"] = dist
    other = [{"list": n, **{k: v for k, v in op.items() if not k.startswith("_") and k != "points_row_col"}}
             for n, ops in info["opcodes"].items() for op in ops
             if op.get("name") != "GainMap" and not op.get("name", "").startswith("WarpRectilinear")]
    if other:
        meta["dng_opcodes_other"] = other

    if ref_info:
        meta["reference_output"] = ref_info
        truth["ref_isp_rgb8"] = "phone ISP output (JPEG), display-referred sRGB - not linear, not scene truth"

    meta["dng"] = {
        "make": one(271), "model": one(272), "unique_camera_model": one(50708), "software": one(305),
        "dng_version": ".".join(str(v) for v in (L(50706) or [])), "file_sha256": info["sha256"],
        "byte_order": info["byte_order"], "decoder": info["decoder"],
        "as_shot_neutral": neutral, "analog_balance": L(50727),
        "calibration_illuminant1": {"code": i1, "name": ILLUMINANTS.get(i1)} if i1 is not None else None,
        "calibration_illuminant2": {"code": i2, "name": ILLUMINANTS.get(i2)} if i2 is not None else None,
        "color_matrix1": None if cm1 is None else cm1.tolist(),
        "color_matrix2": None if cm2 is None else cm2.tolist(),
        "forward_matrix1": None if _mat(L(50964)) is None else _mat(L(50964)).tolist(),
        "forward_matrix2": None if _mat(L(50965)) is None else _mat(L(50965)).tolist(),
        "camera_calibration1": None if _mat(L(50723)) is None else _mat(L(50723)).tolist(),
        "camera_calibration2": None if _mat(L(50724)) is None else _mat(L(50724)).tolist(),
        "baseline_exposure": one(50730), "noise_profile": npf,
        "crop": {"mode": info["crop_mode"], "box_in_raw_yxhw": list(info["crop_yxhw"]),
                 "raw_hw": list(info["full_hw"]), "active_area_tlbr": list(info["active_tlbr"]),
                 "default_crop_yxhw": info["default_crop_yxhw"]},
        "tags": all_tags(info),
    }
    meta["truth_source"] = truth
    meta["format"] = {
        "raw": "uint16 little-endian, headless, row-major, codes incl. black level",
        "ref_isp_rgb8": "phone JPEG as (3, h, w) uint8 in sensor orientation, pixel-aligned with the raw "
                        "(same crop); display-referred, tone-mapped by the phone",
        "lsc_gain": "(3, h, w) float32 R, G, B gain that flattens a white field",
    }
    rec_t = dict(rec)
    rec_t["record_type"] = "training"
    meta["record_type"] = "training"
    meta["capture_record"] = rec_t
    return meta


# ----------------------------------------------------------------------------------------
# Validation (sensorsim's own validator when importable)
# ----------------------------------------------------------------------------------------
_SR = None


def load_sensorsim(path=None):
    global _SR
    for p in ([path] if path else []) + [os.environ.get("SENSORSIM_PATH")]:
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    try:
        from sensim import record as sr
        _SR = sr
    except Exception:
        _SR = None
    return _SR


def validate_record(rec):
    if _SR is not None:
        return _SR.validate(rec)
    errs = [f"record.{k}: required" for k in ("schema", "schema_version", "raw", "sensor", "readout", "mode",
                                               "exposure") if k not in rec]
    m = rec.get("mode", {})
    if m and not (m["black_level"] < m["white_level"] <= 2 ** m["bits"] - 1):
        errs.append("record.mode: need black_level < white_level <= 2^bits - 1")
    return errs


# ----------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------
def process(path, out_dir, mode, scan_info, base_iso, base_iso_source, crop="auto", jpeg_dir=None,
            ref_array=True, cond=None, group=None):
    path = Path(path)
    out_dir = Path(out_dir) if out_dir else path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    jpg, ref_img, ref_geo = None, None, None
    if mode == "training":
        jpg = find_jpeg(path, jpeg_dir)
        if jpg is None:
            print(f"  WARNING: no JPEG paired with {path.name} (same stem); training sidecar has no reference",
                  file=sys.stderr)
        else:
            ref_img, ref_geo = jpeg_to_sensor(jpg, scan_info["orientation"])
    if crop == "auto":            # training: the area the JPEG covers; inference: the active area
        crop = "active"
        if ref_img is not None and scan_info["default_hw"] and \
                tuple(ref_img.shape[:2]) == tuple(scan_info["default_hw"]) != tuple(scan_info["active_hw"]):
            crop = "default"

    mosaic, info = extract(path, crop)
    h, w = mosaic.shape
    rec0 = build_record(mosaic, info, scan_info, base_iso, base_iso_source, "", mode)
    e = rec0["exposure"]
    name = f"{path.stem}_t{_fmt_time(e['time_s'])}_g{e['analog_gain']:.2f}"
    rec0["raw"]["file"] = name + ".raw"
    errs = validate_record(rec0)
    if errs:
        raise ValueError("capture record does not validate:\n    " + "\n    ".join(errs))
    mosaic.astype("<u2").tofile(out_dir / (name + ".raw"))

    if mode == "inference":
        (out_dir / (name + ".json")).write_text(json.dumps(rec0, indent=1))
        man = {"name": name, "raw": name + ".raw", "record": name + ".json"}
        extra = ""
    else:
        ref_info = None
        gt = {}
        if jpg is not None:
            shutil.copyfile(jpg, out_dir / (name + "_ref.jpg"))
            aligned = tuple(ref_img.shape[:2]) == (h, w)
            ref_info = {"file": name + "_ref.jpg", "source_file": jpg.name, **ref_geo,
                        "sensor_oriented_wh": [ref_img.shape[1], ref_img.shape[0]],
                        "aligned_with_raw": aligned,
                        "in_gt_npz": bool(aligned and ref_array)}
            if aligned:
                if ref_array:
                    gt["ref_isp_rgb8"] = ref_img.transpose(2, 0, 1)
                ref_info["note"] = ("same size as the raw crop after orientation; the phone may still have "
                                    "applied distortion correction or a small digital crop")
            else:
                ref_info["note"] = (f"JPEG is {ref_img.shape[1]}x{ref_img.shape[0]} in sensor orientation, raw "
                                    f"crop is {w}x{h}: not pixel-aligned, not stored in the npz")
                print(f"  WARNING: JPEG size {ref_img.shape[1]}x{ref_img.shape[0]} != raw {w}x{h}; "
                      "reference kept as a file only", file=sys.stderr)
        lsc = lsc_full(info)
        if lsc is not None:
            gt["lsc_gain"] = lsc
        meta = build_training_sidecar(rec0, info, scan_info, ref_info)
        label_light(meta, cond, group)
        (out_dir / (name + ".json")).write_text(json.dumps(meta, indent=1, default=_json_default))
        if gt:
            np.savez_compressed(out_dir / (name + "_gt.npz"), **gt)
        man = {"name": name, "source": path.name, "iso": scan_info["iso"], "exposure_s": e["time_s"],
               "analog_gain": e["analog_gain"], "cct": meta.get("illuminant_cct"),
               "cct_source": meta.get("illuminant_cct_source"),
               "reference": ref_info["file"] if ref_info else None,
               "reference_aligned": ref_info["aligned_with_raw"] if ref_info else None}
        extra = (f"  {describe_cct(meta)}  ref="
                 f"{'aligned' if ref_info and ref_info['aligned_with_raw'] else 'file only' if ref_info else 'none'}"
                 f"  lsc={'yes' if lsc is not None else 'no'}  noise={'yes' if 'noise' in meta else 'no'}")
    with open(out_dir / "manifest.jsonl", "a") as f:
        f.write(json.dumps(man) + "\n")
    print(f"  -> {name}  {w}x{h} {rec0['raw']['cfa']}  black={rec0['mode']['black_level']:g} "
          f"white={rec0['mode']['white_level']:g}  t={e['time_s']:.4g}s  ISO={scan_info['iso']}  "
          f"gain={e['analog_gain']:.2f}" + extra)
    return out_dir / (name + ".json")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (bytes, bytearray)):
        return {"bytes": len(o)}
    return str(o)


def print_info(path):
    t = Tiff(Path(path).read_bytes())
    print(f"{path}: {'big' if t.e == '>' else 'little'}-endian, "
          f"DNGVersion={t.get(t.ifd0, 50706)}, model={t.one(t.ifd0, 50708)}")
    blocks = [("IFD0", t.ifd0)] + [(f"SubIFD{i}", s) for i, s in enumerate(t.subifds)] + \
             [(f"IFD{i + 1}", s) for i, s in enumerate(t.chain)]
    for n, d in blocks:
        comp = t.one(d, 259)
        print(f"  {n}: {t.one(d, 256)}x{t.one(d, 257)} bits={t.get(d, 258)} "
              f"photometric={t.one(d, 262)} compression={comp} ({COMPRESSION.get(comp, '?')}) "
              f"subfile={t.one(d, 254, 0)} tags={len(d) - 1}")
    print(f"  ExifIFD tags: {len(t.exif) - 1 if t.exif else 0}, GPS tags: "
          f"{len(t.gps) - 1 if t.gps else 0}")


def expand(inputs, recursive):
    out, seen = [], set()
    for a in inputs:
        p = Path(a)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            hits = sorted(f for f in it if f.is_file() and f.suffix.lower() == ".dng")
        elif p.exists():
            hits = [p]
        else:
            hits = [Path(h) for h in sorted(glob.glob(a, recursive=recursive))]
        for f in hits:
            k = str(f.resolve())
            if k not in seen:
                seen.add(k)
                out.append((f, f.parent.relative_to(p) if p.is_dir() else Path(".")))
    return out


def main():
    ap = argparse.ArgumentParser(description="Open Camera / Android DNG (+ JPEG) -> sensorsim capture files "
                                             "for AI-ISP training or inference.")
    ap.add_argument("inputs", nargs="+", help="DNG files, folders, or wildcards")
    ap.add_argument("--mode", choices=("training", "inference"), default="training",
                    help="training: raw + full sidecar with phone-ISP targets + _gt.npz + JPEG copy; "
                         "inference: raw + capture record only (default: training)")
    ap.add_argument("-r", "--recursive", action="store_true", help="scan sub-folders")
    ap.add_argument("--out-dir", help="output folder (sub-folder layout is mirrored)")
    ap.add_argument("--jpeg-dir", help="where the paired JPEGs are (default: next to each DNG)")
    ap.add_argument("--crop", choices=("auto", "active", "default", "full"), default="auto",
                    help="auto (default): training -> the area the JPEG covers (active or DefaultCrop), "
                         "inference -> active area")
    ap.add_argument("--base-iso", type=float,
                    help="ISO of analog gain 1 (default: lowest ISO among the inputs of the same sensor model)")
    ap.add_argument("--cct", type=float, help="training: known colour temperature of the scene light, in K")
    ap.add_argument("--light", help="training: name of the light source")
    ap.add_argument("--conditions", help="training: conditions file (default: 'Test conditions.txt' next to each DNG)")
    ap.add_argument("--no-ref-array", action="store_true",
                    help="do not store the decoded JPEG in _gt.npz (keep only the _ref.jpg copy)")
    ap.add_argument("--sensorsim", help="path to efficient-isp/sensorsim, to validate records with sensim.record")
    ap.add_argument("--info", action="store_true", help="print the DNG structure and exit")
    a = ap.parse_args()

    files = expand(a.inputs, a.recursive)
    if not files:
        sys.exit("no DNG files found")
    if a.info:
        for f, _ in files:
            print_info(f)
        return
    sr = load_sensorsim(a.sensorsim)
    print(f"records validated with {'sensim.record (sensorsim)' if sr else 'built-in checks (sensorsim not found)'}")

    scans, bad = {}, 0
    for f, _ in files:
        try:
            scans[f] = scan(f)
        except Exception as ex:
            bad += 1
            print(f"ERROR {f}: {type(ex).__name__}: {ex}", file=sys.stderr)
    base = {}
    for s in scans.values():
        if s["iso"]:
            m = s["sensor_model"]
            base[m] = min(base.get(m, s["iso"]), s["iso"])
    for m, b in base.items():
        print(f"sensor model {m}: base ISO "
              + (f"{a.base_iso:g} (--base-iso)" if a.base_iso else f"{b:g} (lowest ISO among the inputs)"))

    done = 0
    for i, (f, rel) in enumerate(files, 1):
        if f not in scans:
            continue
        s = scans[f]
        print(f"[{i}/{len(files)}] {f}")
        try:
            b = a.base_iso or base.get(s["sensor_model"]) or 100.0
            src = ("--base-iso" if a.base_iso else
                   f"lowest ISO among {sum(x['sensor_model'] == s['sensor_model'] for x in scans.values())} "
                   "input DNGs of this sensor model")
            process(f, Path(a.out_dir) / rel if a.out_dir else None, a.mode, s, b, src,
                    "active" if (a.crop == "auto" and a.mode == "inference") else a.crop,
                    a.jpeg_dir, not a.no_ref_array,
                    find_condition(f, a.cct, a.light, a.conditions) if a.mode == "training" else None)
            done += 1
        except Exception as ex:
            bad += 1
            print(f"ERROR {f}: {type(ex).__name__}: {ex}", file=sys.stderr)
    print(f"done ({a.mode}): {done} ok, {bad} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
