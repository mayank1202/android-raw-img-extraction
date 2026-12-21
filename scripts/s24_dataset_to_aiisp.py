#!/usr/bin/env python3
"""
s24_dataset_to_aiisp.py - Convert a Galaxy S24 / Open Camera HDR dataset (per group: 3 bracketed
DNG, 3 JPEG, and an HDR JPEG if there is one) plus "Test conditions.txt" into an AI-ISP TRAINING dataset.

Needs dng_to_aiisp.py and hdr_burst_to_aiisp.py in the same folder.

  python s24_dataset_to_aiisp.py DATASET_DIR --list
  python s24_dataset_to_aiisp.py DATASET_DIR --out-dir data/s24/train [--by-order]

Output (every JSON has record_type "training"):
  <out>/frames/  one sample per exposure: .raw .json _gt.npz _ref.jpg (the JPEG of that exposure)
  <out>/hdr/     one sample per group with an HDR JPEG: merged companded .raw .json _gt.npz _ref.jpg (HDR JPEG)
                 _thumb.jpg (merge / ghost check)
  <out>/*/manifest.jsonl, <out>/dataset.json (index of groups and labels)

Groups: files sharing an Open Camera timestamp (yyyymmdd_hhmmss); without one, files sharing a folder.

Test conditions.txt: one line per group, e.g. "IMG_20261221_083701 3500K HomeDepot_LED" or
"IMG_20261221_083537 Lowlight". A line is matched to its group by the timestamp (or its hhmmss part,
or the folder name) written on it. If the lines name no files, pass --by-order.

Labels: illuminant_cct = the LED setting from the text file; the phone's own estimate is kept as
phone_illuminant_cct. awb_gains, illuminant_xy and ccm_cam_to_srgb stay the phone's estimates.
The lowlight group keeps all colour labels as phone estimates (no known illuminant). Its HDR sample
uses an exposure-weighted mean that keeps below-black noise (the hat-weighted merge would lift the
blacks), without alignment or deghosting, which are unreliable on noise: hold the phone still.
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dng_to_aiisp as d2a          # noqa: E402
import hdr_burst_to_aiisp as hdr    # noqa: E402

STAMP = re.compile(r"\d{8}_\d{6}")
COLOUR_KEYS = ("awb_white_raw", "awb_gains", "illuminant_xy", "illuminant_cct", "ccm_cam_to_srgb")


# ---------------------------------------------------------------- discovery
def discover(root):
    """[{key, stamp, folder, dngs, jpegs (one per DNG), hdr_jpeg}] in capture order."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".dng", ".jpg", ".jpeg"))
    raw_groups = {}
    for p in files:
        m = STAMP.search(p.name)
        key = (str(p.parent.relative_to(root)), m.group(0) if m else "")
        raw_groups.setdefault(key, []).append(p)

    groups, problems = [], []
    for (folder, stamp), members in raw_groups.items():
        key = stamp or folder
        dngs = [p for p in members if p.suffix.lower() == ".dng"]
        jpgs = [p for p in members if p.suffix.lower() != ".dng"]
        hdrs = [p for p in jpgs if "hdr" in p.stem.lower()]
        plain = [p for p in jpgs if p not in hdrs]
        if not hdrs:                       # no "HDR" in the name: the JPEG that matches no DNG stem
            stems = {d.stem for d in dngs}
            odd = [p for p in plain if p.stem not in stems]
            if len(plain) == len(dngs) + 1 and len(odd) == 1:
                hdrs, plain = odd, [p for p in plain if p != odd[0]]
        by_stem = {p.stem: p for p in plain}
        paired = [by_stem.get(d.stem) for d in dngs]
        if None in paired and len(plain) == len(dngs):      # different stems: pair in name order
            paired = plain
        if len(dngs) != 3 or len(plain) != 3 or len(hdrs) > 1 or None in paired:
            problems.append(f"  {key}: {len(dngs)} DNG, {len(plain)} JPEG, {len(hdrs)} HDR JPEG: "
                            + ", ".join(p.name for p in members))
            continue
        groups.append({"key": key, "stamp": stamp, "folder": folder, "dngs": dngs,
                       "jpegs": paired, "hdr_jpeg": hdrs[0] if hdrs else None})
    if problems:
        sys.exit("expected 3 DNG + 3 JPEG (+ at most 1 HDR JPEG) per group; these do not fit:\n" + "\n".join(problems))
    if not groups:
        sys.exit(f"no captures found under {root}")
    return sorted(groups, key=lambda g: (g["stamp"], g["folder"]))


def parse_conditions(path):
    out = []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        k = re.search(r"(?<!\d)(\d{4,5})\s*K\b", line, re.I)
        low = re.search(r"\b(low[ _-]?light|off|dark)\b", line, re.I)
        if k and low:
            sys.exit(f"{path.name}: line says both a CCT and lowlight: {line!r}")
        if k or low:
            out.append({"line": line.strip(), "cct": int(k.group(1)) if k else None, "lowlight": bool(low),
                        "light": line[k.end():].strip(" ,;:-") if k else ""})
    return out


def assign(groups, conds, by_order):
    def names(g, line):
        tokens = [g["stamp"], g["stamp"][-6:]] if g["stamp"] else []
        if g["folder"] not in (".", ""):
            tokens.append(Path(g["folder"]).name)
        return any(t and re.search(rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])", line) for t in tokens)

    hits = [[c for c in conds if names(g, c["line"])] for g in groups]
    if all(len(h) == 1 for h in hits) and len({id(h[0]) for h in hits}) == len(groups):
        return [h[0] for h in hits], "file/folder name in the conditions file"
    if by_order and len(conds) == len(groups):
        return conds, "line order = capture order (--by-order)"
    sys.exit("cannot match the conditions to the groups.\n"
             f"groups ({len(groups)}): " + ", ".join(g["key"] for g in groups) + "\n"
             f"condition lines ({len(conds)}):\n" + "\n".join("  " + c["line"] for c in conds) + "\n"
             "Write each group's timestamp on its line, or pass --by-order if the lines are in capture order.")


# ---------------------------------------------------------------- labels
def label(meta, group, cond):
    """Add the lab condition to a training sidecar, in place."""
    extra = {"group": group["key"], "lowlight": cond["lowlight"], "led_cct_setting_k": cond["cct"],
             "light_source": cond["light"] or None, "conditions_line": cond["line"]}
    meta["capture_conditions"] = extra
    meta["capture_record"].setdefault("extensions", {})["capture_conditions"] = extra
    truth = meta.setdefault("truth_source", {})
    if cond["lowlight"]:
        for k in COLOUR_KEYS:
            if k in meta:
                truth[k] = f"{truth.get(k, 'phone estimate')}; low light, no reference illuminant"
    else:
        if "illuminant_cct" in meta:
            meta["phone_illuminant_cct"] = meta["illuminant_cct"]
            truth["phone_illuminant_cct"] = truth.get("illuminant_cct")
        meta["illuminant_cct"] = float(cond["cct"])
        truth["illuminant_cct"] = "LED bulb CCT setting (Test conditions.txt); nominal, not measured"


def lowlight_merge(frames, sat_frac):
    """Radiance in longest-exposure units, weighted by exposure. Below-black samples are kept."""
    e_ref = max(f["E"] for f in frames)
    num = den = 0.0
    for f in frames:
        u = (f["mosaic"] - f["black"]) / np.maximum(f["white"] - f["black"], 1.0)
        w = np.where(u < sat_frac, f["E"] / e_ref, 0.0)
        num = num + w * u * (e_ref / f["E"])
        den = den + w
    ceil = e_ref / min(f["E"] for f in frames)
    return np.where(den > 0, num / np.maximum(den, 1e-12), ceil).astype(np.float32)


def save(path, meta):
    path.write_text(json.dumps(meta, indent=1, default=d2a._json_default))


# ---------------------------------------------------------------- per exposure
def do_frames(group, cond, scans, base_iso, base_src, out):
    results = []
    pairs = dict(zip(group["dngs"], group["jpegs"]))
    original = d2a.find_jpeg
    d2a.find_jpeg = lambda dng, jpeg_dir=None: pairs[dng]
    try:
        for dng in group["dngs"]:
            jp = d2a.process(dng, out, "training", scans[dng], base_iso, base_src, crop="auto")
            meta = json.loads(jp.read_text())
            label(meta, group, cond)
            save(jp, meta)
            results.append((jp.stem, meta))
    finally:
        d2a.find_jpeg = original
    return results


# ---------------------------------------------------------------- merged HDR
def do_hdr(group, cond, scans, base_iso, base_src, out, a):
    from PIL import Image
    jpg = group["hdr_jpeg"]
    scan0 = scans[group["dngs"][0]]
    ref_img, geo = d2a.jpeg_to_sensor(jpg, scan0["orientation"])
    crop = "active"
    if scan0["default_hw"] and tuple(ref_img.shape[:2]) == tuple(scan0["default_hw"]) != tuple(scan0["active_hw"]):
        crop = "default"

    frames = [hdr.load_frame(p, crop) for p in group["dngs"]]
    hdr.check_group(frames)
    frames.sort(key=lambda f: f["E"])
    e_ref = frames[-1]["E"]
    anchor = 1                      # middle exposure: the base image of Open Camera's HDR alignment
    b = hdr.block_size(frames[0]["mosaic"].shape[1])
    bc = b * int(np.ceil(hdr.MIN_CHECK_BLOCK / b))
    extra = {}
    if not (a.no_align or cond["lowlight"]):
        extra["alignment"] = {"anchor": frames[anchor]["path"].name,
                              "frames": hdr.align(frames, anchor, e_ref, a.sat_frac)}
    keep = dropped = None
    if not (a.no_deghost or cond["lowlight"]):
        keep, dropped, extra["deghost"] = hdr.deghost_masks(frames, anchor, e_ref, a.sat_frac,
                                                            a.ghost_threshold, bc)
    merged, ref, ceil, mstats, dom, no_frame = hdr.merge(frames, a.sat_frac, keep)
    if cond["lowlight"]:
        merged = lowlight_merge(frames, a.sat_frac)      # compand() keeps the negatives above the pedestal
        extra["lowlight_merge"] = "exposure-weighted mean, below-black samples kept"
    codes, comp = hdr.compand(merged, ref, ceil, a.compand_bits)
    check, dis, compared = hdr.artifact_check(frames, merged, ref, a.sat_frac, a.ghost_threshold, bc, keep)
    if cond["lowlight"]:
        check["verdict"] = "not reliable in low light"
    extra["artifact_check"] = check

    name = f"{re.sub(r'[^A-Za-z0-9_-]+', '-', group['key'])}_{'lowlight' if cond['lowlight'] else str(cond['cct']) + 'K'}_hdr"
    out.mkdir(parents=True, exist_ok=True)
    thumb = hdr.make_thumbnail(out / (name + "_thumb.jpg"), frames, merged, ref, ceil, dom, no_frame,
                               check, dis, compared, b, name, dropped, bc)
    if thumb:
        extra["thumbnail"] = thumb.name
    # writes raw + an inference-type JSON, which is turned into a training sidecar below
    raw_path, json_path = hdr.build_outputs(codes, comp, frames, ref, ceil, mstats, a.sat_frac, out, name, extra)
    base = json.loads(json_path.read_text())
    rec = base["capture_record"]
    # one analog-gain reference across the whole dataset (build_outputs uses the burst's lowest ISO)
    rec["exposure"]["analog_gain"] = base["analog_gain"] = ref["iso"] / base_iso
    rec["extensions"]["android_dng"].update(base_iso=base_iso, base_iso_source=base_src)

    h, w = codes.shape
    aligned = tuple(ref_img.shape[:2]) == (h, w)
    shutil.copyfile(jpg, out / (name + "_ref.jpg"))
    ref_info = {"file": name + "_ref.jpg", "source_file": jpg.name, **geo,
                "sensor_oriented_wh": [ref_img.shape[1], ref_img.shape[0]],
                "aligned_with_raw": aligned, "in_gt_npz": aligned}
    gt = {}
    if aligned:
        gt["ref_isp_rgb8"] = ref_img.transpose(2, 0, 1)
    else:
        print(f"  WARNING {name}: HDR JPEG {ref_img.shape[1]}x{ref_img.shape[0]} != raw {w}x{h}; "
              "kept as a file only, NOT usable as a pixel target", file=sys.stderr)
    lsc = d2a.lsc_full(ref["info"])
    if lsc is not None:
        gt["lsc_gain"] = lsc
    if gt:
        np.savez_compressed(out / (name + "_gt.npz"), **gt)

    meta = d2a.build_training_sidecar(rec, ref["info"], ref["scan"], ref_info)
    train_dng, train_fmt = meta["dng"], meta["format"]
    meta.update(base)                                   # HDR mode / companding keys take precedence
    meta["dng"] = {**train_dng, **base["dng"]}
    meta["format"] = {**train_fmt, **base["format"],
                      "ref_isp_rgb8": "Open Camera HDR JPEG as (3, h, w) uint8 in sensor orientation; "
                                      "display-referred and tone-mapped, not linear scene truth"}
    meta["record_type"] = meta["capture_record"]["record_type"] = "training"
    meta["saturation_dn"] = meta["hdr_white_linear"]
    truth = meta["truth_source"]
    truth["ref_isp_rgb8"] = "Open Camera HDR output (JPEG), display-referred"
    if cond["lowlight"]:
        truth["hdr_method"] = extra["lowlight_merge"]
        meta["hdr_burst"]["method"] = extra["lowlight_merge"]
    if "noise" in meta:
        truth["noise"] += "; describes one reference-frame sample, not the merged pixels"
    label(meta, group, cond)
    save(json_path, meta)

    with open(out / "manifest.jsonl", "a") as f:
        f.write(json.dumps({"name": name, "group": group["key"], "cct": cond["cct"],
                            "reference": ref_info["file"], "reference_aligned": aligned,
                            "ghost_check": check["verdict"]}) + "\n")
    print(f"  -> hdr/{name}  ceiling {ceil:.1f}x  ghost check: {check['verdict']}")
    return name


# ---------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description="S24 Open Camera HDR dataset -> AI-ISP training dataset")
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("s24_train"))
    ap.add_argument("--conditions", type=Path, help="default: 'Test conditions.txt' inside the dataset")
    ap.add_argument("--by-order", action="store_true", help="condition lines are in capture order")
    ap.add_argument("--list", action="store_true", help="show the groups and their labels, write nothing")
    ap.add_argument("--base-iso", type=float, help="default: lowest ISO in the dataset")
    ap.add_argument("--compand-bits", type=int, default=12)
    ap.add_argument("--sat-frac", type=float, default=0.97)
    ap.add_argument("--ghost-threshold", type=float, default=0.10)
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--no-deghost", action="store_true")
    ap.add_argument("--sensorsim", help="path to efficient-isp/sensorsim, to validate records")
    a = ap.parse_args()

    if not a.dataset.is_dir():
        sys.exit(f"{a.dataset}: not a folder")
    cpath = a.conditions
    if cpath is None:
        found = [p for p in a.dataset.rglob("*") if p.name.lower() == "test conditions.txt"]
        if len(found) != 1:
            sys.exit(f"found {len(found)} 'Test conditions.txt' files; pass --conditions")
        cpath = found[0]
    groups = discover(a.dataset)
    conds, how = assign(groups, parse_conditions(cpath), a.by_order)
    print(f"matched by {how}:")
    for g, c in zip(groups, conds):
        print(f"  {g['key']}: {'lowlight' if c['lowlight'] else str(c['cct']) + 'K'}   "
              f"[{', '.join(p.name for p in g['dngs'])} | HDR {g['hdr_jpeg'].name if g['hdr_jpeg'] else 'none'}]")
    for g in groups:
        if not g["hdr_jpeg"]:
            print(f"NOTE {g['key']}: no HDR JPEG, so no HDR sample; its 3 per-exposure samples are still written")
    if a.list:
        return
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        sys.exit(f"{a.out_dir} is not empty; choose a new folder (manifests are appended to)")

    d2a.load_sensorsim(a.sensorsim)
    hdr.load_sensorsim(a.sensorsim)
    hdr.check_dng_to_aiisp()
    scans = {p: d2a.scan(p) for g in groups for p in g["dngs"]}
    if len({s["sensor_model"] for s in scans.values()}) != 1:
        sys.exit("more than one camera module in the dataset: "
                 + ", ".join(sorted({s['sensor_model'] for s in scans.values()})))
    base_iso = a.base_iso or min(s["iso"] for s in scans.values())
    base_src = "--base-iso" if a.base_iso else "lowest ISO in the dataset"

    index, phone_cct, failed = [], {}, []
    for g, c in zip(groups, conds):
        print(f"[{g['key']}]")
        entry = {"group": g["key"], "led_cct_setting_k": c["cct"], "lowlight": c["lowlight"],
                 "frames": [], "hdr": None}
        try:
            results = do_frames(g, c, scans, base_iso, base_src, a.out_dir / "frames")
            entry["frames"] = [n for n, _ in results]
            est = [m["phone_illuminant_cct"] for _, m in results if "phone_illuminant_cct" in m]
            if est and not c["lowlight"]:
                phone_cct[c["cct"]] = float(np.median(est))
            if g["hdr_jpeg"]:
                entry["hdr"] = do_hdr(g, c, scans, base_iso, base_src, a.out_dir / "hdr", a)
        except Exception as ex:
            failed.append(g["key"])
            entry["error"] = f"{type(ex).__name__}: {ex}"
            print(f"ERROR {g['key']}: {entry['error']}", file=sys.stderr)
        index.append(entry)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "dataset.json").write_text(json.dumps(
        {"record_type": "training", "base_iso": base_iso, "matched_by": how, "groups": index}, indent=1))

    if phone_cct:
        print("LED setting -> phone estimate: "
              + ", ".join(f"{k}K -> {v:.0f}K" for k, v in sorted(phone_cct.items())))
        ordered = [phone_cct[k] for k in sorted(phone_cct)]
        if ordered != sorted(ordered):
            print("WARNING: the phone's estimates do not rise with the LED settings; "
                  "check the group labels", file=sys.stderr)
    print(f"done: {len(groups) - len(failed)} groups ok, {len(failed)} failed -> {a.out_dir}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
