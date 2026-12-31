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
The lowlight group keeps all colour labels as phone estimates (no known illuminant). It uses the same
noise-weighted merge as the others; if it is too dark to align, hold the phone still.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dng_to_aiisp as d2a          # noqa: E402
import hdr_burst_to_aiisp as hdr    # noqa: E402

# ---------------------------------------------------------------- discovery
def discover(root):
    """[{key, stamp, folder, dngs, jpegs (one per DNG), hdr_jpeg}] in capture order."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".dng", ".jpg", ".jpeg"))
    raw_groups = {}
    for p in files:
        m = d2a.STAMP.search(p.name)
        key = (str(p.parent.relative_to(root)), m.group(0) if m else "")
        raw_groups.setdefault(key, []).append(p)

    groups, problems = [], []
    for (folder, stamp), members in raw_groups.items():
        key = stamp or folder
        dngs = [p for p in members if p.suffix.lower() == ".dng"]
        jpgs = [p for p in members if p.suffix.lower() != ".dng"]
        if not dngs:                       # e.g. thumbnails of an earlier run
            print(f"skipped {len(jpgs)} JPEG(s) without DNGs: {folder}/{jpgs[0].name} ...")
            continue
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


def assign(groups, conds, by_order):
    def names(g, line):
        return d2a.names_capture(line, g["stamp"], Path(g["folder"]).name or None)

    hits = [[c for c in conds if names(g, c["line"])] for g in groups]
    if all(len(h) == 1 for h in hits) and len({id(h[0]) for h in hits}) == len(groups):
        return [h[0] for h in hits], "file/folder name in the conditions file"
    if by_order and len(conds) == len(groups):
        return conds, "line order = capture order (--by-order)"
    sys.exit("cannot match the conditions to the groups.\n"
             f"groups ({len(groups)}): " + ", ".join(g["key"] for g in groups) + "\n"
             f"condition lines ({len(conds)}):\n" + "\n".join("  " + c["line"] for c in conds) + "\n"
             "Write each group's timestamp on its line, or pass --by-order if the lines are in capture order.")


# ---------------------------------------------------------------- per exposure
def do_frames(group, cond, scans, base_iso, base_src, out):
    results = []
    pairs = dict(zip(group["dngs"], group["jpegs"]))
    original = d2a.find_jpeg
    d2a.find_jpeg = lambda dng, jpeg_dir=None: pairs[dng]
    try:
        for dng in group["dngs"]:
            jp = d2a.process(dng, out, "training", scans[dng], base_iso, base_src, crop="auto",
                             cond=cond, group=group["key"])
            results.append((jp.stem, json.loads(jp.read_text())))
    finally:
        d2a.find_jpeg = original
    return results


# ---------------------------------------------------------------- merged HDR
def do_hdr(group, cond, scans, base_iso, base_src, out, a):
    jpg = group["hdr_jpeg"]
    crop = hdr.training_crop(jpg, scans[group["dngs"][0]])
    frames = [hdr.load_frame(p, crop) for p in group["dngs"]]
    hdr.check_group(frames)
    frames.sort(key=lambda f: f["E"])
    middle = frames[len(frames) // 2]["path"].name                   # the base image of Open Camera's HDR alignment
    frames, anchor, areport, scene = hdr.register(frames, crop, a.sat_frac, not a.no_align, middle=True)
    if len(frames) < 2 or frames[anchor]["path"].name != middle:
        raise ValueError("the exposures show different pictures, no merge that fits the HDR JPEG")
    e_ref = frames[-1]["E"]
    b = hdr.block_size(frames[0]["mosaic"].shape[1])
    bc = b * int(np.ceil(hdr.MIN_CHECK_BLOCK / b))
    extra = {"scene_check": scene}
    if areport:
        extra["alignment"] = {"anchor": frames[anchor]["path"].name, "frames": areport}
    keep = dropped = moment = None
    if not a.no_deghost:
        keep, dropped, extra["deghost"], moment = hdr.deghost_masks(frames, anchor, e_ref, a.sat_frac,
                                                            a.ghost_threshold, bc)
    merged, ref, ceil, mstats, dom, no_frame = hdr.merge(frames, a.sat_frac, keep, moment, anchor)
    codes, comp = hdr.compand(merged, ref, ceil, a.compand_bits)
    check, dis, compared = hdr.artifact_check(frames, merged, ref, a.sat_frac, a.ghost_threshold, bc, keep,
                                               extra.get("deghost", {}).get("dropped_fraction", 0.0))
    extra["artifact_check"] = check

    name = f"{re.sub(r'[^A-Za-z0-9_-]+', '-', group['key'])}_{'lowlight' if cond['lowlight'] else str(cond['cct']) + 'K'}_hdr"
    out.mkdir(parents=True, exist_ok=True)
    thumb = hdr.make_thumbnail(out / (name + "_thumb.jpg"), frames, merged, ref, ceil, dom, no_frame,
                               check, dis, compared, b, name, dropped, bc)
    if thumb:
        extra["thumbnail"] = thumb.name
    # writes raw + an inference-type JSON, which make_training turns into the training sidecar
    raw_path, json_path = hdr.build_outputs(codes, comp, frames, ref, ceil, mstats, a.sat_frac, out, name, extra)
    meta, ref_info = hdr.make_training(json_path, frames, ref, jpg, cond, group["key"], base_iso, base_src)
    with open(out / "manifest.jsonl", "a") as f:
        f.write(json.dumps({"name": name, "group": group["key"], "cct": cond["cct"],
                            "reference": ref_info["file"], "reference_aligned": ref_info["aligned_with_raw"],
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
    if not hasattr(d2a, "find_condition"):
        sys.exit("dng_to_aiisp.py next to this script is older than it needs; update it from the same branch")
    cpath = a.conditions
    if cpath is None:
        found = [p for p in a.dataset.rglob("*") if p.name.lower() == d2a.CONDITIONS_NAME]
        if len(found) != 1:
            sys.exit(f"found {len(found)} 'Test conditions.txt' files; pass --conditions")
        cpath = found[0]
    groups = discover(a.dataset)
    conds, how = assign(groups, d2a.parse_conditions(cpath), a.by_order)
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
    if not hasattr(hdr, "make_training"):
        sys.exit("hdr_burst_to_aiisp.py next to this script is older than it needs; update it from the same branch")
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
