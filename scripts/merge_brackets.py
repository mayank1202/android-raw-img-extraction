#!/usr/bin/env python3
"""
merge_brackets.py - Merge every Open Camera bracket below a folder into one HDR raw each (hdr_burst_to_aiisp.py, many at once).

  python scripts/merge_brackets.py C:\\work\\data\\hawaii C:\\work\\data\\hawaii-hdr
  python scripts/merge_brackets.py hawaii hawaii-hdr --list          # only show what would be merged

A bracket is IMG_<date>_<time>_0.dng, _1.dng, _2.dng in one folder. For each one the output folder gets
  IMG_..._2_hdr.raw + .json     the merged picture (input of the ISP)
  IMG_..._HDR.jpg               the phone's own merged picture, copied, if there is one
  check/IMG_..._2_hdr_thumb.jpg check sheet: look here for ghosts (yellow = left out because something moved)
and merged.csv lists all captures with the verdict of the ghost check.
A DNG that is not part of a bracket is copied as it is.

The source folder is only read: nothing in it is changed or deleted. Run the same command again to continue after a stop;
finished captures are skipped. The gain is written relative to ISO 100, as our ISP does for single DNGs, so that a night
capture is treated as one.
"""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRAME = re.compile(r"^(?P<base>.+_\d{6,})_(?P<n>\d)$")
FIELDS = ["capture", "status", "ghost_check", "flagged_percent", "left_out_percent", "largest_shift_px", "sensor", "iso",
          "exposure_s", "folder", "note"]


def find(src, frames):
    """-> brackets [(base, [dngs])], singles [dng], odd [(base, why)]"""
    groups, singles, odd, seen = {}, [], [], set()
    for d, sub, names in os.walk(src):
        sub.sort()
        for n in sorted(names):
            p = Path(d) / n
            if p.suffix.lower() != ".dng":
                continue
            m = FRAME.match(p.stem)
            if m:
                groups.setdefault((d, m["base"]), []).append(p)
            elif p.name.lower() not in seen:
                seen.add(p.name.lower())
                singles.append(p)
    out, done = [], set()
    for (d, base), ps in sorted(groups.items(), key=lambda g: (g[0][1].lower(), -len(g[1]), g[0][0])):
        if base.lower() in done:                    # the same capture in a second folder
            continue
        done.add(base.lower())
        if len(ps) == frames:
            out.append((base, ps))
        else:
            odd.append((base, f"{len(ps)} of {frames} exposures in {d}"))
    return out, singles, odd


def phone_picture(base, folder):
    return next((p for p in folder.iterdir() if p.name.lower() == base.lower() + "_hdr.jpg"), None)


def ready(out, name):
    """The JSON is moved in last, so a capture with both files is complete."""
    raw, side = out / (name + ".raw"), out / (name + ".json")
    if not (raw.is_file() and side.is_file()):
        return None
    try:
        m = json.loads(side.read_text())
        return m if raw.stat().st_size == 2 * m["width"] * m["height"] else None
    except (ValueError, KeyError):
        return None


def copy(src, dst):
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        part = dst.with_name(dst.name + ".part")
        shutil.copy2(src, part)
        os.replace(part, dst)


def row(base, folder, m, status):
    h = m["hdr_burst"]
    c = h.get("artifact_check", {})
    s = [max(abs(v) for v in f["shift_yx_px"]) for f in h.get("alignment", {}).get("frames", []) if f.get("shift_yx_px")]
    rec = m["capture_record"]
    return dict(capture=base, status=status, ghost_check=c.get("verdict", ""),
                flagged_percent=round(100 * c.get("flagged_fraction", 0), 2),
                left_out_percent=round(100 * h.get("deghost", {}).get("dropped_fraction", 0), 2),
                largest_shift_px=round(max(s, default=0), 1), sensor=m["sensor_model"],
                iso=rec["extensions"]["android_dng"]["iso"], exposure_s=m["exposure_s"], folder=str(folder), note="")


def one(base, dngs, out, a):
    name = dngs[-1].stem + "_hdr"
    folder = dngs[0].parent
    m, status = ready(out, name), "done before"
    if m is None:
        with tempfile.TemporaryDirectory(dir=out, prefix=".part_") as t:
            r = subprocess.run([sys.executable, str(HERE / "hdr_burst_to_aiisp.py"), *map(str, dngs), "--out-dir", t,
                                "--name", name, "--base-iso", f"{a.base_iso:g}"], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            t = Path(t)
            m = ready(t, name) if r.returncode == 0 else None
            if m is None:
                why = (r.stderr.strip() or r.stdout.strip() or "no output").splitlines()[-1]
                return dict(capture=base, status="FAILED", folder=str(folder), note=why[:300])
            thumb = t / (name + "_thumb.jpg")
            if thumb.exists():
                os.replace(thumb, out / "check" / thumb.name)
            os.replace(t / (name + ".raw"), out / (name + ".raw"))
            os.replace(t / (name + ".json"), out / (name + ".json"))
        status = "merged"
    jpg = phone_picture(base, folder)
    if jpg:
        copy(jpg, out / (base + "_HDR.jpg"))
    return row(base, folder, m, status)


def main():
    ap = argparse.ArgumentParser(description="Merge every Open Camera bracket below a folder into one HDR raw each.")
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--frames", type=int, default=3, help="exposures per bracket (default 3)")
    ap.add_argument("--jobs", type=int, default=2, help="brackets at the same time, about 1.5 GB of memory each (default 2)")
    ap.add_argument("--base-iso", type=float, default=100.0, help="ISO of gain 1 (default 100, as in our ISP)")
    ap.add_argument("--list", action="store_true", help="only show what would be done")
    a = ap.parse_args()
    if not a.source.is_dir():
        sys.exit(f"{a.source}: no such folder")
    src, out = a.source.resolve(), a.out.resolve()
    if src == out or src in out.parents or out in src.parents:
        sys.exit("the output folder must be outside the source folder")
    brackets, singles, odd = find(src, a.frames)
    print(f"{len(brackets)} brackets, {len(singles)} single DNGs" + (f", {len(odd)} incomplete" if odd else ""))
    for base, why in odd:
        print(f"  NOT merged: {base}: {why}")
    if a.list or not brackets and not singles:
        for base, ps in brackets:
            print(f"  {base}  ({ps[0].parent})")
        return 0
    (out / "check").mkdir(parents=True, exist_ok=True)
    left = [(b, ps) for b, ps in brackets if ready(out, ps[-1].stem + "_hdr") is None]
    need = sum(ps[-1].stat().st_size * 1.1 + 6e6 for _, ps in left) + sum(p.stat().st_size for p in singles if not (out / p.name).exists())
    if shutil.disk_usage(out).free < need:
        sys.exit(f"not enough space in {out}: {need / 1e9:.1f} GB are needed")
    print(f"{len(left)} to merge, about {need / 1e9:.1f} GB", flush=True)

    rows = [dict(capture=b, status="NOT MERGED", note=why) for b, why in odd]
    for p in singles:
        copy(p, out / p.name)
        rows.append(dict(capture=p.stem, status="single, copied", folder=str(p.parent)))
    t0 = time.time()
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        jobs = {ex.submit(one, b, ps, out, a): b for b, ps in brackets}
        for i, f in enumerate(as_completed(jobs), 1):
            try:
                r = f.result()
            except Exception as e:
                r = dict(capture=jobs[f], status="FAILED", note=f"{type(e).__name__}: {e}"[:300])
            rows.append(r)
            print(f"[{i}/{len(jobs)}] {r['capture']}: {r['status']}" + (", look at the check sheet" if r.get("ghost_check") not in (None, "", "clean") else "")
                  + (f": {r['note']}" if r.get("note") else "") + f"  ({time.time() - t0:.0f} s)", flush=True)
    with open(out / "merged.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS, restval="")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["capture"]))

    bad = [r for r in rows if r["status"] in ("FAILED", "NOT MERGED")]
    look = [r for r in rows if r.get("ghost_check") not in (None, "", "clean")]
    ok = sum(r["status"] in ("merged", "done before") for r in rows)
    size = sum(p.stat().st_size for p in out.iterdir() if p.is_file())
    print(f"\n{ok} of {len(brackets) + len(odd)} brackets are merged, {size / 1e9:.1f} GB in {out}")
    if look:
        print(f"{len(look)} with possible ghosts, look at their sheets in {out / 'check'}:")
        for r in sorted(look, key=lambda r: -r["flagged_percent"]):
            print(f"  {r['capture']}: {r['flagged_percent']}% differs, {r['left_out_percent']}% left out")
    if bad:
        print(f"{len(bad)} NOT merged, keep their DNGs:")
        for r in bad:
            print(f"  {r['capture']}: {r['note']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
