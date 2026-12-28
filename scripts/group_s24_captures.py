#!/usr/bin/env python3
"""
group_s24_captures.py - Sort a folder of Open Camera RAW+JPG captures (Galaxy S24) by
  1. sensor / lens              (main, ultrawide, tele, front; read from the metadata of each file)
  2. exposure bracket           (the bracketed DNGs + their JPEGs + the merged HDR JPEG of one shot)

Needs dng_to_aiisp.py in the same folder (its DNG/EXIF reader is reused). No Pillow needed.

  python group_s24_captures.py DCIM/OpenCamera                              # report only, writes nothing
  python group_s24_captures.py DCIM/OpenCamera --date 2026-12-24 --out-dir hawaii
  python group_s24_captures.py DCIM/OpenCamera --out-dir hawaii --link      # hard links, no extra disk space

Output:
  <out>/<lens>/brackets/<capture>/   complete brackets: N DNG + N JPEG (+ HDR JPEG if there is one)
  <out>/<lens>/singles/              one DNG + its JPEG per shot
  <out>/<lens>/hdr_only/             HDR JPEGs whose exposures were not saved
  <out>/<lens>/other/                equal-exposure bursts, panoramas, noise-reduction shots
  <out>/<lens>/incomplete/<capture>/ something is missing or inconsistent; the report says what
  <out>/groups.json, <out>/groups.csv
<lens> is e.g. main_f5.4mm_4080x3060. The size is the raw active area, so binned and full-resolution
captures of one lens stay apart: each folder holds one sensor_model, as s24_dataset_to_aiisp.py requires.

How files are matched. Open Camera gives every file of one shot the same timestamp:
  IMG_20261224_101500.dng/.jpg            single shot
  IMG_20261224_101500_0, _1, _2 .dng/.jpg bracket exposures
  IMG_20261224_101500_HDR.jpg             merged HDR
A second shot within the same second gets an extra counter ("_0_1", "_HDR_1", or "_0 (1)"), which is kept
as a separate capture. The metadata then has to agree: one lens per capture, an exposure spread of at
least --min-ev stops across the bracket, and the same shutter/ISO in each DNG and its JPEG.

Files are copied unless --move or --link is given. The output folder may already hold files: new ones are
added and nothing is overwritten. A file that is already there with the same content is skipped; one with
the same name but different content is left alone and reported. groups.json and groups.csv are extended:
existing entries stay, and each file is listed once.
"""

import argparse
import csv
import filecmp
import json
import math
import os
import re
import shutil
import struct
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dng_to_aiisp as d2a          # noqa: E402

# "x.dng (1)": Android puts its duplicate counter after the extension for DNGs
FILE = re.compile(r"^(?P<stem>.+)\.(?P<ext>dng|jpe?g)(?: ?\((?P<dup>\d+)\))?$", re.I)
STEM = re.compile(r"^(?P<base>.*?(?P<stamp>\d{8}_\d{6})(?:\.\d{3})?(?P<utc>Z?))(?P<night>_Night)?"
                  r"(?:_(?P<tag>HDR|DRO|NR|PANO))?(?:_(?:EXP)?(?P<n1>\d{1,2}))?(?:_(?P<n2>\d{1,2}))?"
                  r"(?: ?\((?P<dup>\d+)\))?$")


# ---------------------------------------------------------------- metadata
def jpeg_exif(path):
    """The EXIF block of a JPEG as a d2a.Tiff, or None."""
    with open(path, "rb") as f:
        if f.read(2) != b"\xff\xd8":
            raise ValueError("not a JPEG file")
        while True:
            head = f.read(4)
            if len(head) < 4 or head[0] != 0xFF or head[1] in (0xDA, 0xD9):
                return None
            size = struct.unpack(">H", head[2:])[0] - 2
            body = f.read(size)
            if head[1] == 0xE1 and body[:6] == b"Exif\0\0":
                return d2a.Tiff(body[6:])


def read_meta(path, is_dng):
    m = {}
    if is_dng:
        s = d2a.scan(path)
        m.update(sensor_model=s["sensor_model"], active_wh=[s["active_hw"][1], s["active_hw"][0]])
        with open(path, "rb") as f, d2a.mmap.mmap(f.fileno(), 0, access=d2a.mmap.ACCESS_READ) as mm:
            t = d2a.Tiff(mm)
            _tags(t, d2a.find_raw_ifd(t)[1], m)
    else:
        t = jpeg_exif(path)
        if t is None:
            raise ValueError("no EXIF")
        _tags(t, {}, m)
    return m


def _tags(t, raw, m):
    def one(tag):
        return d2a._first(d2a._lookup(t, raw, tag))
    m.update(focal=one(37386), fnum=one(33437), eq35=one(41989) or None, iso=one(34855),
             exposure_s=one(33434), datetime=one(36867) or one(306), zoom=one(41988) or None)


def classify(focal, fnum, eq35):
    """Name of the S24 / S24+ lens. Only a label: files are grouped by the measured values."""
    if fnum and fnum < 2.0:
        return "main"                              # f/1.8, 24 mm equiv.
    if fnum and 2.3 <= fnum < 2.6:
        return "tele"                              # f/2.4, 67 mm equiv.
    if fnum and 2.1 <= fnum < 2.3:                 # f/2.2: ultrawide (13 mm equiv.) or front (~26 mm)
        if eq35:
            return "ultrawide" if eq35 < 19 else "front"
        if focal:
            return "ultrawide" if focal < 2.7 else "front"
    return "unknown-lens"


# ---------------------------------------------------------------- discovery
def discover(root, skip):
    files, ignored = [], []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or (skip and skip in p.resolve().parents):
            continue
        m = FILE.match(p.name)
        s = STEM.match(m["stem"]) if m and not p.name.startswith(".") else None
        if not s:                                  # .trashed-*, videos, edited copies, renamed files
            ignored.append(p)
            continue
        ext = ".dng" if m["ext"].lower() == "dng" else ".jpg"
        files.append({"path": p, "ext": ext, "base": s["base"], "stamp": s["stamp"], "utc": bool(s["utc"]),
                      "tag": s["tag"], "night": bool(s["night"]),
                      "n1": None if s["n1"] is None else int(s["n1"]),
                      "n2": None if s["n2"] is None else int(s["n2"]),
                      "dup": int(m["dup"] or s["dup"] or 0)})
    return files, ignored


def set_frames(files):
    """Turn the trailing numbers into (frame index, duplicate counter)."""
    by_base = defaultdict(list)
    for f in files:
        by_base[f["base"]].append(f)
    for members in by_base.values():
        plain = [f for f in members if not f["tag"]]
        has_zero = any(f["n1"] == 0 for f in plain)
        has_bare = any(f["n1"] is None for f in plain)
        for f in members:
            f["frame"] = None
            if f["tag"]:
                f["dup"] = f["dup"] or f["n1"] or 0
            elif f["n2"] is not None:
                f["frame"], f["dup"] = f["n1"], f["dup"] or f["n2"]
            elif f["n1"] is not None:
                if has_bare and not has_zero:      # x.jpg + x_1.jpg: two single shots in one second
                    f["dup"] = f["dup"] or f["n1"]
                else:
                    f["frame"] = f["n1"]
    return by_base


def ev(m):
    if not m or not m.get("exposure_s") or not m.get("iso"):
        return None
    return math.log2(m["exposure_s"] * m["iso"])


# ---------------------------------------------------------------- grouping
def build(files, a):
    captures = defaultdict(list)
    for f in files:
        # singles and bracket frames of one second are different shots; tagged files follow the frames
        captures[(f["base"], f["dup"])].append(f)
    groups = []
    for (base, dup), members in sorted(captures.items()):
        frames = [f for f in members if f["frame"] is not None]
        bare = [f for f in members if f["frame"] is None and f["tag"] in (None, "DRO")]
        tagged = [f for f in members if f["tag"] in ("HDR", "NR", "PANO")]
        name = base + (f"-{dup}" if dup else "")
        parts = [(name, frames + tagged)] if frames else ([(name, tagged)] if tagged else [])
        if bare:
            parts.append((name + ("_single" if parts else ""), bare))
        groups += [make_group(n, m, a) for n, m in parts]
    return groups


def make_group(name, members, a):
    problems, slots, extra = [], {}, []
    for f in members:
        key = (f["frame"], f["tag"] if f["tag"] != "DRO" else None, f["ext"])
        if key in slots:
            extra.append(f)
        else:
            slots[key] = f
    if extra:
        problems.append("more than one file for the same slot: " + ", ".join(str(f["path"]) for f in extra))
    for f in members:
        if f.get("error"):
            problems.append(f"{f['path'].name}: {f['error']}")

    idx = sorted({k[0] for k in slots if k[0] is not None})
    hdr = [f for f in members if f["tag"] == "HDR"]
    if idx:
        kind = "bracket"
        for i in idx:
            for ext in (".dng", ".jpg"):
                if (i, None, ext) not in slots:
                    problems.append(f"exposure _{i} has no {ext[1:].upper()}")
    elif hdr:
        kind = "hdr_only"
    elif any(f["tag"] for f in members if f["tag"] != "DRO"):
        kind = "other"
    else:
        kind = "single"
        for ext in (".dng", ".jpg"):
            if (None, None, ext) not in slots:
                problems.append(f"no {ext[1:].upper()}")

    # lens: the DNGs decide, JPEG EXIF fills in what is missing
    ranked = sorted(members, key=lambda f: f["ext"] != ".dng")
    metas = [f["meta"] for f in ranked if f.get("meta")]
    seen = {(round(m["focal"], 1), round(m["fnum"], 1)) for m in metas if m.get("focal") and m.get("fnum")}
    if len(seen) > 1:
        problems.append("files come from different lenses: " + ", ".join(f"{x}mm f/{y}" for x, y in sorted(seen)))

    def first(k):
        return next((m[k] for m in metas if m.get(k)), None)
    models = sorted({m["sensor_model"] for m in metas if m.get("sensor_model")})
    if len(models) > 1:
        problems.append("DNGs come from different sensor modes: " + ", ".join(models))

    # exposures
    evs = {}
    for i in idx or [None]:
        d, j = slots.get((i, None, ".dng")), slots.get((i, None, ".jpg"))
        ed, ej = ev(d and d.get("meta")), ev(j and j.get("meta"))
        if ed is not None and ej is not None and abs(ed - ej) > 0.2:
            problems.append(f"{d['path'].name} and {j['path'].name} have different exposures ({abs(ed - ej):.1f} EV)")
        evs[i] = ed if ed is not None else ej
    if kind == "bracket":
        known = [e for e in evs.values() if e is not None]
        if len(known) == len(idx) > 1 and max(known) - min(known) < a.min_ev:
            kind = "other"
            if hdr:
                problems.append("has an HDR JPEG but the exposures are all equal")
        elif len(known) < len(idx):
            problems.append("exposure time or ISO missing, bracket not verified")
        if kind == "bracket" and a.bracket_size and len(idx) != a.bracket_size:
            problems.append(f"{len(idx)} exposures, expected {a.bracket_size}")
    if kind != "bracket" or not known:
        rel = {}
    else:
        top = max(known)
        rel = {i: round(e - top, 2) for i, e in evs.items() if e is not None}

    zoom = max((m["zoom"] for m in metas if m.get("zoom")), default=None)
    notes = []
    if zoom and zoom > 1.01:
        notes.append(f"digital zoom {zoom:.2f}x: the JPEG may be cropped relative to the DNG")
    f0 = members[0]
    dt = first("datetime")
    day = f0["stamp"][:8]
    if f0["utc"] and dt:                           # UTC file names: use the local time in the EXIF
        day = str(dt)[:10].replace(":", "")
    return {"name": name, "kind": kind, "day": day, "members": members, "slots": slots, "ev": rel,
            "focal": first("focal"), "fnum": first("fnum"), "eq35": first("eq35"),
            "sensor_model": models[0] if models else None, "active_wh": first("active_wh"),
            "has_hdr": bool(hdr), "problems": problems, "notes": notes}


def name_lenses(groups):
    """Lens folder per group. Groups without a DNG join the folder of the same lens if it is unique."""
    eq = defaultdict(list)                         # DNGs lack the 35 mm value; take it from any JPEG of the lens
    for g in groups:
        g["sig"] = (round(g["focal"], 1) if g["focal"] else None, round(g["fnum"], 1) if g["fnum"] else None)
        if g["eq35"]:
            eq[g["sig"]].append(g["eq35"])
    sizes = defaultdict(set)
    for g in groups:
        if g["active_wh"]:
            sizes[g["sig"]].add(tuple(g["active_wh"]))
    for g in groups:
        focal, fnum = g["sig"]
        g["lens"] = classify(focal, fnum, min(eq[g["sig"]]) if eq[g["sig"]] else None)
        wh = tuple(g["active_wh"]) if g["active_wh"] else (
            next(iter(sizes[g["sig"]])) if len(sizes[g["sig"]]) == 1 else None)
        g["lens_dir"] = g["lens"] + (f"_f{focal:g}mm" if focal else "") + (f"_{wh[0]}x{wh[1]}" if wh else "")


# ---------------------------------------------------------------- output
def subfolder(g):
    if g["problems"]:
        return Path(g["lens_dir"]) / "incomplete" / g["name"]
    if g["kind"] == "bracket":
        return Path(g["lens_dir"]) / "brackets" / g["name"]
    return Path(g["lens_dir"]) / {"single": "singles"}.get(g["kind"], g["kind"])


def out_name(p):
    m = FILE.match(p.name)                         # "x.dng (1)" -> "x (1).dng"
    return f"{m['stem']} ({m['dup']}).{m['ext']}" if m["dup"] else p.name


def plan(groups):
    """[(source, relative target)]; same-named files from different source folders get a suffix."""
    out, used = [], set()
    for g in groups:
        for f in g["members"]:
            rel = subfolder(g) / out_name(f["path"])
            k = 2
            while str(rel).lower() in used:
                rel = subfolder(g) / f"{Path(out_name(f['path'])).stem}__copy{k}{Path(out_name(f['path'])).suffix}"
                k += 1
            used.add(str(rel).lower())
            f["target"] = rel
            out.append((f["path"], rel))
    return out


def status(src, dst):
    """new, present (same content already there) or conflict (something else has that name)."""
    if not os.path.lexists(dst):
        return "new"
    same = dst.is_file() and (os.path.samefile(src, dst) or filecmp.cmp(src, dst, shallow=False))
    return "present" if same else "conflict"


def transfer(src, dst, mode):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(dst):                       # appeared since the check
        raise FileExistsError(f"{dst} already exists")
    if mode == "link":
        os.link(src, dst)
    elif mode == "move" and src.stat().st_dev == dst.parent.stat().st_dev:
        os.rename(src, dst)
    else:                                          # finish under a temporary name: no half-written files
        part = dst.with_name(f"{dst.name}.{os.getpid()}.part")
        try:
            shutil.copy2(src, part)
            os.rename(part, dst)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        if mode == "move":
            src.unlink()


CSV_COLUMNS = ["file", "lens", "lens_folder", "kind", "capture", "complete", "ev_vs_longest", "role"]


def load_index(out):
    """Existing groups.json / groups.csv content. Stops the run if they cannot be extended safely."""
    index, columns, listed, newline = {"runs": [], "groups": []}, CSV_COLUMNS, set(), True
    jp, cp = out / "groups.json", out / "groups.csv"
    try:
        if jp.exists():
            index = json.loads(jp.read_text(encoding="utf-8"))
            if not all(isinstance(g["files"], list) and g["capture"] and g["lens_folder"] for g in index["groups"]):
                raise ValueError("unexpected content")
            index.setdefault("runs", [])
            with open(jp, "a"):                    # writable?
                pass
        if cp.exists() and cp.stat().st_size:
            with open(cp, newline="", encoding="utf-8-sig") as fh:
                rd = csv.DictReader(fh)
                columns = rd.fieldnames
                if not {"file", "capture"} <= set(columns or []):
                    raise ValueError("unexpected columns (was it saved with another separator?)")
                listed = {row["file"] for row in rd}
            with open(cp, "rb+") as fh:
                fh.seek(-1, os.SEEK_END)
                newline = fh.read(1) in b"\r\n"
    except PermissionError as ex:
        sys.exit(f"cannot write {ex.filename}; is it open in Excel? Close it and run again. Nothing was changed.")
    except (ValueError, KeyError, TypeError, AttributeError) as ex:
        sys.exit(f"the existing groups.json / groups.csv in {out} cannot be extended ({type(ex).__name__}: {ex}).\n"
                 "Move or rename it and run again. Nothing was changed.")
    return {"json": index, "columns": columns, "listed": listed, "newline": newline}


def update_index(out, old, groups, a, mode, added):
    """Add the files that are now in the output folder. Returns the number of new CSV rows."""
    index, changed = old["json"], False
    by_key = {(g["lens_folder"], g["capture"], g.get("kind"), g.get("complete")): g for g in index["groups"]}
    for row, g in zip(report_rows(groups), groups):
        here = [f for f in g["members"] if f["status"] == "present"]
        if not here:
            continue
        row["files"] = [f["target"].as_posix() for f in here]
        row["sources"] = [str(f["path"].resolve()) for f in here]
        entry = by_key.get((row["lens_folder"], row["capture"], row["kind"], row["complete"]))
        if entry is None:
            index["groups"].append(row)
            changed = True
        elif set(row["files"]) - set(entry["files"]):
            sources = entry.get("sources") or [None] * len(entry["files"])
            for name, src in zip(row["files"], row["sources"]):
                if name not in entry["files"]:
                    entry["files"].append(name)
                    sources.append(src)
            entry.update({k: v for k, v in row.items() if k not in ("files", "sources")}, sources=sources)
            changed = True
    if changed:
        index["runs"].append({"time": datetime.now().isoformat(timespec="seconds"), "input": str(a.input.resolve()),
                              "mode": mode, "files_added": added})
        part = out / f"groups.json.{os.getpid()}.part"
        part.write_text(json.dumps(index, indent=1), encoding="utf-8")
        os.replace(part, out / "groups.json")

    rows = []
    for g in groups:
        for f in g["members"]:
            name = f["target"].as_posix()
            if f["status"] == "present" and name not in old["listed"]:
                role = f["tag"] or ("" if f["frame"] is None else f"exposure {f['frame']}")
                rows.append(dict(zip(CSV_COLUMNS, [
                    name, g["lens"], g["lens_dir"], g["kind"], g["name"], not g["problems"],
                    "" if f["tag"] else g["ev"].get(f["frame"], ""), role])))
    if rows:
        path = out / "groups.csv"
        fresh = not path.exists() or not path.stat().st_size
        with open(path, "a", newline="", encoding="utf-8") as fh:
            if not old["newline"]:
                fh.write("\r\n")
            w = csv.DictWriter(fh, old["columns"], restval="", extrasaction="ignore")
            if fresh:
                w.writeheader()
            w.writerows(rows)
    return len(rows)


def report_rows(groups):
    return [{"lens": g["lens"], "lens_folder": g["lens_dir"], "capture": g["name"], "kind": g["kind"],
             "complete": not g["problems"], "has_hdr_jpeg": g["has_hdr"],
             "sensor_model": g["sensor_model"], "focal_mm": g["focal"], "f_number": g["fnum"],
             "equiv_35mm": g["eq35"], "ev_vs_longest": {str(k): v for k, v in sorted(g["ev"].items())},
             "files": [f["target"].as_posix() for f in g["members"]],
             "problems": g["problems"], "notes": g["notes"]} for g in groups]


def print_report(groups, ignored, a):
    for lens in sorted({g["lens_dir"] for g in groups}):
        gs = [g for g in groups if g["lens_dir"] == lens]
        ok = Counter(g["kind"] for g in gs if not g["problems"])
        bad = [g for g in gs if g["problems"]]
        no_hdr = sum(g["kind"] == "bracket" and not g["problems"] and not g["has_hdr"] for g in gs)
        print(f"\n{lens}: {sum(len(g['members']) for g in gs)} files")
        print(f"  {ok['bracket']} brackets" + (f" ({no_hdr} without an HDR JPEG)" if no_hdr else "")
              + f", {ok['single']} singles"
              + "".join(f", {ok[k]} {k}" for k in ("hdr_only", "other") if ok[k])
              + (f", {len(bad)} incomplete" if bad else ""))
        spreads = Counter(" / ".join(f"{v:+.1f}" for v in sorted(g["ev"].values()))
                          for g in gs if g["kind"] == "bracket" and not g["problems"])
        for s, n in spreads.most_common(3 if not a.verbose else None):
            print(f"    EV {s}: {n}x")
        for g in bad:
            print(f"  ! {g['name']}: " + "; ".join(g["problems"]))
        zoomed = [g["name"] for g in gs if g["notes"]]
        if zoomed:
            print(f"  note: digital zoom in {len(zoomed)} captures (JPEG may be cropped vs the DNG), see groups.json")
        if a.verbose:
            for g in gs:
                print(f"    {g['kind']:<9}{g['name']}  " + ", ".join(f["path"].name for f in g["members"]))
    if ignored:
        print(f"\nnot grouped ({len(ignored)}; no Open Camera DNG/JPEG name): "
              + ", ".join(p.name for p in ignored[:8]) + (" ..." if len(ignored) > 8 else ""))


# ---------------------------------------------------------------- driver
def parse_date(s):
    d = re.sub(r"[-/:]", "", s)
    if not re.fullmatch(r"\d{8}", d):
        raise argparse.ArgumentTypeError("use YYYY-MM-DD")
    return d


def main():
    ap = argparse.ArgumentParser(description="Group Open Camera captures by lens, then by exposure bracket")
    ap.add_argument("input", type=Path, help="folder with the DNG and JPG files (searched recursively)")
    ap.add_argument("--out-dir", type=Path, help="write the sorted folders here (default: report only)")
    ap.add_argument("--date", type=parse_date, action="append",
                    help="only this capture date, YYYY-MM-DD as in the file names; repeatable")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--move", action="store_true", help="move the files instead of copying")
    how.add_argument("--link", action="store_true", help="hard-link (same drive only, no extra disk space)")
    ap.add_argument("--bracket-size", type=int, default=3, help="exposures per bracket; 0 = any (default: 3)")
    ap.add_argument("--min-ev", type=float, default=0.5,
                    help="smallest exposure spread that counts as a bracket, in stops (default: 0.5)")
    ap.add_argument("-v", "--verbose", action="store_true", help="list every capture")
    a = ap.parse_args()

    if not a.input.is_dir():
        sys.exit(f"{a.input}: not a folder")
    out = a.out_dir.resolve() if a.out_dir else None
    if out == a.input.resolve():
        sys.exit("--out-dir must not be the input folder itself")
    if out and out.exists() and not out.is_dir():
        sys.exit(f"{a.out_dir} is a file, not a folder")

    files, ignored = discover(a.input, out)
    if a.date:                                     # UTC names can be a day off, those are filtered below
        files = [f for f in files if f["utc"] or f["stamp"][:8] in a.date]
        ignored = []
    if not files:
        sys.exit("no Open Camera DNG/JPEG files found" + (" for that date" if a.date else ""))
    set_frames(files)
    for f in files:
        try:
            f["meta"] = read_meta(f["path"], f["ext"] == ".dng")
        except Exception as ex:
            f["error"] = f"unreadable metadata ({type(ex).__name__}: {ex})"
    groups = build(files, a)
    if a.date:
        groups = [g for g in groups if g["day"] in a.date]
        if not groups:
            sys.exit("no captures on that date")
    name_lenses(groups)
    todo = plan(groups)

    n = Counter(f["ext"] for g in groups for f in g["members"])
    print(f"{sum(n.values())} files ({n['.dng']} DNG, {n['.jpg']} JPEG) in {len(groups)} captures")
    print_report(groups, ignored, a)
    if not out:
        print("\nreport only; add --out-dir FOLDER to sort the files")
        return

    mode = "move" if a.move else "link" if a.link else "copy"
    for g in groups:
        for f in g["members"]:
            f["status"] = status(f["path"], out / f["target"])
    state = {st: [f for g in groups for f in g["members"] if f["status"] == st]
             for st in ("new", "present", "conflict")}
    if state["present"]:
        print(f"\n{len(state['present'])} files are already in {a.out_dir} with the same content, skipped"
              + (" (their originals stay where they are)" if a.move else ""))
    if state["conflict"]:
        print(f"\n{len(state['conflict'])} files NOT written, a different file with that name is already there:")
        for f in state["conflict"]:
            print(f"  ! {f['path']} -> {f['target']}")
    stale = [g["name"] for g in groups
             if not g["problems"] and (out / g["lens_dir"] / "incomplete" / g["name"]).exists()]
    if stale:
        print("\nnow complete, but an earlier run left a copy in incomplete/ that you can delete: " + ", ".join(stale))
    todo = state["new"]
    if mode == "copy":
        need = sum(f["path"].stat().st_size for f in todo)
        probe = out
        while not probe.exists():
            probe = probe.parent
        if need > shutil.disk_usage(probe).free:
            sys.exit(f"not enough disk space: {need / 1e9:.1f} GB needed; try --link or --move")
    index = load_index(out)
    if todo or state["present"]:
        out.mkdir(parents=True, exist_ok=True)
    added = 0
    try:
        for f in todo:
            try:
                transfer(f["path"], out / f["target"], mode)
            except OSError as ex:
                sys.exit(f"stopped at {f['path']}: {ex}" + ("\n--link needs the output on the same drive as the input"
                                                            if mode == "link" else ""))
            f["status"] = "present"
            added += 1
    finally:                                       # an interrupted run still indexes what it wrote
        rows = update_index(out, index, groups, a, mode, added)
    done = {"move": "moved", "link": "linked", "copy": "copied"}[mode]
    print(f"\n{done} {added} files -> {a.out_dir}" if added else "\nnothing new to write")
    print(f"index: {rows} files added to groups.csv and groups.json" if rows else "index: already up to date")
    sys.exit(1 if state["conflict"] else 0)


if __name__ == "__main__":
    main()
