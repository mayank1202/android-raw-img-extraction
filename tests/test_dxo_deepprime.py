"""Camera raws with a known answer: python -m pytest tests"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dxo_deepprime_to_sensorsim as X  # noqa: E402

BLACK, WHITE = 512.0, 16383
WB = np.array([2.0, 1.0, 1.5])                         # camera's gains
ESTIMATES = {"awb_gains", "awb_white_raw", "illuminant_cct", "illuminant_xy", "ccm_cam_to_srgb"}


def scene(h=1400, w=1800):
    r = np.random.default_rng(1)
    y = np.full((h, w), 0.3)
    for _ in range(900):
        a, b, s = r.integers(0, h - 10), r.integers(0, w - 10), r.integers(8, 120)
        y[a:a + s, b:b + s] = r.uniform(0.03, 0.8)
    return y


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Convert an invented RGGB photo whose JPEG shows the area starting at `origin`, warped by `k`."""
    def go(origin=(6, 15), k=0.0, iso=6400.0):
        y = scene()
        h, w = y.shape
        g = np.tile([[1 / WB[0], 1.0], [1.0, 1 / WB[2]]], (h // 2, w // 2))
        noise = np.random.default_rng(2).normal(0, 20, y.shape)
        mosaic = np.clip(np.rint(BLACK + y * g * (WHITE - BLACK) + noise), 0, WHITE).astype(np.uint16)
        jh, jw = h - 20, w - 24
        yy, xx = np.mgrid[0:jh, 0:jw].astype(float)
        r2 = ((yy - jh / 2) ** 2 + (xx - jw / 2) ** 2) / (jh ** 2 / 4 + jw ** 2 / 4)
        sy = np.rint(origin[0] + jh / 2 + (yy - jh / 2) * (1 + k * r2)).astype(int).clip(0, h - 1)
        sx = np.rint(origin[1] + jw / 2 + (xx - jw / 2) * (1 + k * r2)).astype(int).clip(0, w - 1)
        jpg = np.repeat((255 * y[sy, sx] ** (1 / 2.2)).astype(np.uint8)[..., None], 3, -1)
        raw = {"mosaic": mosaic, "cfa": [["R", "G"], ["G", "B"]], "black": np.full((2, 2), BLACK), "white": WHITE,
               "crop": None, "orientation": 1, "iso": iso, "exposure_s": 0.01, "f_number": 2.8, "focal_mm": 50.0,
               "wb": [*WB, 1.0], "cam_xyz": X.d2a.M_XYZ_TO_SRGB, "libraw": "test",
               "tags": {"Make": "ACME", "Model": "One"}}
        monkeypatch.setattr(X, "read_raw", lambda p: dict(raw))
        monkeypatch.setattr(X, "reference_jpeg", lambda p, r, s: (Path(s + ".jpg"), jpg, {"file": "ref.jpg"}))
        src = tmp_path / "photo.nef"
        src.write_bytes(b"x")
        e = X.convert(src, tmp_path, ("training", "inference"), 100.0)
        out = {}
        for m in ("training", "inference"):
            meta = json.loads((tmp_path / e[m]).read_text())
            n = meta.get("raw", meta)
            out[m] = meta, np.fromfile(tmp_path / m / (e["name"] + ".raw"), "<u2").reshape(n["height"], n["width"])
        npz = tmp_path / "training" / (e["name"] + "_gt.npz")
        return out, (np.load(npz)["ref_isp_rgb8"] if npz.exists() else None), mosaic, jpg
    return go


def keys(o):
    if isinstance(o, dict):
        return set(o) | set().union(*map(keys, o.values()), set())
    return set().union(*map(keys, o), set()) if isinstance(o, list) else set()


@pytest.mark.parametrize("origin", [(6, 15), (7, 12), (10, 12), (9, 11)])
def test_odd_window_keeps_colour_order_and_alignment(run, origin):
    out, ref, mosaic, jpg = run(origin)
    meta, codes = out["training"]
    x, y = meta["crop_origin"]
    assert x % 2 == 0 and y % 2 == 0                   # sensor-origin CFA == the file's CFA
    assert meta["cfa"] == out["inference"][0]["raw"]["cfa"] == "RGGB"
    h, w = codes.shape
    assert np.array_equal(codes, mosaic[y:y + h, x:x + w]) and np.array_equal(codes, out["inference"][1])
    jy, jx = y - origin[0], x - origin[1]
    assert np.array_equal(ref, jpg[jy:jy + h, jx:jx + w].transpose(2, 0, 1))


def test_distorted_jpeg_is_not_a_pixel_target(run):
    out, ref, mosaic, _ = run(k=0.01)
    assert ref is None and out["training"][0]["reference_output"]["aligned_with_raw"] is False
    assert out["training"][1].shape == mosaic.shape    # whole visible area


def test_estimates_only_in_training_and_gain_from_iso(run):
    out, *_ = run()
    train, infer = out["training"][0], out["inference"][0]
    assert not keys(infer) & ESTIMATES and not keys(train["capture_record"]) & ESTIMATES
    assert ESTIMATES <= set(train)
    assert train["awb_gains"] == pytest.approx(dict(zip("RGB", WB)))
    assert np.allclose(np.array(train["ccm_cam_to_srgb"]).sum(1), 1)
    assert infer["exposure"]["analog_gain"] == train["analog_gain"] == 64.0      # one photo, not "lowest = 1"


def test_unzip_stays_in_folder_and_ignores_junk(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        for n in ("d/A.NEF", "e/A.NEF", "../../evil.ARW", "__MACOSX/d/._A.NEF", "readme.txt"):
            f.writestr(n, n)
    got = X.unzip(z, tmp_path / "out")
    assert sorted(p.name for p in got) == ["A-2.NEF", "A.NEF", "evil.ARW"]
    assert all(p.parent == tmp_path / "out" for p in got)
