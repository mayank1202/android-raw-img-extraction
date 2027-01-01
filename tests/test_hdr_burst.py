"""Brackets with a known answer: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hdr_burst_to_aiisp as H  # noqa: E402

BLACK, WHITE, SAT = 64.0, 1023.0, 0.97
CFA = [["R", "G"], ["G", "B"]]
NEUTRAL = np.array([0.55, 1.0, 0.6], np.float32)
GAIN = {"0": 1 / 16, "1": 1 / 4, "2": 1.0}


def picture(seed, h=960, w=1280):
    """Brightness of an invented scene: bright top, dark bottom, boxes of all sizes."""
    r = np.random.default_rng(seed)
    y = np.linspace(0.5, 0.06, h)[:, None] * np.ones((1, w))
    for _ in range(250):
        a, b, s = r.integers(0, h - 20), r.integers(0, w - 20), r.integers(16, 200)
        y[a:a + s, b:b + s] *= r.uniform(0.6, 1.6)
    return np.clip(y, 0.004, 0.8).astype(np.float32)


def frame(monkey_store, name, light, seed=0):
    """light: (H, W) white light, 1 = white of the longest exposure in green."""
    h, w = light.shape
    n = np.tile(np.array([[NEUTRAL[0], 1.0], [1.0, NEUTRAL[2]]], np.float32), (h // 2, w // 2))
    k = GAIN[name[-1]]
    r = np.random.default_rng(seed + ord(name[-1]))
    raw = BLACK + light * n * k * (WHITE - BLACK) + r.normal(0, 1.0, light.shape)
    monkey_store[name] = np.clip(np.rint(raw), 0, WHITE).astype(np.float32)
    return name


@pytest.fixture
def store(monkeypatch):
    mosaics = {}

    def load(path, crop="active"):
        name = Path(path).stem
        m = mosaics[name]
        return dict(path=Path(name + ".dng"), info=dict(cfa=CFA, tiff=None, raw_ifd=None, black_2x2=[[BLACK] * 2] * 2, white=WHITE),
                    mosaic=m.copy(), black=np.full(m.shape, BLACK, np.float32), white=WHITE, t=0.01, iso=100.0,
                    E=GAIN[name[-1]], noise=(1e-4, 1.1e-6))
    monkeypatch.setattr(H, "load_frame", load)
    monkeypatch.setattr(H, "neutral_of", lambda info: NEUTRAL)
    return mosaics


def run(names):
    fr = sorted([H.load_frame(n + ".dng") for n in names], key=lambda f: f["E"])
    fr, a, _, scene = H.register(fr, "active", SAT)
    if len(fr) < 2:
        return fr, scene, None, None
    e = max(f["E"] for f in fr)
    keep, _, stats, moment = H.deghost_masks(fr, a, e, SAT, 0.1, 8)
    return fr, scene, H.merge(fr, SAT, keep, moment, a)[0], stats


def names(fr):
    return [f["path"].stem for f in fr]


def test_a_steady_scene_keeps_all_frames_and_its_light(store):
    y = picture(1)
    y[100:180, 600:680] = 6.0                                        # a lamp, burnt out in the longest frame
    fr, scene, m, stats = run([frame(store, f"a_{i}", y) for i in range(3)])
    assert names(fr) == ["a_0", "a_1", "a_2"] and not scene["left_out"]
    assert stats["clipped_anchor_kept_fraction"] == 0
    g = m[0::2, 1::2]
    assert np.median(np.abs(g / y[0::2, 1::2] - 1)) < 0.03
    assert abs(g[55:85, 305:335].mean() / 6.0 - 1) < 0.02            # the lamp's true brightness


def test_moved_a_little_is_the_same_scene(store):
    y = picture(2)
    fr, scene, _, _ = run([frame(store, f"a_{i}", np.roll(y, (6 * (2 - i), -10 * (2 - i)), (0, 1))) for i in range(3)])
    assert len(fr) == 3 and min(v for v in scene["correlation"].values()) > 0.6


@pytest.mark.parametrize("odd", [0, 1, 2])
@pytest.mark.parametrize("seed", range(4))
def test_a_frame_of_another_scene_is_left_out(store, odd, seed):
    fr, scene, m, _ = run([frame(store, f"a_{i}", picture(100 + seed if i == odd else 3 + seed)) for i in range(3)])
    assert scene["left_out"] == [f"a_{odd}.dng"], scene
    assert len(fr) == 2 and m is not None


@pytest.mark.parametrize("odd,kept", [(0, "a_1"), (2, "a_1")])
def test_with_a_target_picture_the_middle_exposure_stays_the_anchor(store, odd, kept):
    fr = [H.load_frame(frame(store, f"a_{i}", picture(9 if i == odd else 8)) + ".dng") for i in range(3)]
    fr, a, _, _ = H.register(fr, "active", SAT, middle=True)
    assert len(fr) == 2 and fr[a]["path"].stem == kept


def test_three_different_scenes_are_not_merged(store):
    fr, scene, m, _ = run([frame(store, f"a_{i}", picture(20 + i)) for i in range(3)])
    assert len(fr) == 1 and m is None and len(scene["left_out"]) == 2


def test_a_night_with_nothing_to_compare_is_kept(store):
    fr, scene, _, _ = run([frame(store, f"a_{i}", np.full((960, 1280), 0.003, np.float32)) for i in range(3)])
    assert len(fr) == 3


@pytest.mark.parametrize("dark", [0.1, 0.3])
def test_fireworks_get_no_dark_holes_and_stay_white(store, dark):
    y = picture(5) * dark
    light = []
    for i in range(3):                                               # a bright streak, somewhere else in every exposure
        z = y.copy()
        z[200:700, 300 + 200 * i:312 + 200 * i] = 8.0
        light.append(z)
    fr, _, m, stats = run([frame(store, f"a_{i}", light[i]) for i in range(3)])
    assert len(fr) == 3 and stats["clipped_anchor_kept_fraction"] > 0
    own = m[220:680, 702:710]                                        # the longest frame's streak
    g, r, b = own[0::2, 1::2], own[0::2, 0::2], own[1::2, 1::2]
    assert g.min() > 0.9                                             # before: dark sky, about 0.02
    assert abs((r / NEUTRAL[0]).mean() / g.mean() - 1) < 0.12 and abs((b / NEUTRAL[2]).mean() / g.mean() - 1) < 0.12
    for i in (0, 1):                                                 # the others' streaks do not show up
        assert m[220:680, 300 + 200 * i:312 + 200 * i].mean() < 0.15


def moved(h, w, dy, dx, cfa=CFA, seed=3):
    """Mosaics of fine texture (nothing finer than a lens shows) before and after an exact shift, in DN."""
    r = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]
    rad = np.hypot(fy, fx)
    S = np.fft.rfft2(r.normal(0, 1, (h, w))) * np.exp(-2 * (np.pi * 0.8 * rad) ** 2) / np.maximum(rad, 1 / h)
    f = lambda y, x: np.fft.irfft2(S * np.exp(2j * np.pi * (fy * y + fx * x)), (h, w))
    a, b = f(0, 0), f(dy, dx)
    lo, hi = a.min(), a.max()
    k = np.tile(np.array([[NEUTRAL["RGB".index(c)] for c in row] for row in cfa], np.float32), (h // 2, w // 2))
    return [(BLACK + k * (60 + 700 * (v - lo) / (hi - lo))).astype(np.float32) for v in (a, b)]


@pytest.mark.parametrize("cfa", [CFA, [["G", "B"], ["R", "G"]]])
def test_a_shifted_frame_stays_sharp(store, cfa):
    for dy, dx in ((1.3, -2.7), (5.0, 3.0), (-0.9, 0.6)):
        a, want = moved(256, 320, dy, dx, cfa)
        f = lambda: dict(mosaic=a.copy(), black=np.full(a.shape, BLACK, np.float32), white=WHITE, info=dict(cfa=cfa))
        g = f()
        H.shift_frame(g, dy, dx, SAT)
        mid = (slice(24, -24), slice(24, -24))
        plain = np.zeros_like(a)
        for y in (0, 1):
            for x in (0, 1):
                plain[y::2, x::2] = H._shift_bilinear(np.ascontiguousarray(a[y::2, x::2]), dy / 2, dx / 2)[0]
        err = lambda v: float(np.sqrt(np.mean((v - want)[mid] ** 2)))
        assert err(g["mosaic"]) < 0.65 * err(plain), (dy, dx, err(g["mosaic"]), err(plain))
        assert g["inside"][mid].all() and g["cover"][mid].all()


def test_nothing_rings_next_to_a_lamp(store):
    a = np.full((128, 128), BLACK + 50, np.float32)
    a[60:68, 60:68] = WHITE
    g = dict(mosaic=a.copy(), black=np.full(a.shape, BLACK, np.float32), white=WHITE, info=dict(cfa=CFA))
    H.shift_frame(g, 1.4, -0.7, SAT)
    v = g["mosaic"][g["inside"]]
    assert v.min() > BLACK + 49 and v.max() <= WHITE + 1e-3


def night(seed=7, h=960, w=1280, n=90, lamp=10.0):
    """A dark scene with small lamps: far too dark for the short exposure, apart from the lamps."""
    r = np.random.default_rng(seed)
    y = picture(seed, h, w) * 0.15
    at = [(int(r.integers(60, h - 60)), int(r.integers(60, w - 60))) for _ in range(n)]
    for a, b in at:
        y[a - 6:a + 7, b - 6:b + 7] = lamp * r.uniform(0.6, 1.2)
    return y, at


def lamp_values(m, at):
    return np.array([m[a - 3:a + 4, b - 3:b + 4].min() for a, b in at])


def test_a_dark_short_exposure_is_aligned_by_its_lamps(store):
    """Real case IMG_20261227_215749: "too little of the frame is well exposed", so the shortest frame stayed 20 pixels off and its dark
    background was cut into every lamp."""
    y, at = night()
    light = [np.roll(y, s, (0, 1)) for s in ((14, 26), (6, 12), (0, 0))]
    fr, _, m, _ = run([frame(store, f"a_{i}", light[i]) for i in range(3)])
    assert len(fr) == 3
    e = max(f["E"] for f in fr)
    f0 = [H.load_frame(f"a_{i}.dng") for i in range(3)]
    rep = H.align(f0, 2, e, SAT)
    assert np.abs(np.array(rep[0]["shift_yx_px"]) - (14, 26)).max() < 0.6 and np.abs(np.array(rep[1]["shift_yx_px"]) - (6, 12)).max() < 0.6
    v = lamp_values(m, at)
    assert np.median(v) > 2.5 and v.min() > 0.9                      # before: 0.01 in the lamps (a blue pixel of a lamp at 6 is at 3.6)


def test_lamps_that_are_off_in_the_short_exposure_stay_bright(store):
    """LED lamps flicker. The middle exposure is burnt out there, so the lamp is at least that bright: the short one is wrong."""
    y, at = night(8)
    off, _ = night(8, lamp=0.01)
    fr, _, m, _ = run([frame(store, f"a_{i}", (off, y, y)[i]) for i in range(3)])
    v = lamp_values(m, at)
    assert len(fr) == 3 and v.min() > 1.8                            # the middle exposure is white at 4, its blue at 2.4
    a, b = at[0][0] // 2 * 2, at[0][1] // 2 * 2
    assert abs(m[a, b] / NEUTRAL[0] / m[a, b + 1] - 1) < 0.1 and abs(m[a + 1, b + 1] / NEUTRAL[2] / m[a, b + 1] - 1) < 0.1


def test_a_burnt_out_edge_that_only_the_longest_frame_covers_is_white(store):
    """Real case IMG_20261229_065503: a magenta stripe along the left edge."""
    y = picture(9)
    y[:, :300] = 3.0
    light = [np.roll(y, (0, s), (0, 1)) for s in (-26, -16, 0)]
    for z, s in zip(light, (-26, -16, 0)):
        if s:
            z[:, :300 + s] = 3.0
    _, _, m, _ = run([frame(store, f"a_{i}", light[i]) for i in range(3)])
    edge = m[100:800, :8]
    g = edge[0::2, 1::2].mean()
    assert abs(edge[0::2, 0::2].mean() / NEUTRAL[0] / g - 1) < 0.12 and abs(edge[1::2, 1::2].mean() / NEUTRAL[2] / g - 1) < 0.12


def test_moving_lights_do_not_shift_a_still_night(store):
    """Fireworks and car lights: the short frame must not be moved onto them."""
    y, at = night(11, n=40)
    light = []
    for i in range(3):
        z = y.copy()
        z[300:600, 400 + 24 * i:430 + 24 * i] = 9.0                  # a large light that moves
        light.append(z)
    fr = sorted([H.load_frame(frame(store, f"a_{i}", light[i]) + ".dng") for i in range(3)], key=lambda f: f["E"])
    rep = H.align(fr, 2, 1.0, SAT)
    assert max(abs(v) for r in rep for v in r["shift_yx_px"]) < 1.0, rep
