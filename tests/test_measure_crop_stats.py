import importlib.util
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "measure_crop_stats",
    Path(__file__).resolve().parents[1] / "scripts" / "measure_crop_stats.py",
)
mcs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mcs)

H = W = 600


def _frame():
    valid = np.ones((H, W), dtype=bool)
    valid[:, 290:310] = False  # a vertical panel gap
    peaks = np.array([[5.0, 5.0], [300.0, 300.0], [320.0, 310.0], [590.0, 590.0]])
    return valid, peaks


def test_modes_differ_in_pad_exposure_and_always_contain_a_peak():
    valid, peaks = _frame()
    out = mcs.frame_crop_stats(valid, peaks, np.random.default_rng(0), draws=200)
    pad = {m: np.mean([r[1] for r in out[m]["rows"]]) for m in mcs.POSITIVE_MODES}
    assert pad["centred"] > 0  # corner peaks put the zero band in a centred crop
    assert pad["uniform+within_frame"] == 0.0
    assert out["hard_neg+within_frame"]["rows"], "negatives must still be found"
    assert all(r[1] == 0.0 for r in out["hard_neg+within_frame"]["rows"])
    for m in mcs.POSITIVE_MODES:
        assert all(r[2] >= 1 for r in out[m]["rows"]), f"{m}: crop without its peak"


def test_peaks_per_crop_counts_neighbours_and_eval_tiles_only_count_peak_tiles():
    valid, peaks = _frame()
    # window covering both central peaks only
    assert (
        mcs.peaks_in_window(peaks + mcs.PAD_BORDER_DEFAULT, 250 + 112, 250 + 112) == 2
    )
    tiles = mcs.eval_tile_stats(valid, peaks)
    assert tiles and all(t[2] >= 1 for t in tiles)
    s = mcs.summarise(tiles, positive=True)
    assert s["n"] == len(tiles) and set(s["peaks_hist"]) == {"1", "2", "3-4", "5+"}
    assert mcs.summarise([], positive=True) == {"n": 0}


def test_inframe_centring_shift_matches_the_clip():
    valid, peaks = _frame()  # 600x600 frame, 112 px pad band, 224 px crop
    shift = mcs.inframe_centring_shift(peaks, valid.shape)
    # (5,5) cannot be centred inside the frame: window clipped by 107 px;
    # (590,590) by 102 px; the two central peaks are centred.
    assert shift.tolist() == [107.0, 0.0, 0.0, 102.0]


def test_summarise_shift_weights_each_frame_equally():
    import pytest

    s = mcs.summarise_shift([np.array([0.0, 0.0, 0.0, 100.0]), np.array([50.0])])
    # frame 1: four peaks at weight 0.25; frame 2: one peak at weight 1
    assert s["n_frames"] == 2
    assert s["p_shifted"] == pytest.approx((0.25 + 1.0) / 2)
    # unshifted peaks count as 0 px in the first mean, and are left out of the second
    assert s["shift_mean_all_px"] == pytest.approx((0.25 * 100.0 + 50.0) / 2)
    assert s["shift_mean_when_shifted_px"] == pytest.approx(
        (0.25 * 100.0 + 50.0) / (0.25 + 1.0)
    )
    none_shifted = mcs.summarise_shift([np.zeros(3)])
    assert none_shifted["p_shifted"] == 0.0
    assert none_shifted["shift_mean_when_shifted_px"] is None  # nothing to average
    assert mcs.summarise_shift([]) == {"n_frames": 0}


def test_inframe_centring_shift_refuses_a_non_finite_centroid():
    import pytest

    valid, peaks = _frame()
    bad = np.vstack([peaks, [np.nan, 10.0]])
    with pytest.raises(ValueError, match="non-finite"):
        mcs.inframe_centring_shift(bad, valid.shape)


def test_inframe_centring_shift_equals_what_path_a_crop_does():
    """The helper must agree with the window the dataset's crop function really cuts."""
    from src.data.dataset import _crop_bounds, _path_a_crop

    h, w = 600, 700
    maps = mcs.stack_maps(np.ones((h, w), dtype=bool))
    ph, pw = maps.shape[:2]
    bounds = _crop_bounds(ph, pw, mcs.CROP, True)
    rng = np.random.default_rng(0)
    peaks = np.vstack(
        [
            rng.uniform(0, [w, h], size=(200, 2)),
            [[0.5, 0.5], [w - 0.5, h - 0.5], [100.5, 300.5], [336.5, 300.5]],
        ]
    )
    expected = mcs.inframe_centring_shift(peaks, (h, w))
    half = mcs.CROP // 2
    observed = []
    for p in peaks:
        padded = (p + mcs.PAD_BORDER_DEFAULT)[None].astype(np.float32)
        crop, _ = _path_a_crop(maps, padded, rng, ph, pw, mcs.CROP, None, bounds)
        top, left = int(crop[0, 0, mcs._ROW]), int(crop[0, 0, mcs._COL])
        cx, cy = int(round(float(padded[0, 0]))), int(round(float(padded[0, 1])))
        observed.append(max(abs(left - (cx - half)), abs(top - (cy - half))))
    assert np.array_equal(expected, np.array(observed, dtype=float))
    assert (
        0 < (expected > 0).mean() < 1
    )  # the set covers both shifted and centred peaks


def test_centred_within_frame_mode_keeps_its_peak_and_stays_off_the_pad():
    valid, peaks = _frame()
    out = mcs.frame_crop_stats(valid, peaks, np.random.default_rng(0), draws=100)
    rows = out["centred+within_frame"]["rows"]
    assert rows and all(r[2] >= 1 for r in rows)
    assert all(r[1] == 0.0 for r in rows)


def test_centred_within_frame_mode_is_wired_to_no_jitter_and_in_frame_bounds(
    monkeypatch,
):
    """The rows above also hold for a jittered in-frame crop, so pin the crop call itself."""
    from src.data.dataset import _crop_bounds

    calls = []
    real = mcs._path_a_crop

    def spy(maps, shifted, rng, ph, pw, size, jitter=None, bounds=None):
        calls.append((jitter, bounds, ph, pw))
        return real(maps, shifted, rng, ph, pw, size, jitter, bounds)

    monkeypatch.setattr(mcs, "_path_a_crop", spy)
    valid, peaks = _frame()
    draws = 3
    mcs.frame_crop_stats(valid, peaks, np.random.default_rng(0), draws=draws)
    modes = list(mcs.POSITIVE_MODES)  # one block of `draws` calls per positive mode
    assert len(calls) == draws * len(modes)
    block = modes.index("centred+within_frame")
    for jitter, bounds, ph, pw in calls[block * draws : (block + 1) * draws]:
        assert jitter is None  # centred, not jittered
        assert bounds == _crop_bounds(ph, pw, mcs.CROP, True)  # kept inside the frame
    assert mcs.POSITIVE_MODES["centred"] == (None, False)  # neighbours are untouched
    assert mcs.POSITIVE_MODES["uniform+within_frame"] == (
        mcs.POSITIVE_JITTER_EDGE_PAD,
        True,
    )
