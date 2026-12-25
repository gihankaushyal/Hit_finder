"""Tests for vote aggregation mode in run_patch_agg."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.evaluation.benchmark import run_patch_agg
from src.evaluation.metric_keys import TIEAWARE_KEYS
from src.evaluation.metrics import RECALL_FPR_KEYS


@pytest.fixture(autouse=True)
def _fake_jungfrau_assembly(fake_jungfrau_assembly_via_pipeline: None) -> None:
    pass


class _FixedScoreModel(torch.nn.Module):
    """Returns fixed softmax scores for every patch."""

    def __init__(self, hit_score: float) -> None:
        super().__init__()
        self._score = hit_score

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        score = self._score
        logit = np.log(score / (1 - score + 1e-9))
        logits = torch.zeros(batch, 2)
        logits[:, 1] = logit
        return logits


def _make_single_frame_session(tmp_path, frame: np.ndarray, label: int):
    """Write one-frame CXI and return session_map, session_ids.

    desc="Jungfrau 4M": an arbitrary-shape synthetic frame is not a real
    detector canvas for any of the 4 detector types, so the
    _fake_jungfrau_assembly fixture (above) is required to keep this
    shape-agnostic — real PADAssembler needs a full (2164, 2068) canvas.
    """
    import h5py

    cxi = tmp_path / "test.cxi"
    with h5py.File(cxi, "w") as f:
        f.create_dataset("entry_1/data_1/data", data=frame[np.newaxis])
        f.create_dataset("entry_1/labels/hit", data=np.array([label], dtype=np.float32))
        f.create_dataset(
            "entry_1/instrument_1/detector_1/description", data=b"Jungfrau 4M"
        )
    return {"s0": cxi}, ["s0"]


def test_vote_aggregation_all_patches_hit(tmp_path):
    # Frame 896×896 → 4×4=16 tiles of 224×224
    # Model always scores 0.8 → all tiles are "hit" → score = 16/16 = 1.0
    frame = np.zeros((896, 896), dtype=np.float32)
    session_map, session_ids = _make_single_frame_session(tmp_path, frame, label=1)
    model = _FixedScoreModel(hit_score=0.8)
    result = run_patch_agg(
        model, session_map, session_ids, aggregation="vote", device="cpu"
    )
    assert result["ap"] == pytest.approx(1.0, abs=1e-5)


def test_vote_aggregation_no_hits(tmp_path):
    # Model always scores 0.2 → no tiles hit → score = 0.0
    frame = np.zeros((896, 896), dtype=np.float32)
    session_map, session_ids = _make_single_frame_session(tmp_path, frame, label=0)
    model = _FixedScoreModel(hit_score=0.2)
    result = run_patch_agg(
        model, session_map, session_ids, aggregation="vote", device="cpu"
    )
    # Only non-hit frames → AP=0 (no positives in session)
    assert result["ap"] == pytest.approx(0.0, abs=1e-5)


def test_max_aggregation_backward_compat(tmp_path):
    frame = np.zeros((448, 448), dtype=np.float32)
    session_map, session_ids = _make_single_frame_session(tmp_path, frame, label=1)
    model = _FixedScoreModel(hit_score=0.9)
    result = run_patch_agg(
        model, session_map, session_ids, aggregation="max", device="cpu"
    )
    assert result["ap"] == pytest.approx(1.0, abs=1e-5)


def test_run_patch_agg_default_aggregation_is_max(tmp_path):
    # Calling without aggregation= keyword must not raise
    frame = np.zeros((448, 448), dtype=np.float32)
    session_map, session_ids = _make_single_frame_session(tmp_path, frame, label=1)
    model = _FixedScoreModel(hit_score=0.9)
    result = run_patch_agg(model, session_map, session_ids, device="cpu")
    assert "ap" in result


def _two_frame_session(tmp_path):
    """One session, two frames (labels 1 and 0), Jungfrau desc as above."""
    import h5py

    cxi = tmp_path / "two.cxi"
    frames = np.zeros((2, 448, 448), dtype=np.float32)
    with h5py.File(cxi, "w") as f:
        f.create_dataset("entry_1/data_1/data", data=frames)
        f.create_dataset("entry_1/labels/hit", data=np.array([1, 0], dtype=np.float32))
        f.create_dataset(
            "entry_1/instrument_1/detector_1/description", data=b"Jungfrau 4M"
        )
    return {"s0": cxi}, ["s0"]


def test_run_patch_agg_reports_recall_at_fixed_fpr(tmp_path):
    session_map, ids = _two_frame_session(tmp_path)
    plain = run_patch_agg(_FixedScoreModel(0.8), session_map, ids, device="cpu")
    # opt-in: validation pays for neither the recall keys nor the scores
    assert not set(RECALL_FPR_KEYS) & set(plain) and "scores" not in plain
    out = run_patch_agg(
        _FixedScoreModel(0.8), session_map, ids, device="cpu", return_test_metrics=True
    )
    for key in RECALL_FPR_KEYS:
        assert key in out
    # both frames score 1.0 (tied): recall 0 at FPR 0
    assert out["recall_at_fpr_1e-2"] == 0.0 and out["fpr_at_fpr_1e-2"] == 0.0
    assert out["max_recall_at_fpr_1e-3"] == 0.0


def test_run_patch_agg_returns_per_frame_scores_on_request(tmp_path):
    session_map, ids = _two_frame_session(tmp_path)
    out = run_patch_agg(
        _FixedScoreModel(0.8), session_map, ids, device="cpu", return_test_metrics=True
    )
    sc = out["scores"]
    assert sc["y_true"].tolist() == [1, 0]
    assert sc["vote"].tolist() == [1.0, 1.0]
    assert sc["vote"].dtype == np.float32 and sc["y_true"].dtype == np.int8
    assert sc["max"].shape == (2,) and sc["session"].tolist() == ["s0", "s0"]


def test_run_patch_agg_with_no_frames_keeps_every_recall_key_nan(tmp_path):
    out = run_patch_agg(
        _FixedScoreModel(0.8),
        {"s0": tmp_path / "missing.cxi"},
        ["s0"],
        device="cpu",
        return_test_metrics=True,
    )
    assert all(np.isnan(out[k]) for k in (*RECALL_FPR_KEYS, *TIEAWARE_KEYS))


def test_run_patch_agg_reports_tie_aware_ap_and_auc_for_the_test_only(tmp_path):
    session_map, ids = _two_frame_session(tmp_path)  # labels [1, 0]
    plain = run_patch_agg(_FixedScoreModel(0.8), session_map, ids, device="cpu")
    assert not set(TIEAWARE_KEYS) & set(plain)
    out = run_patch_agg(
        _FixedScoreModel(0.8), session_map, ids, device="cpu", return_test_metrics=True
    )
    # both frames score 1.0: one tie group holding one hit and one non-hit
    assert out["ap_tieaware"] == 0.5 and out["auc_tieaware"] == 0.5


def test_recall_keys_use_the_aggregation_score_and_the_max_score_separately():
    from src.evaluation.benchmark import _recall_metrics
    from src.evaluation.metrics import recall_at_fpr

    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    # The two scores rank the frames differently: vote separates, max does not.
    vote = np.array([0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    max_score = np.array([0.2, 0.9, 0.95, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    out = _recall_metrics(y, vote, max_score)
    assert out["recall_at_fpr_1e-2"] == recall_at_fpr(y, vote, 1e-2)[0] == 1.0
    assert out["max_recall_at_fpr_1e-2"] == recall_at_fpr(y, max_score, 1e-2)[0]
    assert out["max_recall_at_fpr_1e-2"] == 0.0


class _PerFrameScoreModel(torch.nn.Module):
    """Patch scores taken in order from a list of per-frame score lists, one per call."""

    def __init__(self, frames: list[list[float]]) -> None:
        super().__init__()
        self._frames = iter(frames)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = torch.tensor(next(self._frames))
        assert len(scores) == x.shape[0]  # one forward per frame (4 patches)
        logits = torch.zeros(x.shape[0], 2)
        logits[:, 1] = torch.log(scores / (1 - scores))
        return logits


@pytest.mark.parametrize("aggregation", ["vote", "max"])
def test_headline_recall_follows_the_configured_aggregation(tmp_path, aggregation):
    from src.evaluation.metrics import recall_at_fpr

    session_map, ids = _two_frame_session(tmp_path)  # labels [1, 0], 4 patches each
    # Hit frame: one strong tile (vote 0.25, max 0.99). Non-hit: four mid tiles
    # (vote 1.0, max 0.6). Vote ranks the non-hit first, max the hit.
    model = _PerFrameScoreModel([[0.99, 0.1, 0.1, 0.1], [0.6, 0.6, 0.6, 0.6]])
    out = run_patch_agg(
        model, session_map, ids, device="cpu", aggregation=aggregation,
        return_test_metrics=True,
    )  # fmt: skip
    y, sc = out["scores"]["y_true"], out["scores"]
    expected = recall_at_fpr(y, sc[aggregation], 1e-2)[0]
    assert out["recall_at_fpr_1e-2"] == expected
    assert out["recall_at_fpr_1e-2"] == (0.0 if aggregation == "vote" else 1.0)
    assert out["max_recall_at_fpr_1e-2"] == 1.0  # always the max-tile score
    assert out["ap_tieaware"] == (0.5 if aggregation == "vote" else 1.0)
    assert out["auc_tieaware"] == (0.0 if aggregation == "vote" else 1.0)


def test_scores_keep_session_ids_aligned_with_labels(tmp_path):
    import h5py

    session_map = {}
    for sid, labels in (("s0", [1, 0]), ("s1", [0, 0])):
        cxi = tmp_path / f"{sid}.cxi"
        with h5py.File(cxi, "w") as f:
            f.create_dataset(
                "entry_1/data_1/data", data=np.zeros((2, 448, 448), np.float32)
            )
            f.create_dataset("entry_1/labels/hit", data=np.array(labels, np.float32))
            f.create_dataset(
                "entry_1/instrument_1/detector_1/description", data=b"Jungfrau 4M"
            )
        session_map[sid] = cxi
    out = run_patch_agg(
        _FixedScoreModel(0.8), session_map, ["s0", "s1"], device="cpu",
        return_test_metrics=True,
    )  # fmt: skip
    assert out["scores"]["session"].tolist() == ["s0", "s0", "s1", "s1"]
    assert out["scores"]["y_true"].tolist() == [1, 0, 0, 0]


def test_a_nan_max_tile_score_leaves_the_aggregation_keys_and_warns():
    from src.evaluation.benchmark import _recall_metrics

    y = np.array([1, 1, 0, 0, 0])
    vote = np.array([0.9, 0.8, 0.1, 0.1, 0.1])
    max_score = np.array([0.9, np.nan, 0.1, 0.1, 0.1])
    with pytest.warns(UserWarning, match="1 non-finite max-tile score.*s0, s1"):
        out = _recall_metrics(y, vote, max_score, ["s0", "s1"])
    assert out["recall_at_fpr_1e-2"] == 1.0  # the headline survives
    assert all(np.isnan(out[f"max_{k}_at_fpr_{t}"]) for k in ("recall", "fpr")
               for t in ("1e-3", "1e-2"))  # fmt: skip


class _NanFirstPatchModel(torch.nn.Module):
    """Scores every patch 0.8, except the first patch of the first call: NaN.

    run_patch_agg makes one call per frame (a 448x448 frame has 4 tiles, below the
    inference batch size), so the first call is frame 0 of session s0, the hit frame.
    """

    def __init__(self) -> None:
        super().__init__()
        self._calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(x.shape[0], 2)
        logits[:, 1] = float(np.log(0.8 / 0.2))
        if self._calls == 0:
            logits[0] = float("nan")
        self._calls += 1
        return logits


def _two_session_map(tmp_path):
    """s0 = [hit, non-hit], s1 = [non-hit, non-hit]; 448x448 frames (4 tiles each)."""
    import h5py

    session_map = {}
    for sid, labels in (("s0", [1, 0]), ("s1", [0, 0])):
        cxi = tmp_path / f"{sid}.cxi"
        with h5py.File(cxi, "w") as f:
            f.create_dataset(
                "entry_1/data_1/data", data=np.zeros((2, 448, 448), np.float32)
            )
            f.create_dataset("entry_1/labels/hit", data=np.array(labels, np.float32))
            f.create_dataset(
                "entry_1/instrument_1/detector_1/description", data=b"Jungfrau 4M"
            )
        session_map[sid] = cxi
    return session_map


def test_a_nan_frame_score_gives_nan_headline_keys_and_keeps_the_scores(tmp_path):
    with pytest.warns(UserWarning, match="1 non-finite score.*s0, s1"):
        out = run_patch_agg(
            _NanFirstPatchModel(), _two_session_map(tmp_path), ["s0", "s1"],
            device="cpu", aggregation="max", return_test_metrics=True,
        )  # fmt: skip
    for key in ("ap", "auc_roc", "f1", "threshold", *TIEAWARE_KEYS):
        assert np.isnan(out[key]), key
    assert all(
        np.isnan(out[k]) for k in out if "at_fpr" in k
    )  # same array as the headline
    assert set(out["scores"]) == {"y_true", "vote", "max", "session"}
    assert int(np.isnan(out["scores"]["max"]).sum()) == 1  # the frame stays inspectable
    assert np.isfinite(out["scores"]["vote"]).all()


def test_a_nan_patch_under_vote_keeps_the_headline_and_nans_the_max_breakdown(tmp_path):
    with pytest.warns(UserWarning, match="1 non-finite patch score.* 1 frame.*s0, s1"):
        out = run_patch_agg(
            _NanFirstPatchModel(), _two_session_map(tmp_path), ["s0", "s1"],
            device="cpu", aggregation="vote", return_breakdown=True,
        )  # fmt: skip
    assert all(np.isfinite(out[k]) for k in ("ap", "auc_roc", "f1"))
    assert np.isnan(out["ap_max"]) and np.isnan(out["auc_max"])
    assert np.isfinite(out["ap_vote_tieaware"])
    assert np.isfinite(out["auc_vote_tieaware"])


def test_a_nan_patch_under_vote_with_test_metrics_nans_only_the_max_recall_keys(
    tmp_path,
):
    with pytest.warns(UserWarning, match="1 non-finite patch score"):
        out = run_patch_agg(
            _NanFirstPatchModel(), _two_session_map(tmp_path), ["s0", "s1"],
            device="cpu", aggregation="vote", return_test_metrics=True,
        )  # fmt: skip
    assert out["scores"]["vote"][0] == pytest.approx(
        0.75
    )  # 3 of 4 tiles vote; the NaN one does not
    assert np.isfinite(out["recall_at_fpr_1e-2"])  # the vote score is the headline here
    assert np.isnan(out["max_recall_at_fpr_1e-2"])
    assert (
        np.isnan(out["scores"]["max"]).sum() == 1
        and np.isfinite(out["scores"]["vote"]).all()
    )


def test_finite_scores_emit_no_non_finite_warning(tmp_path, recwarn):
    run_patch_agg(
        _FixedScoreModel(0.8), _two_session_map(tmp_path), ["s0", "s1"],
        device="cpu", return_test_metrics=True, return_breakdown=True,
    )  # fmt: skip
    assert not [w for w in recwarn if "non-finite" in str(w.message)]


class _AllNanModel(torch.nn.Module):
    """A diverged model: NaN logits for every patch."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0], 2), float("nan"))


def test_a_fully_diverged_model_under_vote_gives_nan_headline_keys(tmp_path):
    with pytest.warns(UserWarning, match="4 non-finite score.*s0, s1"):
        out = run_patch_agg(
            _AllNanModel(), _two_session_map(tmp_path), ["s0", "s1"],
            device="cpu", aggregation="vote", return_test_metrics=True,
        )  # fmt: skip
    for key in ("ap", "auc_roc", "f1", "threshold"):
        assert np.isnan(out[key]), key  # not an all-zero vote that ties into a number
    assert np.isnan(out["scores"]["vote"]).all()
