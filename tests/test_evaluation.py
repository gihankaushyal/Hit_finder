import math

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.benchmark import (
    DETECTORS,
    SPLIT_CROSS_DETECTOR,
    SPLIT_IN_DOMAIN_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    build_lodo_folds,
    build_session_stratified_split,
    format_results_table,
    load_split_artifact,
    run_benchmark,
    run_fold,
    run_on_loader,
    save_split_artifact,
)
from src.evaluation.metrics import (
    RECALL_FPR_KEYS,
    RECALL_FPR_TARGETS,
    auc_roc,
    auc_roc_tieaware,
    average_precision,
    average_precision_tieaware,
    f1_at_optimal_threshold,
    recall_at_fpr,
    recall_at_fprs,
)


def test_average_precision_perfect():
    y_true = np.array([1, 1, 0, 0])
    y_score = np.array([0.9, 0.8, 0.2, 0.1])
    assert abs(average_precision(y_true, y_score) - 1.0) < 1e-6


def test_average_precision_known_value():
    # Sorted: (0.9,1), (0.8,0), (0.7,0), (0.6,1)
    # precision: [1.0, 0.5, 0.333, 0.5], recall: [0.5, 0.5, 0.5, 1.0]
    # recall_diff: [0.5, 0, 0, 0.5] -> AP = 1.0*0.5 + 0.5*0.5 = 0.75
    y_true = np.array([1, 0, 0, 1])
    y_score = np.array([0.9, 0.8, 0.7, 0.6])
    assert abs(average_precision(y_true, y_score) - 0.75) < 1e-6


def test_average_precision_no_positives():
    y_true = np.array([0, 0, 0])
    y_score = np.array([0.9, 0.5, 0.1])
    assert average_precision(y_true, y_score) == 0.0


def test_auc_roc_perfect():
    y_true = np.array([1, 1, 0, 0])
    y_score = np.array([0.9, 0.8, 0.2, 0.1])
    assert abs(auc_roc(y_true, y_score) - 1.0) < 1e-6


def test_auc_roc_inverted():
    # Worst possible predictor: every positive gets lower score than every negative
    y_true = np.array([0, 1])
    y_score = np.array([0.9, 0.1])
    assert abs(auc_roc(y_true, y_score) - 0.0) < 1e-6


def test_auc_roc_no_negatives():
    y_true = np.array([1, 1])
    y_score = np.array([0.9, 0.8])
    assert auc_roc(y_true, y_score) == 0.5


def test_f1_at_optimal_threshold_perfect():
    y_true = np.array([1, 1, 0, 0])
    y_score = np.array([0.9, 0.8, 0.2, 0.1])
    f1, thresh = f1_at_optimal_threshold(y_true, y_score)
    assert abs(f1 - 1.0) < 1e-6
    assert thresh == pytest.approx(0.8)


def test_f1_at_optimal_threshold_range():
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=100)
    y_score = rng.uniform(0, 1, size=100)
    f1, thresh = f1_at_optimal_threshold(y_true, y_score)
    assert 0.0 <= f1 <= 1.0
    assert y_score.min() <= thresh <= y_score.max()


def test_f1_at_optimal_threshold_known_value():
    # At threshold 0.6: pred=[1,1,0,0], TP=1,FP=1,FN=0 -> P=0.5,R=1.0,F1=0.667
    # At threshold 0.5: pred=[1,1,1,0], TP=1,FP=2,FN=0 -> P=0.33,R=1.0,F1=0.5
    # At threshold 0.9: pred=[1,0,0,0], TP=1,FP=0,FN=0 -> P=1.0,R=1.0,F1=1.0
    # Best: threshold=0.9, F1=1.0
    y_true = np.array([1, 0, 0, 0])
    y_score = np.array([0.9, 0.6, 0.5, 0.1])
    f1, thresh = f1_at_optimal_threshold(y_true, y_score)
    assert abs(f1 - 1.0) < 1e-6
    assert thresh == pytest.approx(0.9)


def test_f1_empty_input():
    f1, thresh = f1_at_optimal_threshold(np.array([]), np.array([]))
    assert f1 == 0.0
    assert np.isnan(thresh)


def test_detectors_constant():
    assert set(DETECTORS) == {"AGIPD", "JUNGFRAU_4M", "ePix10k", "Eiger4M"}
    assert len(DETECTORS) == 4


def test_build_lodo_folds_count():
    folds = build_lodo_folds()
    assert len(folds) == 4


def test_build_lodo_folds_structure():
    folds = build_lodo_folds()
    for fold in folds:
        assert "fold_id" in fold
        assert "test_detector" in fold
        assert "train_detectors" in fold
        assert fold["test_detector"] not in fold["train_detectors"]
        assert len(fold["train_detectors"]) == 3


def test_build_lodo_folds_all_detectors_tested():
    folds = build_lodo_folds()
    tested = {f["test_detector"] for f in folds}
    assert tested == set(DETECTORS)


def test_build_lodo_folds_fold1():
    folds = build_lodo_folds()
    fold1 = next(f for f in folds if f["fold_id"] == 1)
    assert fold1["test_detector"] == "AGIPD"
    assert set(fold1["train_detectors"]) == {"JUNGFRAU_4M", "ePix10k", "Eiger4M"}


def _make_sessions(n_train: int, n_test: int) -> list[dict]:
    sessions = [
        {
            "session_id": f"train_sess_{i}",
            "detector": "JUNGFRAU_4M",
            "frame_count": 100 + i,
        }
        for i in range(n_train)
    ]
    sessions += [
        {"session_id": f"test_sess_{i}", "detector": "AGIPD", "frame_count": 80 + i}
        for i in range(n_test)
    ]
    return sessions


def test_split_test_detector_sessions_held_out():
    sessions = _make_sessions(n_train=10, n_test=5)
    artifact = build_session_stratified_split(sessions, test_detector="AGIPD", seed=42)
    for sid, split in artifact["splits"].items():
        if sid.startswith("test_sess"):
            assert split == SPLIT_CROSS_DETECTOR


def test_split_train_sessions_get_three_way_split():
    sessions = _make_sessions(n_train=30, n_test=3)
    artifact = build_session_stratified_split(sessions, test_detector="AGIPD", seed=42)
    train_splits = [
        split
        for sid, split in artifact["splits"].items()
        if sid.startswith("train_sess")
    ]
    split_set = set(train_splits)
    assert SPLIT_TRAIN in split_set
    assert SPLIT_VAL in split_set
    assert SPLIT_IN_DOMAIN_TEST in split_set


def test_split_ratios_approximate():
    sessions = _make_sessions(n_train=100, n_test=20)
    artifact = build_session_stratified_split(sessions, test_detector="AGIPD", seed=42)
    train_splits = [
        s for sid, s in artifact["splits"].items() if sid.startswith("train_sess")
    ]
    n = len(train_splits)
    n_tr = sum(1 for s in train_splits if s == SPLIT_TRAIN)
    n_va = sum(1 for s in train_splits if s == SPLIT_VAL)
    n_te = sum(1 for s in train_splits if s == SPLIT_IN_DOMAIN_TEST)
    assert abs(n_tr / n - 0.80) < 0.05
    assert abs(n_va / n - 0.10) < 0.05
    assert abs(n_te / n - 0.10) < 0.05


def test_split_reproducible():
    sessions = _make_sessions(n_train=20, n_test=5)
    a1 = build_session_stratified_split(sessions, test_detector="AGIPD", seed=42)
    a2 = build_session_stratified_split(sessions, test_detector="AGIPD", seed=42)
    assert a1["splits"] == a2["splits"]


def test_split_artifact_metadata():
    sessions = _make_sessions(n_train=10, n_test=3)
    artifact = build_session_stratified_split(
        sessions, test_detector="AGIPD", fold=2, variant="strict_lodo", seed=42
    )
    assert artifact["fold"] == 2
    assert artifact["variant"] == "strict_lodo"
    assert artifact["test_detector"] == "AGIPD"
    assert "splits" in artifact


def test_save_load_split_artifact(tmp_path):
    sessions = _make_sessions(n_train=10, n_test=3)
    artifact = build_session_stratified_split(sessions, test_detector="AGIPD", seed=42)
    path = tmp_path / "fold1_strict.json"
    save_split_artifact(artifact, path)
    loaded = load_split_artifact(path)
    assert loaded == artifact


def _make_perfect_loader() -> DataLoader:
    """DataLoader where logits [2.197, 1.386, -1.386, -2.197] give AP=1.0."""
    y_true = torch.tensor([1, 1, 0, 0], dtype=torch.long)
    images = torch.zeros(4, 1, 4, 4)
    return DataLoader(TensorDataset(images, y_true), batch_size=4)


class _PerfectModel(torch.nn.Module):
    """Returns logits whose sigmoid gives [0.9, 0.8, 0.2, 0.1]."""

    _LOGITS = torch.tensor([2.197, 1.386, -1.386, -2.197])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._LOGITS[: x.shape[0]].unsqueeze(1)


class _PerfectModel2Class(torch.nn.Module):
    """2-class head (num_classes=2): softmax col-1 gives [0.9, 0.8, 0.2, 0.1]."""

    # col-0 logits are just negatives; col-1 logits match _PerfectModel
    _LOGITS = torch.tensor(
        [[-2.197, 2.197], [-1.386, 1.386], [1.386, -1.386], [2.197, -2.197]]
    )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._LOGITS[: x.shape[0]]


def test_run_on_loader_perfect_model():
    result = run_on_loader(_PerfectModel(), _make_perfect_loader(), device="cpu")
    assert abs(result["ap"] - 1.0) < 1e-4
    assert abs(result["auc_roc"] - 1.0) < 1e-4
    assert abs(result["f1"] - 1.0) < 1e-4
    assert "threshold" in result


def test_run_on_loader_two_class_head():
    """num_classes=2 model (LODO config) must produce 1-D scores via softmax[:,1]."""
    result = run_on_loader(_PerfectModel2Class(), _make_perfect_loader(), device="cpu")
    assert abs(result["ap"] - 1.0) < 1e-4
    assert abs(result["auc_roc"] - 1.0) < 1e-4
    assert abs(result["f1"] - 1.0) < 1e-4


def test_run_on_loader_keys():
    result = run_on_loader(_PerfectModel(), _make_perfect_loader(), device="cpu")
    assert set(result.keys()) == {"ap", "auc_roc", "f1", "threshold"}


def _make_cxi(
    tmp_path,
    name="test.cxi",
    n_frames=4,
    n_hits=2,
    shape=(500, 500),
    desc="Jungfrau 4M",
):
    """desc="Jungfrau 4M" by default: an arbitrary-shape synthetic frame is not
    a real detector canvas for any of the 4 detector types, so the
    _fake_jungfrau_assembly fixture (below) is required to keep this
    shape-agnostic — real PADAssembler needs a full (2164, 2068) canvas.
    """
    import h5py

    path = tmp_path / name
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "entry_1/data_1/data",
            data=rng.random((n_frames, *shape)).astype(np.float32),
        )
        labels = np.array(
            [1.0] * n_hits + [0.0] * (n_frames - n_hits), dtype=np.float32
        )
        f.create_dataset("entry_1/labels/hit", data=labels)
        if desc is not None:
            f.create_dataset(
                "entry_1/instrument_1/detector_1/description", data=desc.encode()
            )
    return path


@pytest.fixture(autouse=True)
def _fake_jungfrau_assembly(fake_jungfrau_assembly_via_pipeline: None) -> None:
    pass


def test_run_fold_returns_metrics_and_detector(tmp_path):
    path = _make_cxi(tmp_path)
    artifact = {
        "fold": 1,
        "variant": "strict_lodo",
        "test_detector": "AGIPD",
        "splits": {"sess_a": SPLIT_CROSS_DETECTOR, "sess_b": SPLIT_TRAIN},
    }
    result = run_fold(
        _PerfectModel2Class(), artifact, session_map={"sess_a": path}, device="cpu"
    )
    assert result["test_detector"] == "AGIPD"
    assert "ap" in result


def test_run_benchmark_covers_all_folds(tmp_path):
    shared = _make_cxi(tmp_path)
    sessions = [
        {"session_id": f"sess_{d}_{i}", "detector": d, "frame_count": 100}
        for d in ["AGIPD", "JUNGFRAU_4M", "ePix10k", "Eiger4M"]
        for i in range(5)
    ]
    session_map = {s["session_id"]: shared for s in sessions}
    folds = build_lodo_folds()
    artifacts = [
        build_session_stratified_split(
            sessions, test_detector=f["test_detector"], fold=f["fold_id"], seed=42
        )
        for f in folds
    ]
    results = run_benchmark(_PerfectModel2Class(), artifacts, session_map, device="cpu")
    for fold_id in range(1, 5):
        assert f"fold_{fold_id}" in results
    assert "mean_ap" in results
    assert "std_ap" in results


def test_format_results_table_contains_all_detectors():
    results = {
        "fold_1": {"ap": 0.85, "test_detector": "AGIPD"},
        "fold_2": {"ap": 0.82, "test_detector": "JUNGFRAU_4M"},
        "fold_3": {"ap": 0.78, "test_detector": "ePix10k"},
        "fold_4": {"ap": 0.90, "test_detector": "Eiger4M"},
        "mean_ap": 0.8375,
        "std_ap": 0.045,
    }
    table = format_results_table(results)
    for detector in ["AGIPD", "JUNGFRAU_4M", "ePix10k", "Eiger4M"]:
        assert detector in table
    assert "0.8375" in table or "0.84" in table


def test_format_results_table_with_oracle():
    results = {
        "fold_1": {"ap": 0.85, "test_detector": "AGIPD"},
        "fold_2": {"ap": 0.82, "test_detector": "JUNGFRAU_4M"},
        "fold_3": {"ap": 0.78, "test_detector": "ePix10k"},
        "fold_4": {"ap": 0.90, "test_detector": "Eiger4M"},
        "mean_ap": 0.8375,
        "std_ap": 0.045,
    }
    oracle = {"AGIPD": 0.95, "JUNGFRAU_4M": 0.93, "ePix10k": 0.88, "Eiger4M": 0.97}
    table = format_results_table(results, oracle_ap=oracle)
    assert "Oracle" in table
    assert "%" in table
    # AGIPD fold: oracle=0.95, model=0.85 -> rel gap = (0.95-0.85)/0.95*100 = 10.5%
    assert "10.5%" in table


# ---------------------------------------------------------------------------
# Issue 1: AP tie-breaking regression test (tied scores are ordered by index)
# ---------------------------------------------------------------------------


def test_average_precision_tie_breaking_pins_index_order():
    """Regression: tied scores are ordered by sample index, higher index first.

    y_true = [1, 0, 1, 0], y_score = [0.8, 0.8, 0.5, 0.5] is read in index order
    1, 0, 3, 2 (labels 0, 1, 0, 1), giving AP = 0.5.
    """
    y_true = np.array([1, 0, 1, 0])
    y_score = np.array([0.8, 0.8, 0.5, 0.5])
    assert abs(average_precision(y_true, y_score) - 0.5) < 1e-6


def test_average_precision_tie_breaking_all_same_score():
    """When all scores are identical, AP is set by the sample order alone."""
    y_true = np.array([1, 0, 1, 0, 0])
    y_score = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    # 2 positives out of 5 — all tied, so precision at each step = cumulative TP/rank
    # order by index descending (4,3,2,1,0) → labels [0,0,1,0,1]
    # tp=[0,0,1,1,2], p=[0,0,1/3,1/4,2/5], recall=[0,0,0.5,0.5,1.0]
    # recall_diff=[0,0,0.5,0,0.5], AP = 1/3*0.5 + 2/5*0.5 = 1/6 + 1/5 = 11/30
    expected = 1 / 3 * 0.5 + 2 / 5 * 0.5
    assert abs(average_precision(y_true, y_score) - expected) < 1e-6


# ---------------------------------------------------------------------------
# Issue 2: run_benchmark raises on fold=None
# ---------------------------------------------------------------------------


def test_run_benchmark_raises_on_none_fold():
    artifact_no_fold = {
        "fold": None,
        "test_detector": "AGIPD",
        "splits": {"sess_a": SPLIT_CROSS_DETECTOR},
    }
    with pytest.raises(ValueError, match="fold=None"):
        run_benchmark(_PerfectModel2Class(), [artifact_no_fold], session_map={})


# ---------------------------------------------------------------------------
# Issue 3: std_ap uses sample std (ddof=1)
# ---------------------------------------------------------------------------


def test_run_benchmark_std_ap_uses_sample_std(tmp_path):
    """std_ap must use ddof=1 (sample std), not ddof=0 (population std)."""
    shared = _make_cxi(tmp_path)
    sessions = [
        {"session_id": f"sess_{d}_{i}", "detector": d, "frame_count": 100}
        for d in ["AGIPD", "JUNGFRAU_4M", "ePix10k", "Eiger4M"]
        for i in range(5)
    ]
    session_map = {s["session_id"]: shared for s in sessions}
    folds = build_lodo_folds()
    artifacts = [
        build_session_stratified_split(
            sessions, test_detector=f["test_detector"], fold=f["fold_id"], seed=42
        )
        for f in folds
    ]
    results = run_benchmark(_PerfectModel2Class(), artifacts, session_map, device="cpu")
    ap_values = [results[f"fold_{i}"]["ap"] for i in range(1, 5)]
    expected_std = float(np.std(ap_values, ddof=1))
    assert abs(results["std_ap"] - expected_std) < 1e-9


# ---------------------------------------------------------------------------
# Issue 4: build_session_stratified_split raises for semi_supervised_lodo
# ---------------------------------------------------------------------------


def test_split_raises_for_semi_supervised():
    sessions = _make_sessions(n_train=10, n_test=3)
    with pytest.raises(NotImplementedError):
        build_session_stratified_split(
            sessions, test_detector="AGIPD", variant="semi_supervised_lodo"
        )


# ---------------------------------------------------------------------------
# Issue 5: run_on_loader returns NaN dict for empty DataLoader
# ---------------------------------------------------------------------------


def _make_empty_loader() -> DataLoader:
    """DataLoader with zero samples."""
    dataset = TensorDataset(torch.zeros(0, 1, 4, 4), torch.zeros(0, dtype=torch.long))
    return DataLoader(dataset, batch_size=4)


def test_run_on_loader_empty_returns_nan():
    result = run_on_loader(_PerfectModel(), _make_empty_loader(), device="cpu")
    assert set(result.keys()) == {"ap", "auc_roc", "f1", "threshold"}
    for key in ("ap", "auc_roc", "f1", "threshold"):
        assert np.isnan(result[key]), f"Expected NaN for '{key}', got {result[key]}"


class TestBreakdownMetrics:
    def test_counts_and_tie_gap(self):
        from src.evaluation.benchmark import _breakdown_metrics

        y = np.array([1, 1, 1, 0, 0, 0])
        vote = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.25])
        mx = np.array([0.9, 0.4, 0.3, 0.1, 0.05, 0.6])
        m = _breakdown_metrics(y, vote, mx)
        assert m["pos_zero_vote_frac"] == pytest.approx(2 / 3)
        assert m["neg_any_vote_frac"] == pytest.approx(1 / 3)
        assert m["pos_vote_mean"] == pytest.approx(0.5 / 3)
        assert m["neg_max_mean"] == pytest.approx((0.1 + 0.05 + 0.6) / 3)
        assert 0.0 <= m["ap_vote_tieaware"] <= 1.0 and 0.0 <= m["ap_max"] <= 1.0

    def test_ap_max_is_independent_of_frame_order_on_tied_scores(self):
        from src.evaluation.benchmark import _breakdown_metrics

        # Positive and negative frames tied at a saturated 1.0 best-tile score.
        y = np.array([1, 0, 1, 0, 1])
        mx = np.array([1.0, 1.0, 1.0, 0.2, 0.1])
        vote = np.zeros(5)
        perm = np.array([4, 3, 2, 1, 0])
        a = _breakdown_metrics(y, vote, mx)
        b = _breakdown_metrics(y[perm], vote[perm], mx[perm])
        assert a["ap_max"] == pytest.approx(b["ap_max"])
        assert a["auc_max"] == pytest.approx(b["auc_max"])

    def test_single_class_gives_nan_not_error(self):
        from src.evaluation.benchmark import _breakdown_metrics

        m = _breakdown_metrics(np.zeros(3), np.zeros(3), np.zeros(3))
        assert np.isnan(m["ap_vote_tieaware"]) and np.isnan(m["pos_zero_vote_frac"])

    def test_tie_aware_metrics_hand_values(self):
        y = np.array([1, 0, 1, 0])
        s = np.array([1.0, 0.0, 0.0, 0.0])  # one positive tied with both negatives
        # AUC: pos1 beats both negs (2) + pos2 ties both (2*0.5) = 3 of 4 pairs
        assert auc_roc_tieaware(y, s) == pytest.approx(0.75)
        # AP: threshold 1.0 -> P=1,R=0.5; threshold 0.0 -> P=0.5,R=1 => 0.5*1 + 0.5*0.5
        assert average_precision_tieaware(y, s) == pytest.approx(0.75)


def test_tie_aware_ap_does_not_depend_on_sample_order():
    y = np.array([1, 1, 0, 0])
    s = np.full(4, 0.5)
    assert average_precision_tieaware(y, s) == pytest.approx(0.5)
    assert average_precision_tieaware(y[::-1], s) == pytest.approx(0.5)


def test_tie_aware_metrics_equal_the_plain_ones_without_ties():
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert average_precision_tieaware(y, s) == pytest.approx(average_precision(y, s))
    assert auc_roc_tieaware(y, s) == pytest.approx(auc_roc(y, s))


def test_tie_aware_metrics_with_one_class_follow_the_plain_ones():
    s = np.array([0.5, 0.2])
    assert average_precision_tieaware(np.array([0, 0]), s) == 0.0
    assert auc_roc_tieaware(np.array([0, 0]), s) == 0.5
    assert auc_roc_tieaware(np.array([1, 1]), s) == 0.5


@pytest.mark.parametrize("metric", [average_precision_tieaware, auc_roc_tieaware])
def test_tie_aware_metrics_reject_a_non_finite_score(metric):
    with pytest.raises(ValueError, match="non-finite"):
        metric(np.array([1, 0]), np.array([np.nan, 0.1]))


def test_tie_aware_auc_matches_pairwise_count_on_heavily_tied_scores():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(float)
    s = rng.integers(0, 6, 400) / 5.0  # vote-like: few distinct values
    pos, neg = s[y == 1], s[y == 0]
    brute = (
        (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    ) / (len(pos) * len(neg))
    assert auc_roc_tieaware(y, s) == pytest.approx(brute)


def _recall_at_fpr_by_scan(y_true, y_score, target):
    """Reference: the original per-target scan over the tie-group ends."""
    y, s = np.asarray(y_true, float), np.asarray(y_score, float)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tpr = np.cumsum(y)[last] / y.sum()
    fpr = np.cumsum(1.0 - y)[last] / (len(y) - y.sum())
    within = np.nonzero(fpr <= target)[0]
    if len(within) == 0:
        return 0.0, 0.0
    return float(tpr[within[-1]]), float(fpr[within[-1]])


class TestRecallAtFpr:
    def test_several_targets_from_one_sort_match_the_per_target_scan(self):
        rng = np.random.default_rng(0)
        y = np.r_[np.ones(50), np.zeros(2_000)]
        s = np.round(np.r_[rng.normal(2, 1, 50), rng.normal(0, 1, 2_000)], 1)  # ties
        targets = [1e-3, 1e-2, 0.5, 1.0, 0.0, 2 / 2_000]  # last: FPR equals target
        expected = [_recall_at_fpr_by_scan(y, s, t) for t in targets]
        assert recall_at_fprs(y, s, targets) == expected
        assert [recall_at_fpr(y, s, t) for t in targets] == expected
        one_class = recall_at_fprs([1, 1], [0.5, 0.4], [1e-3, 1e-2])
        assert len(one_class) == 2 and np.isnan(one_class).all()

    def test_perfect_separation_gives_full_recall_at_zero_fpr(self):
        assert recall_at_fpr([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], 1e-3) == (1.0, 0.0)

    def test_the_point_is_the_most_recall_within_the_target(self):
        y = [1, 0, 1] + [0] * 99  # 100 negatives
        s = [0.9, 0.8, 0.7] + [0.1] * 99
        assert recall_at_fpr(y, s, 1e-2) == (1.0, 0.01)
        assert recall_at_fpr(y, s, 1e-3) == (0.5, 0.0)

    def test_a_tie_group_is_all_in_or_all_out(self):
        pos, negs = [1] * 10, [0] * 1000
        one_tied = (
            [0.9] * 10 + [0.9] + [0.0] * 999
        )  # 1 negative tied with the positives
        assert recall_at_fpr(pos + negs, one_tied, 1e-3) == (1.0, 0.001)
        two_tied = [0.9] * 10 + [0.9, 0.9] + [0.0] * 998
        assert recall_at_fpr(pos + negs, two_tied, 1e-3) == (0.0, 0.0)

    def test_all_scores_tied_gives_zero_recall(self):
        assert recall_at_fpr([1, 0, 1, 0], [0.5] * 4, 1e-2) == (0.0, 0.0)

    def test_coarse_vote_scores(self):
        # vote fractions in steps of 1/4; 3 of 200 negatives reach 0.5
        y = [1] * 4 + [0] * 200
        s = [1.0, 0.75, 0.5, 0.25] + [0.5] * 3 + [0.0] * 197
        assert recall_at_fpr(y, s, 1e-2) == (0.5, 0.0)
        assert recall_at_fpr(y, s, 2e-2) == (1.0, 0.015)  # the 0.25 group adds no FP

    def test_one_class_only_is_nan(self):
        for y in ([1, 1], [0, 0]):
            r, f = recall_at_fpr(y, [0.3, 0.7], 1e-2)
            assert math.isnan(r) and math.isnan(f)

    def test_the_targets_and_their_keys(self):
        assert RECALL_FPR_TARGETS == {"1e-3": 1e-3, "1e-2": 1e-2}
        assert RECALL_FPR_KEYS == (
            "recall_at_fpr_1e-3", "fpr_at_fpr_1e-3",
            "max_recall_at_fpr_1e-3", "max_fpr_at_fpr_1e-3",
            "recall_at_fpr_1e-2", "fpr_at_fpr_1e-2",
            "max_recall_at_fpr_1e-2", "max_fpr_at_fpr_1e-2",
        )  # fmt: skip


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_recall_at_fpr_rejects_non_finite_scores(bad):
    from src.evaluation.metrics import recall_at_fpr

    with pytest.raises(ValueError, match="1 non-finite"):
        recall_at_fpr(np.array([1, 0, 0]), np.array([0.9, bad, 0.1]), 1e-2)


_METRIC_FUNCS = [
    ("average_precision", average_precision),
    ("auc_roc", auc_roc),
    ("f1_at_optimal_threshold", f1_at_optimal_threshold),
]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(("name", "fn"), _METRIC_FUNCS)
def test_metric_functions_reject_non_finite_scores(name, fn, bad):
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, bad, 0.2, 0.1])
    with pytest.raises(ValueError, match=f"^{name}: 1 non-finite score"):
        fn(y, s)


def test_metric_functions_keep_their_result_on_empty_input():
    empty = np.array([])
    assert average_precision(empty, empty) == 0.0
    assert auc_roc(empty, empty) == 0.5
    f1, threshold = f1_at_optimal_threshold(empty, empty)
    assert f1 == 0.0 and np.isnan(threshold)


class _NanModel(torch.nn.Module):
    """Returns NaN logits for every sample."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0], 1), float("nan"))


def test_run_on_loader_non_finite_scores_give_nan_keys_and_warn():
    with pytest.warns(UserWarning, match="4 non-finite score"):
        result = run_on_loader(_NanModel(), _make_perfect_loader(), device="cpu")
    assert set(result) == {"ap", "auc_roc", "f1", "threshold"}
    assert all(np.isnan(v) for v in result.values())


def test_breakdown_max_entries_are_nan_when_the_max_tile_score_is_not_finite():
    from src.evaluation.benchmark import _breakdown_metrics

    y = np.array([1, 1, 0, 0])
    vote = np.array([0.5, 0.25, 0.0, 0.0])
    mx = np.array([0.9, np.nan, 0.1, 0.1])
    with pytest.warns(UserWarning, match="1 non-finite max-tile score"):
        m = _breakdown_metrics(y, vote, mx)
    assert np.isnan(m["ap_max"]) and np.isnan(m["auc_max"])
    assert np.isfinite(m["ap_vote_tieaware"]) and np.isfinite(m["auc_vote_tieaware"])
    assert m["pos_vote_mean"] == pytest.approx(0.375)


def test_breakdown_vote_entries_are_nan_when_the_vote_score_is_not_finite():
    from src.evaluation.benchmark import _breakdown_metrics

    y = np.array([1, 1, 0, 0])
    vote = np.array([0.5, np.nan, 0.0, 0.0])
    mx = np.array([0.9, 0.8, 0.1, 0.1])
    with pytest.warns(UserWarning, match="1 non-finite vote score"):
        m = _breakdown_metrics(y, vote, mx)
    for key in ("pos_zero_vote_frac", "neg_any_vote_frac", "ap_vote_tieaware",
                "auc_vote_tieaware", "pos_vote_mean"):  # fmt: skip
        assert np.isnan(m[key]), key
    assert np.isfinite(m["ap_max"]) and np.isfinite(m["neg_max_mean"])
