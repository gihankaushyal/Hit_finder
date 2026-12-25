import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from src.training.inference_results import write_scores

_SPEC = importlib.util.spec_from_file_location(
    "aggregate_lodo_results",
    Path(__file__).resolve().parents[1] / "scripts" / "aggregate_lodo_results.py",
)
agg = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(agg)


def _run(root: Path, name: str, fold: int, ap: float) -> None:
    d = root / name
    d.mkdir()
    metrics = {"ap": ap, "auc_roc": ap, "f1": ap}
    (d / "results.json").write_text(
        json.dumps({"fold_id": fold, "test_detector": "x", "cross": metrics,
                    "in_domain": metrics})
    )  # fmt: skip


def test_suffixed_runs_do_not_mix_into_the_baseline(tmp_path):
    _run(tmp_path, "vits16-mae-finetune-v2-fold4-seed42", 4, 0.89)
    _run(tmp_path, "vits16-mae-finetune-v2-fold4-seed42-careful", 4, 0.99)
    _run(tmp_path, "vits16-mae-finetune-fold4-seed42-v2", 4, 0.50)

    groups = agg.discover_prefixes(tmp_path)
    assert "vits16-mae-finetune-v2" in groups
    assert len(groups) == 3

    base = agg.load_results(tmp_path, "vits16-mae-finetune-v2")
    assert [r["cross"]["ap"] for r in base] == [0.89]
    careful_key = next(g for g in groups if g.endswith("-careful"))
    assert [r["cross"]["ap"] for r in agg.load_results(tmp_path, careful_key)] == [0.99]


def test_missing_checkpoints_dir_gives_no_groups(tmp_path):
    assert agg.discover_prefixes(tmp_path / "does-not-exist") == []


def test_other_seeds_are_separate_groups_not_pooled(tmp_path):
    _run(tmp_path, "resnet18-asymmetric-v2-fold1-seed42", 1, 0.80)
    _run(tmp_path, "resnet18-asymmetric-v2-fold1-seed43", 1, 0.90)
    _run(tmp_path, "resnet18-asymmetric-v2-fold1-seed43-jitter", 1, 0.95)

    groups = agg.discover_prefixes(tmp_path)
    assert len(groups) == 3
    assert [
        r["cross"]["ap"] for r in agg.load_results(tmp_path, "resnet18-asymmetric-v2")
    ] == [0.80]
    s43 = "resnet18-asymmetric-v2-fold*-seed43"
    assert [r["cross"]["ap"] for r in agg.load_results(tmp_path, s43)] == [0.90]
    assert [r["cross"]["ap"] for r in agg.load_results(tmp_path, s43 + "-jitter")] == [
        0.95
    ]


def test_legacy_seed_star_key_still_means_seed_42(tmp_path):
    _run(tmp_path, "m-fold1-seed42-careful", 1, 0.80)
    _run(tmp_path, "m-fold1-seed43-careful", 1, 0.90)
    legacy = agg.load_results(tmp_path, "m-fold*-seed*-careful")
    assert [r["cross"]["ap"] for r in legacy] == [0.80]


def test_pool_seeds_pools_every_seed_of_one_suffix(tmp_path):
    _run(tmp_path, "m-fold1-seed42", 1, 0.80)
    _run(tmp_path, "m-fold1-seed43", 1, 0.90)
    _run(tmp_path, "m-fold1-seed43-jitter", 1, 0.95)
    pooled = agg.load_results(tmp_path, "m-fold*-seed42", pool_seeds=True)
    assert [(r["n_seeds"], round(r["cross"]["ap"], 6)) for r in pooled] == [(2, 0.85)]


def test_pool_seeds_gives_one_averaged_row_per_fold(tmp_path):
    for fold in (1, 2):
        _run(tmp_path, f"m-fold{fold}-seed42", fold, 0.80)
        _run(tmp_path, f"m-fold{fold}-seed43", fold, 0.90)
        _run(tmp_path, f"m-fold{fold}-seed44", fold, 1.00)
    rows = agg.load_results(tmp_path, "m-fold*-seed*", pool_seeds=True)
    assert [r["fold_id"] for r in rows] == [1, 2]
    assert all(r["n_seeds"] == 3 for r in rows)
    assert all(abs(r["cross"]["ap"] - 0.90) < 1e-9 for r in rows)


def test_pool_seeds_menu_lists_each_group_once(tmp_path):
    _run(tmp_path, "m-fold1-seed42", 1, 0.80)
    _run(tmp_path, "m-fold1-seed43", 1, 0.90)
    _run(tmp_path, "m-fold1-seed43-jitter", 1, 0.95)
    assert agg.discover_prefixes(tmp_path, pool_seeds=True) == [
        "m-fold*-seed*",
        "m-fold*-seed*-jitter",
    ]


def test_metric_falls_back_to_the_inference_results(tmp_path, capsys):
    _run(tmp_path, "m-fold1-seed42", 1, 0.9)
    (tmp_path / "m-fold1-seed42" / "results.inference.json").write_text(json.dumps(
        {"cross": {"recall_at_fpr_1e-2": 0.61, "ap": 0.1},
         "in_domain": {"recall_at_fpr_1e-2": 0.7}}
    ))  # fmt: skip
    results = agg.load_results(tmp_path, "m", metric="recall_at_fpr_1e-2")
    assert results[0]["cross"]["recall_at_fpr_1e-2"] == 0.61
    assert results[0]["cross"]["ap"] == 0.9  # results.json wins for everything else
    agg.print_metric_table("m", results, "recall_at_fpr_1e-2")
    out = capsys.readouterr().out
    assert "0.6100*" in out and "0.7000*" in out  # marked as from the side file
    assert "* from results.inference.json" in out


def test_results_json_wins_when_it_has_the_metric(tmp_path):
    _run(tmp_path, "m-fold1-seed42", 1, 0.9)
    (tmp_path / "m-fold1-seed42" / "results.inference.json").write_text(
        json.dumps({"cross": {"ap": 0.1}, "in_domain": {"ap": 0.1}})
    )
    results = agg.load_results(tmp_path, "m", metric="ap")
    assert results[0]["cross"]["ap"] == 0.9
    assert agg.FROM_INFERENCE not in results[0]  # nothing filled, nothing marked


def test_a_fold_without_the_metric_shows_na(tmp_path, capsys):
    _run(tmp_path, "m-fold1-seed42", 1, 0.9)
    results = agg.load_results(tmp_path, "m", metric="recall_at_fpr_1e-2")
    mu, _, n = agg.print_metric_table("m", results, "recall_at_fpr_1e-2")
    assert "n/a" in capsys.readouterr().out and mu != mu and n == 0  # NaN mean


def test_the_metric_flag_replaces_the_default_table(tmp_path, capsys):
    _run(tmp_path, "m-fold1-seed42", 1, 0.9)
    agg.main(["--checkpoints-dir", str(tmp_path), "--run-prefix", "m",
              "--metric", "auc_roc"])  # fmt: skip
    out = capsys.readouterr().out
    assert "(auc_roc)" in out and "Cross AP" not in out


def test_an_unknown_metric_name_is_rejected(tmp_path):
    _run(tmp_path, "m-fold1-seed42", 1, 0.9)
    with pytest.raises(SystemExit):
        agg.main(["--checkpoints-dir", str(tmp_path), "--run-prefix", "m",
                  "--metric", "recall_at_fpr_1e3"])  # fmt: skip


def test_metric_pools_seeds_across_results_and_inference_files(tmp_path, capsys):
    _run(tmp_path, "m-fold1-seed42", 1, 0.9)
    _run(tmp_path, "m-fold1-seed43", 1, 0.9)
    key = "recall_at_fpr_1e-2"
    r42 = tmp_path / "m-fold1-seed42" / "results.json"
    data = json.loads(r42.read_text())
    data["cross"][key] = data["in_domain"][key] = 0.4
    r42.write_text(json.dumps(data))
    (tmp_path / "m-fold1-seed43" / "results.inference.json").write_text(
        json.dumps({"cross": {key: 0.6}, "in_domain": {key: 0.8}})
    )
    rows = agg.load_results(tmp_path, "m-fold*-seed*", pool_seeds=True, metric=key)
    assert rows[0]["n_seeds"] == 2
    assert rows[0]["cross"][key] == pytest.approx(0.5)
    assert rows[0]["in_domain"][key] == pytest.approx(0.6)
    agg.print_metric_table("m", rows, key)
    assert "0.5000*" in capsys.readouterr().out


def test_a_pooled_fold_keeps_the_metric_from_the_seeds_that_have_it(tmp_path, capsys):
    key = "recall_at_fpr_1e-3"
    for seed, value in ((42, None), (43, 0.4), (44, 0.6)):
        _run(tmp_path, f"m-fold1-seed{seed}", 1, 0.9)
        if value is not None:
            path = tmp_path / f"m-fold1-seed{seed}" / "results.json"
            data = json.loads(path.read_text())
            data["cross"][key] = data["in_domain"][key] = value
            path.write_text(json.dumps(data))
    rows = agg.load_results(tmp_path, "m-fold*-seed*", pool_seeds=True, metric=key)
    assert rows[0]["cross"][key] == pytest.approx(0.5)
    assert rows[0][agg.PARTIAL_SEEDS] == {"cross": {key: 2}, "in_domain": {key: 2}}
    assert rows[0]["cross"]["ap"] == pytest.approx(0.9)  # every seed: not marked
    agg.print_metric_table("m", rows, key)
    out = capsys.readouterr().out
    assert "0.5000+" in out and "fold 1 cross: 2/3 seeds" in out


def test_the_metric_summary_shows_how_many_folds_each_mean_covers(tmp_path, capsys):
    key = "recall_at_fpr_1e-2"
    for prefix, folds in (("a", (1, 2)), ("b", (1,))):
        for fold in folds:
            _run(tmp_path, f"{prefix}-fold{fold}-seed42", fold, 0.9)
            path = tmp_path / f"{prefix}-fold{fold}-seed42" / "results.json"
            data = json.loads(path.read_text())
            data["cross"][key] = data["in_domain"][key] = 0.5
            path.write_text(json.dumps(data))
    agg.main(["--checkpoints-dir", str(tmp_path), "--select", "1,2", "--metric", key])
    summary = capsys.readouterr().out.split("Cross-variant summary")[1]
    assert "Folds" in summary and "2/4" in summary and "1/4" in summary


def test_the_default_table_marks_a_mean_over_fewer_seeds(tmp_path, capsys):
    for seed in (42, 43, 44):
        _run(tmp_path, f"m-fold1-seed{seed}", 1, 0.9)
    path = tmp_path / "m-fold1-seed44" / "results.json"
    data = json.loads(path.read_text())
    data["cross"]["f1"] = "n/a"  # not a number: this seed lacks cross F1
    path.write_text(json.dumps(data))
    rows = agg.load_results(tmp_path, "m-fold*-seed*", pool_seeds=True)
    agg.print_variant_table("m", rows)
    out = capsys.readouterr().out
    row = next(line for line in out.splitlines() if line.startswith("1 "))
    assert row.endswith(" +")
    assert (
        "+ pooled over fewer seeds than the fold has: fold 1: cross f1 2/3 seeds" in out
    )


def test_the_default_table_is_unmarked_when_every_seed_has_every_key(tmp_path, capsys):
    for seed in (42, 43):
        _run(tmp_path, f"m-fold1-seed{seed}", 1, 0.9)
    agg.print_variant_table(
        "m", agg.load_results(tmp_path, "m-fold*-seed*", pool_seeds=True)
    )
    out = capsys.readouterr().out
    assert "+" not in out and "(1/4 folds)" in out


# Frames as (y_true, scores), every score tied. The stored ap ranks the higher index first.
_TWO = ([0, 1], [0.5, 0.5])  # ap 1.0, tie-aware AP 0.5, AUC 0.5
_THREE = ([0, 0, 1], [0.5] * 3)  # ap 1.0, tie-aware AP 1/3, AUC 0.5
_TWO_HITS = ([1, 0, 1], [0.5] * 3)  # ap 5/6, tie-aware AP 2/3, AUC 0.5


def _write_scores(path, evaluation_id="e1", cross=_TWO, in_domain=_TWO):
    splits = {
        name: {"y_true": np.array(y, dtype=np.int8), "vote": np.array(s)}
        for name, (y, s) in (("cross", cross), ("in_domain", in_domain))
    }
    write_scores(path, splits, aggregation="vote", evaluation_id=evaluation_id)


def _write_results(path, ap=1.0, in_domain_ap=None, evaluation_id="e1", **extra):
    metrics = {"ap": ap, "auc_roc": 1.0, "f1": 1.0, **extra}
    record = {"fold_id": 1, "test_detector": "x", "cross": metrics,
              "in_domain": {**metrics, "ap": ap if in_domain_ap is None else in_domain_ap}}  # fmt: skip
    if evaluation_id is not None:
        record["evaluation_id"] = evaluation_id
    if path.name == "results.inference.json":
        record["inference"] = {"aggregation": "vote"}
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(record))


def _table(tmp_path, capsys, metric="ap_tieaware", **kwargs):
    """Load group "m" and print its table; returns (rows, everything printed)."""
    rows = agg.load_results(tmp_path, "m", metric=metric, **kwargs)
    agg.print_metric_table("m", rows, metric)
    return rows, capsys.readouterr().out


@pytest.mark.parametrize(
    "metric, cross, in_domain",
    [("ap_tieaware", 1 / 3, 2 / 3), ("auc_tieaware", 0.5, 0.5)],
)
def test_a_tieaware_metric_is_computed_per_split_from_the_saved_scores(
    tmp_path, capsys, metric, cross, in_domain
):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json", in_domain_ap=5 / 6)
    _write_scores(run / "scores.npz", cross=_THREE, in_domain=_TWO_HITS)
    rows, out = _table(tmp_path, capsys, metric)
    assert rows[0]["cross"][metric] == pytest.approx(cross)
    assert rows[0]["in_domain"][metric] == pytest.approx(in_domain)
    assert f"{cross:.4f}^" in out and f"{in_domain:.4f}^" in out
    assert "^ computed from the saved per-frame scores" in out
    assert "*^" not in out and "Warning" not in out


def test_the_aggregation_named_in_the_score_file_is_the_one_scored(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    split = {
        "y_true": np.array([0, 1], dtype=np.int8),
        "vote": np.array([0.5, 0.5]),  # same ap as max, tie-aware AP 0.5
        "max": np.array([0.1, 0.9]),
    }
    write_scores(run / "scores.npz", {"cross": split, "in_domain": split},
                 aggregation="max", evaluation_id="e1")  # fmt: skip
    rows, _ = _table(tmp_path, capsys)
    assert rows[0]["cross"]["ap_tieaware"] == 1.0


def test_the_inference_scores_serve_a_run_without_its_own_score_file(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / "results.inference.json", f1=0.2)
    _write_scores(run / "scores.inference.npz")
    rows, out = _table(tmp_path, capsys)
    assert rows[0]["cross"]["ap_tieaware"] == 0.5
    assert rows[0]["cross"]["f1"] == 1.0  # only the requested key is added
    assert "0.5000*^" in out and "Warning" not in out


def test_the_training_scores_are_preferred_over_the_inference_scores(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / "results.inference.json")
    _write_scores(run / "scores.npz")
    _write_scores(run / "scores.inference.npz", cross=_THREE, in_domain=_THREE)
    rows, out = _table(tmp_path, capsys)
    assert rows[0]["cross"]["ap_tieaware"] == 0.5
    assert "0.5000^" in out and "*^" not in out


def test_a_rejected_score_file_is_reported_when_a_fallback_succeeds(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / "results.inference.json")
    _write_scores(run / "scores.npz", evaluation_id="e2")
    _write_scores(run / "scores.inference.npz", cross=_THREE, in_domain=_THREE)
    rows, out = _table(tmp_path, capsys)
    assert rows[0]["cross"]["ap_tieaware"] == pytest.approx(1 / 3)
    assert "0.3333*^" in out
    assert (
        "Warning: m-fold1-seed42 cross: ap_tieaware taken from scores.inference.npz"
        in out
    )
    assert "scores.npz: evaluation_id differs" in out


@pytest.mark.parametrize("source", ["stored value", "scores"])
def test_an_inference_pass_with_another_ap_is_not_used(tmp_path, capsys, source):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json", ap=0.9)
    stored = {"ap_tieaware": 0.7} if source == "stored value" else {}
    _write_results(run / "results.inference.json", ap=1.0, **stored)
    if source == "scores":
        _write_scores(run / "scores.inference.npz")
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0]["cross"] and "n/a" in out
    assert "Warning: m-fold1-seed42 cross: ap_tieaware not computed" in out
    assert "ap 1, results.json 0.9" in out


def test_a_stored_inference_value_with_the_same_ap_is_copied(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / "results.inference.json", ap_tieaware=0.7)
    rows, out = _table(tmp_path, capsys)
    assert rows[0]["cross"]["ap_tieaware"] == 0.7
    assert "0.7000*" in out and "^" not in out


def test_a_stored_tieaware_value_wins_over_the_scores(tmp_path):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json", ap_tieaware=0.7)
    _write_scores(run / "scores.npz")
    results = agg.load_results(tmp_path, "m", metric="ap_tieaware")
    assert results[0]["cross"]["ap_tieaware"] == 0.7
    assert agg.COMPUTED not in results[0]


@pytest.mark.parametrize(
    "stored_ap, frames, results_id, scores_id",
    [
        (1 - 1e-6, _TWO, "e1", "e1"),  # just below the recomputed ap
        (1.0, ([1, 0], [0.5, 0.5]), "e1", "e1"),  # recomputed ap 0.5, below stored
        (1.0, _TWO, "e1", "e2"),
        (1.0, _TWO, "e1", None),
        (1.0, _TWO, None, "e1"),
    ],
)
def test_scores_that_do_not_match_the_result_file_are_not_used(
    tmp_path, capsys, stored_ap, frames, results_id, scores_id
):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json", ap=stored_ap, evaluation_id=results_id)
    _write_scores(run / "scores.npz", scores_id, cross=frames, in_domain=frames)
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0]["cross"]
    assert "Warning: m-fold1-seed42 cross" in out and "scores.npz" in out


@pytest.mark.parametrize("content", [b"PK\x03\x04 truncated", b""])
def test_an_unreadable_score_file_is_reported_not_fatal(tmp_path, capsys, content):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    (run / "scores.npz").write_bytes(content)
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0]["cross"]
    assert "Warning: m-fold1-seed42 cross" in out and "scores.npz" in out


def test_files_that_both_predate_evaluation_ids_are_accepted(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json", evaluation_id=None)
    _write_scores(run / "scores.npz", evaluation_id=None)
    rows, _ = _table(tmp_path, capsys)
    assert rows[0]["cross"]["ap_tieaware"] == 0.5


def test_runs_without_saved_scores_are_named_in_one_warning(tmp_path, capsys):
    for seed in (42, 43):
        _write_results(tmp_path / f"m-fold1-seed{seed}" / "results.json")
    rows, out = _table(tmp_path, capsys, pool_seeds=True)
    assert "ap_tieaware" not in rows[0]["cross"]
    assert out.count("Warning") == 1
    assert "no saved scores" in out
    assert "m-fold1-seed42" in out and "m-fold1-seed43" in out


def test_a_pooled_row_says_that_its_marks_can_come_from_different_seeds(
    tmp_path, capsys
):
    for seed, side in ((42, ""), (43, ".inference")):
        run = tmp_path / f"m-fold1-seed{seed}"
        _write_results(run / "results.json")
        _write_results(run / f"results{side}.json")
        _write_scores(run / f"scores{side}.npz")
    rows = agg.load_results(
        tmp_path, "m-fold*-seed*", pool_seeds=True, metric="ap_tieaware"
    )
    agg.print_metric_table("m", rows, "ap_tieaware")
    out = capsys.readouterr().out
    assert "0.5000*^" in out and "may come from different seeds" in out


@pytest.mark.parametrize("bad, good", [("cross", "in_domain"), ("in_domain", "cross")])
def test_the_ap_guard_on_stored_values_works_per_split(tmp_path, capsys, bad, good):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    record = json.loads((run / "results.json").read_text())
    record[bad]["ap"] = 0.9
    (run / "results.json").write_text(json.dumps(record))
    _write_results(run / "results.inference.json", ap_tieaware=0.7)
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0][bad]
    assert rows[0][good]["ap_tieaware"] == 0.7
    assert f"Warning: m-fold1-seed42 {bad}: ap_tieaware not computed" in out


def test_a_nan_ap_never_matches(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json", in_domain_ap=float("nan"))
    _write_results(run / "results.inference.json", ap_tieaware=0.7)
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0]["in_domain"]
    assert "Warning: m-fold1-seed42 in_domain" in out


def test_the_runs_own_scores_win_over_a_stored_inference_value(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / "results.inference.json", ap_tieaware=1.0)
    _write_scores(run / "scores.npz")  # tie-aware AP 0.5, same ap as the side file
    rows, out = _table(tmp_path, capsys)
    assert rows[0]["cross"]["ap_tieaware"] == 0.5
    assert "0.5000^" in out and "*^" not in out and "Warning" not in out


def test_a_stored_inference_value_wins_over_the_inference_scores(tmp_path):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / "results.inference.json", ap_tieaware=0.7)
    _write_scores(run / "scores.inference.npz")
    rows = agg.load_results(tmp_path, "m", metric="ap_tieaware")
    assert rows[0]["cross"]["ap_tieaware"] == 0.7
    assert agg.COMPUTED not in rows[0]


@pytest.mark.parametrize("metric", ["ap_tieaware", "recall_at_fpr_1e-2"])
def test_an_unreadable_inference_results_file_is_reported_not_fatal(
    tmp_path, capsys, metric
):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    (run / "results.inference.json").write_text("{")
    rows, out = _table(tmp_path, capsys, metric)
    assert metric not in rows[0]["cross"]
    assert f"Warning: m-fold1-seed42 cross: {metric} not" in out
    assert "results.inference.json:" in out


def test_own_scores_serve_a_run_with_an_unreadable_side_file(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    (run / "results.inference.json").write_text("{")
    _write_scores(run / "scores.npz")
    rows, out = _table(tmp_path, capsys)
    assert rows[0]["cross"]["ap_tieaware"] == 0.5


@pytest.mark.parametrize("y_true", [[1], [0, 1, 1]])
def test_labels_and_scores_of_different_lengths_are_rejected(tmp_path, capsys, y_true):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    frames = (y_true, [0.5, 0.5])
    _write_scores(run / "scores.npz", cross=frames, in_domain=frames)
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0]["cross"]
    assert "scores.npz: y_true and scores are not 1-D arrays of one length" in out


def test_a_score_file_without_an_aggregation_name_is_reported(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    split = {"y_true": np.array([0, 1]), "vote": np.array([0.5, 0.5])}
    write_scores(run / "scores.npz", {"cross": split, "in_domain": split},
                 evaluation_id="e1")  # fmt: skip
    _, out = _table(tmp_path, capsys)
    assert "Warning: m-fold1-seed42 cross" in out and "aggregation" in out


def test_a_score_path_that_cannot_be_opened_is_reported(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    (run / "scores.npz").mkdir()
    _, out = _table(tmp_path, capsys)
    assert "Warning: m-fold1-seed42 cross" in out and "scores.npz:" in out


@pytest.mark.parametrize("error", [RuntimeError, NotImplementedError])
def test_a_zip_that_cannot_be_decoded_is_reported(tmp_path, capsys, monkeypatch, error):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_scores(run / "scores.npz")

    def fail(*args, **kwargs):
        raise error("cannot decode")

    monkeypatch.setattr(agg.np, "load", fail)
    _, out = _table(tmp_path, capsys)
    assert "scores.npz: cannot decode" in out


def test_a_small_ap_mismatch_prints_two_different_numbers(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json", ap=1 - 1e-8)
    _write_scores(run / "scores.npz")
    _, out = _table(tmp_path, capsys)
    assert "the scores give ap 1, results.json 0.99999999" in out


def test_inference_scores_without_their_results_file_are_reported(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_scores(run / "scores.inference.npz")
    _, out = _table(tmp_path, capsys)
    assert "scores.inference.npz: results.inference.json is missing" in out
    assert "no saved scores" not in out


def test_each_warning_prints_under_its_own_table(tmp_path, capsys):
    for prefix in ("a", "b"):
        _write_results(tmp_path / f"{prefix}-fold1-seed42" / "results.json")
    _write_scores(tmp_path / "b-fold1-seed42" / "scores.npz", evaluation_id="e2")
    agg.main(["--checkpoints-dir", str(tmp_path), "--select", "1,2",
              "--metric", "ap_tieaware"])  # fmt: skip
    out = capsys.readouterr().out
    first, second = out.index("## a  "), out.index("## b  ")
    assert first < out.index("no saved scores: a-fold1") < second
    assert second < out.index("Warning: b-fold1-seed42 cross")
    assert "a-fold1" not in out[second:]


@pytest.mark.parametrize("fold, ap", [(0, 1.0), (1, float("nan"))])
def test_a_skipped_run_reports_nothing_about_the_metric(tmp_path, capsys, fold, ap):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json", ap=ap)
    record = json.loads((run / "results.json").read_text())
    record["fold_id"] = fold
    (run / "results.json").write_text(json.dumps(record))
    assert agg.load_results(tmp_path, "m", metric="ap_tieaware") == []
    assert "ap_tieaware" not in capsys.readouterr().out


def test_a_run_missing_the_value_in_one_split_is_named(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    record = json.loads((run / "results.json").read_text())
    record["in_domain"]["ap_tieaware"] = 0.7
    (run / "results.json").write_text(json.dumps(record))
    _, out = _table(tmp_path, capsys)
    assert "no saved scores: m-fold1-seed42" in out


def test_an_unpooled_table_has_no_pooled_note(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_scores(run / "scores.npz")
    _, out = _table(tmp_path, capsys)
    assert "^" in out and "different seeds" not in out


def test_a_pooled_row_with_only_copied_values_has_the_note(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / "results.inference.json", ap_tieaware=0.7)
    _, out = _table(tmp_path, capsys, pool_seeds=True)
    assert "0.7000*" in out and "may come from different seeds" in out


@pytest.mark.parametrize("y_true, scores", [(1, 0.5), ([[0, 1]], [[0.1, 0.9]])])
def test_score_arrays_that_are_not_one_dimensional_are_reported(
    tmp_path, capsys, y_true, scores
):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_scores(
        run / "scores.npz", cross=(y_true, scores), in_domain=(y_true, scores)
    )
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0]["cross"]
    assert "scores.npz: y_true and scores are not 1-D arrays of one length" in out


def _save_bare_array(path):
    with open(path, "wb") as f:  # a .npy payload under a .npz name
        np.save(f, np.zeros(3))


@pytest.mark.parametrize(
    "metric, name, damage",
    [
        ("ap_tieaware", "scores.npz", _save_bare_array),
        ("ap_tieaware", "results.inference.json", lambda p: p.write_text("null")),
        (
            "ap_tieaware",
            "results.inference.json",
            lambda p: p.write_text('{"cross": null, "in_domain": null}'),
        ),
        ("recall_at_fpr_1e-2", "results.inference.json", lambda p: p.write_text("[]")),
        (
            "recall_at_fpr_1e-2",
            "results.inference.json",
            lambda p: p.write_text('{"cross": null, "in_domain": null}'),
        ),
    ],
)
def test_a_readable_file_of_the_wrong_shape_is_named_not_fatal(
    tmp_path, capsys, metric, name, damage
):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    damage(run / name)
    rows, out = _table(tmp_path, capsys, metric)
    assert metric not in rows[0]["cross"]
    assert f"Warning: m-fold1-seed42 cross: {metric} not " in out
    assert name in out


def test_run_prefix_mode_prints_the_warnings_under_its_table(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_scores(run / "scores.npz", evaluation_id="e2")
    agg.main(["--checkpoints-dir", str(tmp_path), "--run-prefix", "m",
              "--metric", "ap_tieaware"])  # fmt: skip
    out = capsys.readouterr().out
    assert out.index("## m  ") < out.index("Warning: m-fold1-seed42 cross")


@pytest.mark.parametrize("value", ["0.7", None, True, [0.7]])
def test_a_stored_inference_value_that_is_not_a_number_is_reported(
    tmp_path, capsys, value
):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / "results.inference.json", ap_tieaware=value)
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0]["cross"] and "n/a" in out
    assert "results.inference.json: ap_tieaware is" in out and "not a number" in out


def test_a_stored_inference_value_that_is_a_whole_number_is_copied(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / "results.inference.json", ap_tieaware=1)
    rows, out = _table(tmp_path, capsys)
    assert rows[0]["cross"]["ap_tieaware"] == 1 and "Warning" not in out


@pytest.mark.parametrize("block", [{"aggregation": "max"}, {}, None])
def test_a_stored_value_from_a_non_vote_pass_is_not_used(tmp_path, capsys, block):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    side = run / "results.inference.json"
    _write_results(side, ap_tieaware=0.7)
    record = json.loads(side.read_text())
    record.pop("inference")
    if block is not None:
        record["inference"] = block
    side.write_text(json.dumps(record))
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0]["cross"]
    assert "Warning: m-fold1-seed42 cross: ap_tieaware not computed" in out
    assert "results.inference.json: its pass used" in out


def test_inference_scores_from_a_max_pass_are_not_used(tmp_path, capsys):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / "results.inference.json")
    split = {"y_true": np.array([0, 1]), "max": np.array([0.5, 0.5])}
    write_scores(run / "scores.inference.npz", {"cross": split, "in_domain": split},
                 aggregation="max", evaluation_id="e1")  # fmt: skip
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0]["cross"]
    assert "scores.inference.npz: its pass used 'max' aggregation" in out


@pytest.mark.parametrize(
    "error", [TypeError, AttributeError, KeyError, RuntimeError, ValueError]
)
@pytest.mark.parametrize("target", ["the metric", "the ap check"])
@pytest.mark.parametrize("side", ["", ".inference"])
def test_an_error_in_the_computation_is_not_reported_as_an_unreadable_file(
    tmp_path, monkeypatch, error, target, side
):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / f"results{side}.json")
    _write_scores(run / f"scores{side}.npz")

    def bug(*args):
        raise error("a programming error")

    if target == "the metric":
        monkeypatch.setitem(agg._FROM_SCORES, "ap_tieaware", bug)
    else:
        monkeypatch.setattr(agg, "average_precision", bug)
    with pytest.raises(error, match="a programming error"):
        agg.main(["--checkpoints-dir", str(tmp_path), "--run-prefix", "m",
                  "--metric", "ap_tieaware"])  # fmt: skip


@pytest.mark.parametrize(
    "scores, reason", [([0.5, float("nan")], "non-finite"), (["a", "b"], "float")]
)
def test_scores_the_metrics_cannot_take_are_reported_not_fatal(
    tmp_path, capsys, scores, reason
):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    frames = ([0, 1], scores)
    _write_scores(run / "scores.npz", cross=frames, in_domain=frames)
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0]["cross"]
    assert "Warning: m-fold1-seed42 cross" in out
    assert "scores.npz:" in out and reason in out


@pytest.mark.parametrize("side", ["", ".inference"])
def test_an_ap_that_is_not_a_number_is_reported_not_fatal(tmp_path, capsys, side):
    run = tmp_path / "m-fold1-seed42"
    _write_results(run / "results.json")
    _write_results(run / f"results{side}.json", ap="1.0")
    _write_scores(run / f"scores{side}.npz")
    rows, out = _table(tmp_path, capsys)
    assert "ap_tieaware" not in rows[0]["cross"]
    assert f"scores{side}.npz:" in out
