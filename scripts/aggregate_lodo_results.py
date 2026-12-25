"""Aggregate LODO fold results into a summary table.

Reads checkpoints/<run_name>/results.json for completed folds and prints
per-variant tables plus a cross-variant summary. Run-name prefixes are
discovered from what's actually on disk under --checkpoints-dir — no
hardcoded list to maintain. A small set of doc-only historical generations
(baselines recorded in docs/progress_notes.md whose checkpoints have since
been overwritten or never existed on disk) is also offered for comparison.

Usage:
    python scripts/aggregate_lodo_results.py                  # interactive menu
    python scripts/aggregate_lodo_results.py --select all      # every discovered + doc variant
    python scripts/aggregate_lodo_results.py --select 1,3,4    # specific menu entries, no prompt
    python scripts/aggregate_lodo_results.py --run-prefix resnet18-asymmetric-v2  # single variant, legacy mode
"""

import argparse
import json
import re
import sys
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.metrics import (  # noqa: E402  (no torch import)
    auc_roc_tieaware,
    average_precision,
    average_precision_tieaware,
)
from src.training.inference_results import (  # noqa: E402  (no torch / numpy imports)
    INFERENCE_RESULTS_NAME,
    INFERENCE_SCORES_NAME,
    RESULTS_NAME,
    SCORES_NAME,
    SPLIT_RESULT_KEYS,
)
from src.utils.config import DEFAULT_SEED as CONFIG_DEFAULT_SEED  # noqa: E402

DETECTOR_ORDER = {1: "AGIPD", 2: "JUNGFRAU_4M", 3: "ePix10k", 4: "Eiger4M"}
_SPLITS = ("cross", "in_domain")
# Set on a loaded record: the splits whose --metric value came from the side file
# (INFERENCE_RESULTS_NAME) an --inference-only pass writes next to results.json.
FROM_INFERENCE = "_metric_from_inference"
# Set on a loaded record: the splits whose --metric value was computed from a score file.
COMPUTED = "_metric_computed"
# The metrics that can be computed from the saved per-frame scores.
_FROM_SCORES = {
    "ap_tieaware": average_precision_tieaware,
    "auc_tieaware": auc_roc_tieaware,
}
# What a damaged or foreign result or score file can raise while being read and scored.
_UNREADABLE = (
    OSError,
    ValueError,
    KeyError,
    EOFError,
    RuntimeError,  # includes NotImplementedError, from a zip using an unknown method
    zipfile.BadZipFile,
    TypeError,  # these two: a file that parses but has the wrong shape
    AttributeError,
)
# How closely a score file must reproduce the stored ap to count as the same evaluation.
_AP_MATCH_TOL = 1e-9
# An --inference-only pass can be run with another aggregation; only this one is used.
_PROTOCOL_AGGREGATION = "vote"
# Set on a pooled record: {split: {key: n}} for keys only n of the fold's seeds have.
PARTIAL_SEEDS = "_partial_seeds"

# A run directory is "<prefix>-fold<N>-seed<S><suffix>". The optional suffix (e.g. "-v2" from
# wandb.run_suffix, or "-careful" / "-lpft" from --run-suffix) is part of the group key, so a
# recipe experiment never mixes into the unsuffixed baseline of the same prefix.
_RUN_DIR_RE = re.compile(r"^(?P<prefix>.+)-fold\d+-seed(?P<seed>\d+)(?P<suffix>.*)$")
_GROUP_SEP = "-fold*-seed"
# The seed the configs default to. A seed-42 unsuffixed run is keyed by its bare prefix; every
# other group names its seed ("<prefix>-fold*-seed43<suffix>"), because seeds of one prefix are
# repeats of the same experiment and must never be averaged into one fold row. Pooling every seed
# is an explicit opt-in (--pool-seeds); a legacy "seed*" key keeps its old meaning, seed 42 only.
DEFAULT_SEED = str(CONFIG_DEFAULT_SEED)
_KEY_RE = re.compile(
    r"^(?P<prefix>.+?)(?:"
    + re.escape(_GROUP_SEP)
    + r"(?P<seed>\d+|\*)(?P<suffix>.*))?$"
)

# Doc-only generations that predate this checkpoint format or have since been
# overwritten on disk. Source: docs/progress_notes.md. These never come from
# results.json — value is (label, mean_cross_ap, std_cross_ap, source).
DOC_BASELINES = {
    "naive-baseline": (
        "Naive baseline (§6, 2026-06-27)",
        0.812,
        0.167,
        "docs/progress_notes.md:112",
    ),
    "asymmetric-v1": (
        "Asymmetric pipeline v1 (§14, 2026-08-24, pre-frame-cache)",
        0.839,
        0.021,
        "docs/progress_notes.md:485",
    ),
}


def discover_prefixes(checkpoints_dir: Path, pool_seeds: bool = False) -> list[str]:
    """Find run groups with at least one completed fold on disk.

    A group key is the bare prefix for unsuffixed seed-42 runs and
    "<prefix>-fold*-seed<S><suffix>" for everything else, so suffixed runs and other seeds
    never share a key with the baseline. With pool_seeds every seed of a prefix and suffix
    collapses into one "<prefix>-fold*-seed*<suffix>" group, so the menu lists it once.
    """
    groups: set[str] = set()
    if not checkpoints_dir.is_dir():
        return []
    for p in checkpoints_dir.iterdir():
        if not p.is_dir():
            continue
        m = _RUN_DIR_RE.match(p.name)
        if m and (p / "results.json").exists():
            suffix = m.group("suffix")
            seed = m.group("seed")
            if pool_seeds:
                groups.add(m.group("prefix") + _GROUP_SEP + "*" + suffix)
            elif suffix or seed != DEFAULT_SEED:
                groups.add(m.group("prefix") + _GROUP_SEP + seed + suffix)
            else:
                groups.add(m.group("prefix"))
    return sorted(groups)


def load_results(
    checkpoints_dir: Path,
    run_prefix: str,
    pool_seeds: bool = False,
    metric: str | None = None,
    notes: list[str] | None = None,
) -> list[dict]:
    """Load results.json for every fold of one run group (see discover_prefixes).

    pool_seeds=True matches every seed of the group's prefix and suffix; otherwise a key names
    exactly one seed (a legacy "seed*" key means the default seed, as it did before seeds existed).
    metric: a split key that results.json may lack (a run evaluated before the key existed);
    it is then taken from results.inference.json, and only that key. A tie-aware metric
    is instead taken from the first of: the run's saved scores, results.inference.json,
    the scores of the --inference-only pass; the last two only if that was a vote pass
    that reproduced the ap in results.json.
    notes: collects the warnings about `metric`; they are printed at once when None.
    """
    warn = print if notes is None else notes.append
    key = _KEY_RE.match(run_prefix)
    prefix = key.group("prefix")
    seed = key.group("seed")
    if seed is None or seed == "*":
        seed = DEFAULT_SEED
    seed_re = r"\d+" if pool_seeds else re.escape(seed)
    suffix = key.group("suffix") or ""
    dir_re = re.compile(
        re.escape(prefix) + r"-fold\d+-seed" + seed_re + re.escape(suffix)
    )
    results = []
    without_scores = []
    for path in sorted(checkpoints_dir.glob("*/results.json")):
        if not dir_re.fullmatch(path.parent.name):
            continue
        with open(path) as f:
            data = json.load(f)
        fold_id = data.get("fold_id")
        if fold_id not in DETECTOR_ORDER:
            continue
        cross = data.get("cross", {})
        if any(
            cross.get(k, float("nan")) != cross.get(k, float("nan"))
            for k in ("ap", "auc_roc", "f1")
        ):
            print(f"  Warning: fold {fold_id} has NaN metrics — skipping.")
            continue
        if metric in _FROM_SCORES:
            if _fill_tieaware_metric(data, path.parent, metric, warn):
                without_scores.append(path.parent.name)
        elif metric is not None:
            side = path.with_name(INFERENCE_RESULTS_NAME)
            unread = _fill_metric_from_inference(data, side, metric)
            for split, reason in unread.items():
                warn(
                    f"  Warning: {path.parent.name} {split}: {metric} not read"
                    f" ({reason})."
                )
        results.append(data)
    if without_scores:
        warn(
            f"  Warning: {metric} not computed, no saved scores:"
            f" {', '.join(without_scores)}."
        )
    if pool_seeds:
        results = _pool_by_fold(results)
    return sorted(results, key=lambda r: r["fold_id"])


class _Rejected(Exception):
    """A result or score file that cannot be used; the message says why."""


@contextmanager
def _reading() -> Iterator[None]:
    """Turn what a damaged file raises into _Rejected. Only file reads go inside, so the
    same exception from a computation on the data stays an error."""
    try:
        yield
    except _UNREADABLE as e:
        raise _Rejected(str(e)) from e


def _require_number(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _Rejected(f"{name} is {value!r}, not a number")


def _require_same_ap(ap: object, expected: object, source: str, name: str) -> None:
    """_Rejected unless two ap values can come from the same scores (NaN never does)."""
    _require_number(ap, "ap")
    _require_number(expected, "ap")
    if not abs(ap - expected) <= _AP_MATCH_TOL:
        raise _Rejected(f"{source} ap {ap:.12g}, {name} {expected:.12g}")


def _split_ap(data: dict, split: str) -> float:
    return data.get(split, {}).get("ap", float("nan"))


def _require_vote(aggregation: object) -> None:
    if aggregation != _PROTOCOL_AGGREGATION:
        raise _Rejected(
            f"its pass used {aggregation!r} aggregation, not {_PROTOCOL_AGGREGATION!r}"
        )


def _fill_metric_from_inference(data: dict, side: Path, metric: str) -> dict[str, str]:
    """Copy `metric` into data's splits from the inference side file where data lacks it.

    Returns, per split left without it, why the side file could not be read.
    """
    missing = [s for s in _SPLITS if metric not in data.get(s, {})]
    if not missing or not side.exists():
        return {}
    try:
        extra = json.loads(side.read_text())
        for s in missing:
            if metric in extra.get(s, {}):
                data.setdefault(s, {})[metric] = extra[s][metric]
                data.setdefault(FROM_INFERENCE, []).append(s)
    except _UNREADABLE as e:
        left = [s for s in missing if metric not in data.get(s, {})]
        return {s: f"{side.name}: {e}" for s in left}
    return {}


def _value_from_scores(
    run_dir: Path,
    results_name: str,
    scores_name: str,
    split: str,
    compute: Callable,
    run_ap: float,
) -> float | None:
    """`compute` on one split's saved scores, or None without a score file.

    _Rejected unless the score file carries its result file's evaluation_id (or neither
    has one) and reproduces that file's ap, which must equal run_ap, the ap in
    results.json. An --inference-only score file must also be a vote pass.
    """
    results_path, scores_path = run_dir / results_name, run_dir / scores_name
    if not scores_path.exists():
        return None
    if not results_path.exists():
        raise _Rejected(f"{results_name} is missing")
    with _reading():
        results = json.loads(results_path.read_text())
        stored_ap = _split_ap(results, split)
        with np.load(scores_path) as z:
            file_id = str(z["evaluation_id"]) if "evaluation_id" in z.files else None
            if file_id != results.get("evaluation_id"):
                raise _Rejected(f"evaluation_id differs from {results_name}")
            aggregation = str(z["aggregation"])
            if scores_name == INFERENCE_SCORES_NAME:
                _require_vote(aggregation)
            y_true = z[f"{split}_y_true"].astype(int)
            y_score = z[f"{split}_{aggregation}"].astype(float)
    if y_true.ndim != 1 or y_score.shape != y_true.shape:
        raise _Rejected("y_true and scores are not 1-D arrays of one length")
    if not np.isfinite(y_score).all():
        raise _Rejected("non-finite score(s)")
    ap = average_precision(y_true, y_score)
    _require_same_ap(ap, stored_ap, "the scores give", results_name)
    _require_same_ap(stored_ap, run_ap, f"{results_name} has", RESULTS_NAME)
    return compute(y_true, y_score)


def _stored_inference_value(
    run_dir: Path, split: str, metric: str, run_ap: float
) -> float | None:
    """One split's `metric` as the --inference-only pass stored it, or None without one.

    _Rejected unless it was a vote pass with run_ap, the ap in results.json, and the
    stored value is a number.
    """
    side = run_dir / INFERENCE_RESULTS_NAME
    if not side.exists():
        return None
    with _reading():
        extra = json.loads(side.read_text())
        if metric not in extra.get(split, {}):
            return None
        aggregation = extra.get("inference", {}).get("aggregation")
        stored_ap = _split_ap(extra, split)
        value = extra[split][metric]
    _require_vote(aggregation)
    _require_same_ap(stored_ap, run_ap, "its", RESULTS_NAME)
    _require_number(value, metric)
    return value


def _fill_tieaware_metric(
    data: dict, run_dir: Path, metric: str, warn: Callable[[str], object]
) -> bool:
    """Supply a tie-aware `metric` for the splits results.json lacks it for.

    Every file rejected on the way is reported, whether or not a later one served the
    split. Returns True if a split is left without the metric and no file was rejected.
    """
    compute = _FROM_SCORES[metric]
    unexplained = False
    for split in _SPLITS:
        if metric in data.get(split, {}):
            continue
        run_ap = _split_ap(data, split)
        # (file, its reader, the marks its value gets), in order of preference
        sources = (
            (
                SCORES_NAME,
                partial(
                    _value_from_scores,
                    run_dir,
                    RESULTS_NAME,
                    SCORES_NAME,
                    split,
                    compute,
                    run_ap,
                ),
                (COMPUTED,),
            ),
            (
                INFERENCE_RESULTS_NAME,
                partial(_stored_inference_value, run_dir, split, metric, run_ap),
                (FROM_INFERENCE,),
            ),
            (
                INFERENCE_SCORES_NAME,
                partial(
                    _value_from_scores,
                    run_dir,
                    INFERENCE_RESULTS_NAME,
                    INFERENCE_SCORES_NAME,
                    split,
                    compute,
                    run_ap,
                ),
                (COMPUTED, FROM_INFERENCE),
            ),
        )
        problems: list[str] = []
        used = None
        for name, read, marks in sources:
            try:
                value = read()
            except _Rejected as e:
                problems.append(f"{name}: {e}")
                continue
            if value is None:
                continue
            data.setdefault(split, {})[metric] = value
            for mark in marks:
                data.setdefault(mark, []).append(split)
            used = name
            break
        if problems:
            outcome = f"taken from {used}" if used else "not computed"
            warn(
                f"  Warning: {run_dir.name} {split}: {metric} {outcome}"
                f" ({'; '.join(problems)})."
            )
        elif not used:
            unexplained = True
    return unexplained


def _pool_by_fold(results: list[dict]) -> list[dict]:
    """Average the per-seed results of each fold into one record (n_seeds notes how many)."""
    by_fold: dict[int, list[dict]] = {}
    for r in results:
        by_fold.setdefault(r["fold_id"], []).append(r)
    pooled = []
    for runs in by_fold.values():
        rec = {
            "fold_id": runs[0]["fold_id"],
            "test_detector": runs[0]["test_detector"],
            "n_seeds": len(runs),
        }
        for mark in (FROM_INFERENCE, COMPUTED):
            splits = sorted({s for r in runs for s in r.get(mark, [])})
            if splits:
                rec[mark] = splits
        for split in _SPLITS:
            keys = dict.fromkeys(k for r in runs for k in r.get(split, {}))
            rec[split] = {}
            for k in keys:
                vals = [
                    r[split][k]
                    for r in runs
                    if isinstance(r.get(split, {}).get(k), (int, float))
                ]
                if not vals:
                    continue
                # Averaged over the seeds that have the key; fewer than all is recorded.
                rec[split][k] = float(np.mean(vals))
                if len(vals) < len(runs):
                    rec.setdefault(PARTIAL_SEEDS, {}).setdefault(split, {})[k] = len(
                        vals
                    )
        pooled.append(rec)
    return pooled


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    return float(np.nanmean(values)), float(np.nanstd(values, ddof=1))


_HDR = f"{'Fold':<6} {'Held-out':<14} {'Cross AP':>9} {'Cross AUC':>10} {'Cross F1':>9} {'ID AP':>8} {'ID AUC':>9} {'ID F1':>8}"
_SEP = "-" * len(_HDR)
# The per-split keys the default table shows.
_TABLE_KEYS = ("ap", "auc_roc", "f1")


def print_variant_table(label: str, results: list[dict]) -> tuple[float, float]:
    """Print one variant table and return (mean_cross_ap, std_cross_ap)."""
    print(f"\n## {label}")
    print(_HDR)
    print(_SEP)
    cross_aps, cross_aucs, cross_f1s = [], [], []
    partial_notes = []
    for r in results:
        fold = r["fold_id"]
        det = r["test_detector"]
        c = r["cross"]
        d = r["in_domain"]
        partial = [
            f"{split} {k} {n}/{r['n_seeds']}"
            for split in _SPLITS
            for k, n in r.get(PARTIAL_SEEDS, {}).get(split, {}).items()
            if k in _TABLE_KEYS
        ]
        if partial:
            partial_notes.append(f"fold {fold}: {', '.join(partial)} seeds")
        print(
            f"{fold:<6} {det:<14} {c['ap']:>9.4f} {c['auc_roc']:>10.4f} {c['f1']:>9.4f}"
            f" {d['ap']:>8.4f} {d['auc_roc']:>9.4f} {d['f1']:>8.4f}"
            + (" +" if partial else "")
        )
        cross_aps.append(c["ap"])
        cross_aucs.append(c["auc_roc"])
        cross_f1s.append(c["f1"])
    print(_SEP)
    ap_mu, ap_sd = mean_std(cross_aps)
    auc_mu, auc_sd = mean_std(cross_aucs)
    f1_mu, f1_sd = mean_std(cross_f1s)
    folds = f"({len(results)}/{len(DETECTOR_ORDER)} folds)"
    print(f"{'Mean':<6} {folds:<14} {ap_mu:>9.4f} {auc_mu:>10.4f} {f1_mu:>9.4f}")
    if len(results) > 1:
        print(f"{'Std':<6} {'':<14} {ap_sd:>9.4f} {auc_sd:>10.4f} {f1_sd:>9.4f}")
    if partial_notes:
        print(
            f"+ pooled over fewer seeds than the fold has: {'; '.join(partial_notes)}"
        )
    return ap_mu, ap_sd


def print_metric_table(
    label: str, results: list[dict], metric: str, notes: list[str] | None = None
) -> tuple[float, float, int]:
    """One variant's table for a single metric (cross and in-domain); n/a where missing.

    A value from an --inference-only pass is marked with "*", one computed from the saved
    scores with "^" (for pooled seeds: at least one seed's value); a pooled value from
    fewer seeds than the fold has with "+". notes (from load_results) go under the heading.
    Returns (mean, std, number of folds) of the cross value over the folds that have it.
    """
    print(f"\n## {label}  ({metric})")
    for note in notes or []:
        print(note)
    print(f"{'Fold':<6} {'Held-out':<14} {'Cross':>9} {'ID':>9}")
    print("-" * 41)

    def fmt(v: float) -> str:
        return f"{v:>9.4f}" if v == v else f"{'n/a':>9}"

    cross_vals = []
    any_filled = any_computed = False
    partial_notes = []
    for r in results:
        filled = r.get(FROM_INFERENCE, [])
        computed = r.get(COMPUTED, [])
        any_filled = any_filled or bool(filled)
        any_computed = any_computed or bool(computed)
        marks = {}
        for split in _SPLITS:
            n = r.get(PARTIAL_SEEDS, {}).get(split, {}).get(metric)
            if n is not None:
                partial_notes.append(
                    f"fold {r['fold_id']} {split}: {n}/{r['n_seeds']} seeds"
                )
            marks[split] = (
                ("*" if split in filled else "")
                + ("^" if split in computed else "")
                + ("+" if n else "")
            )
        c = r["cross"].get(metric, float("nan"))
        d = r["in_domain"].get(metric, float("nan"))
        print(
            f"{r['fold_id']:<6} {r['test_detector']:<14} {fmt(c)}{marks['cross']:<3}"
            f"{fmt(d)}{marks['in_domain']:<3}"
        )
        if c == c:
            cross_vals.append(c)
    mu, sd = mean_std(cross_vals)
    folds = f"({len(cross_vals)}/{len(DETECTOR_ORDER)} folds)"
    print(f"{'Mean':<6} {folds:<14} {fmt(mu)}")
    if len(cross_vals) > 1:
        print(f"{'Std':<6} {'':<14} {fmt(sd)}")
    if any_filled:
        print(
            f"* from {INFERENCE_RESULTS_NAME} (an --inference-only pass; see its"
            " 'inference' block for the evaluation settings)"
        )
    if any_computed:
        print(
            "^ computed from the saved per-frame scores, which reproduce the stored ap"
            " (with *: the scores of the --inference-only pass)"
        )
    if (any_filled or any_computed) and any("n_seeds" in r for r in results):
        print(
            "On a pooled row a mark means at least one seed has it, so marks shown"
            " together may come from different seeds."
        )
    if partial_notes:
        print(
            f"+ pooled over fewer seeds than the fold has: {'; '.join(partial_notes)}"
        )
    return mu, sd, len(cross_vals)


def print_doc_baseline_row(key: str) -> tuple[float, float]:
    """Print a one-line synthetic row for a doc-only baseline (no per-fold data)."""
    label, mu, sd, source = DOC_BASELINES[key]
    print(f"\n## {label}  (doc-only — source: {source})")
    print(f"  Mean cross AP: {mu:.4f}  +/- {sd:.4f}  (no per-fold breakdown available)")
    return mu, sd


def build_menu(
    checkpoints_dir: Path, pool_seeds: bool = False
) -> list[tuple[str, str, bool]]:
    """Return numbered menu entries as (key, display_label, is_live)."""
    entries = []
    for prefix in discover_prefixes(checkpoints_dir, pool_seeds):
        entries.append((prefix, f"{prefix}  (live, {checkpoints_dir}/)", True))
    for key, (label, *_rest) in DOC_BASELINES.items():
        entries.append((key, f"{label}  (doc)", False))
    return entries


def prompt_selection(menu: list[tuple[str, str, bool]]) -> list[int]:
    print("Available results:")
    for i, (_key, label, _is_live) in enumerate(menu, start=1):
        print(f"  {i}. {label}")
    while True:
        choice = input(
            "Select variant(s) to aggregate — comma-separated numbers, or 'all': "
        ).strip()
        if choice.lower() == "all":
            return list(range(1, len(menu) + 1))
        try:
            indices = [int(x.strip()) for x in choice.split(",") if x.strip()]
        except ValueError:
            print("Please enter comma-separated numbers (e.g. 1,3,4) or 'all'.")
            continue
        if all(1 <= i <= len(menu) for i in indices) and indices:
            return indices
        print(f"Numbers must be between 1 and {len(menu)}.")


def parse_select_flag(select: str, menu_len: int) -> list[int]:
    if select.lower() == "all":
        return list(range(1, menu_len + 1))
    try:
        indices = [int(x.strip()) for x in select.split(",") if x.strip()]
    except ValueError:
        raise SystemExit(
            f"Invalid --select value: {select!r}. Use e.g. '1,3,4' or 'all'."
        )
    if not indices or not all(1 <= i <= menu_len for i in indices):
        raise SystemExit(f"--select indices must be between 1 and {menu_len}.")
    return indices


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument(
        "--run-prefix",
        default=None,
        help=(
            "Checkpoint directory prefix to aggregate (single-variant mode, no "
            "menu); unsuffixed seed-42 runs only. For any other group pass the key the "
            "menu prints, '<prefix>-fold*-seed<S><suffix>'. "
            "Omit to use the interactive menu or --select."
        ),
    )
    parser.add_argument(
        "--pool-seeds",
        action="store_true",
        help=(
            "Average every seed of each selected group into one fold row. Off by default: "
            "seeds are repeats of one experiment and are reported separately."
        ),
    )
    parser.add_argument(
        "--select",
        default=None,
        help=(
            "Non-interactive escape hatch: comma-separated menu numbers (e.g. "
            "'1,3,4') or 'all'. Skips the interactive prompt."
        ),
    )
    parser.add_argument(
        "--metric",
        default=None,
        choices=SPLIT_RESULT_KEYS,
        help=(
            "Tabulate one key of the cross / in_domain blocks (for example "
            "recall_at_fpr_1e-3) instead of AP/AUC/F1. Read from results.inference.json "
            "when results.json lacks it (marked *); n/a where no source has it. "
            "ap_tieaware and auc_tieaware are computed from the run's saved scores "
            "(marked ^) before the --inference-only pass is considered, and that pass "
            "is used only if it reproduced the ap in results.json."
        ),
    )
    args = parser.parse_args(argv)

    def print_table(
        label: str, results: list[dict], notes: list[str]
    ) -> tuple[float, float, int | None]:
        if args.metric is None:
            return (*print_variant_table(label, results), None)
        return print_metric_table(label, results, args.metric, notes)

    if args.run_prefix is not None:
        # Single-variant mode: original behavior, bypasses the menu entirely.
        print(
            f"Aggregating: {args.checkpoints_dir}/{args.run_prefix}"
            + ("" if _GROUP_SEP in args.run_prefix else _GROUP_SEP + DEFAULT_SEED)
            + "/results.json\n"
        )
        notes: list[str] = []
        results = load_results(
            args.checkpoints_dir, args.run_prefix, args.pool_seeds, args.metric, notes
        )
        if not results:
            print("No completed fold results found.")
            return
        print_table(args.run_prefix, results, notes)
        return

    menu = build_menu(args.checkpoints_dir, args.pool_seeds)
    if not menu:
        print("No live run results or doc baselines available.")
        return

    if args.select is not None:
        indices = parse_select_flag(args.select, len(menu))
    else:
        indices = prompt_selection(menu)

    summary_rows: list[tuple[str, float, float, int | None]] = []
    for i in indices:
        key, label, is_live = menu[i - 1]
        if is_live:
            notes = []
            results = load_results(
                args.checkpoints_dir, key, args.pool_seeds, args.metric, notes
            )
            if not results:
                print(f"\n## {label}\n  No completed fold results found — skipping.")
                continue
            ap_mu, ap_sd, n_folds = print_table(key, results, notes)
        elif args.metric is not None:
            print(f"\n## {label}\n  Doc-only baseline has no {args.metric} — skipping.")
            continue
        else:
            ap_mu, ap_sd = print_doc_baseline_row(key)
            n_folds = None
        summary_rows.append((label, ap_mu, ap_sd, n_folds))

    if len(summary_rows) > 1:
        name = args.metric or "AP"
        print(f"\n## Cross-variant summary (mean cross {name})")
        col = "" if args.metric else " AP"  # the default header is unchanged
        folds_hdr = f" {'Folds':>6}" if args.metric else ""
        print(f"{'Variant':<55} {'Mean' + col:>8} {'Std' + col:>8}{folds_hdr}")
        print("-" * (73 + len(folds_hdr)))
        for label, mu, sd, n_folds in summary_rows:
            mu_str = f"{mu:>8.4f}" if mu == mu else f"{'n/a':>8}"
            sd_str = f"{sd:>8.4f}" if not (sd != sd) else f"{'—':>8}"
            folds = f" {f'{n_folds}/{len(DETECTOR_ORDER)}':>6}" if args.metric else ""
            print(f"{label:<55} {mu_str} {sd_str}{folds}")


if __name__ == "__main__":
    main()
