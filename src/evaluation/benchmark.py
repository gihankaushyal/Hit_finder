"""Cross-detector leave-one-detector-out evaluation protocol."""

from __future__ import annotations

import json
import math
import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import (
    RECALL_FPR_TARGETS,
    auc_roc,
    average_precision,
    f1_at_optimal_threshold,
    recall_at_fprs,
)

if TYPE_CHECKING:
    from src.data.frame_cache import FrameCache

__all__ = [
    "DETECTORS",
    "SPLIT_TRAIN",
    "SPLIT_VAL",
    "SPLIT_IN_DOMAIN_TEST",
    "SPLIT_CROSS_DETECTOR",
    "build_lodo_folds",
    "build_session_stratified_split",
    "save_split_artifact",
    "load_split_artifact",
    "run_on_loader",
    "run_patch_agg",
    "run_fold",
    "run_benchmark",
    "format_results_table",
]

DETECTORS: list[str] = ["AGIPD", "JUNGFRAU_4M", "ePix10k", "Eiger4M"]

SPLIT_TRAIN = "train"
SPLIT_VAL = "val"
SPLIT_IN_DOMAIN_TEST = "in_domain_test"
SPLIT_CROSS_DETECTOR = "cross_detector_eval"

# A tile votes "hit" when its softmax hit probability exceeds this; the frame score is the
# fraction of tiles that vote.
VOTE_SCORE_THRESHOLD = 0.5
INFERENCE_BATCH_SIZE_DEFAULT = 64


def build_lodo_folds() -> list[dict]:
    """Return the 4 leave-one-detector-out fold definitions.

    Each fold: {"fold_id": int, "test_detector": str, "train_detectors": list[str]}
    """
    return [
        {
            "fold_id": i + 1,
            "test_detector": detector,
            "train_detectors": [d for d in DETECTORS if d != detector],
        }
        for i, detector in enumerate(DETECTORS)
    ]


def build_session_stratified_split(
    sessions: list[dict],
    test_detector: str,
    ratios: tuple[float, float, float] = (0.80, 0.10, 0.10),
    fold: int | None = None,
    variant: str | None = None,
    seed: int = 42,
) -> dict:
    """Build a session-level split artifact.

    Sessions from test_detector get SPLIT_CROSS_DETECTOR.
    Remaining sessions are assigned greedy train/val/in_domain_test
    (sorted by frame_count descending, bucket fills in ratio order).

    The algorithm is fully deterministic from the sorted order of sessions by
    frame_count. The ``seed`` parameter is accepted for API forward-compatibility
    but has no effect on the current implementation.
    """
    if variant == "semi_supervised_lodo":
        raise NotImplementedError(
            "semi_supervised_lodo is not yet implemented. "
            "Phase 5 will add unlabeled held-out frames to the MAE pretraining pool."
        )

    held_out = [s for s in sessions if s["detector"] == test_detector]
    train_pool = sorted(
        [s for s in sessions if s["detector"] != test_detector],
        key=lambda s: s["frame_count"],
        reverse=True,
    )

    bucket_names = [SPLIT_TRAIN, SPLIT_VAL, SPLIT_IN_DOMAIN_TEST]
    bucket_targets = [r * len(train_pool) for r in ratios]
    bucket_counts = [0, 0, 0]
    splits: dict[str, str] = {}

    for s in train_pool:
        deficits = [bucket_targets[i] - bucket_counts[i] for i in range(3)]
        chosen = int(np.argmax(deficits))
        splits[s["session_id"]] = bucket_names[chosen]
        bucket_counts[chosen] += 1

    # Guarantee every bucket is non-empty when there are enough sessions to fill
    # them. With a small train_pool the greedy fill can starve val/in_domain_test
    # (all sessions land in train), and an empty val set yields nan eval metrics
    # that break checkpoint selection downstream. Deterministic repair: move one
    # session from the largest bucket into each empty one.
    if len(train_pool) >= len(bucket_names):
        train_pool_ids = [s["session_id"] for s in train_pool]
        for i in range(len(bucket_names)):
            if bucket_counts[i] == 0:
                donor = int(np.argmax(bucket_counts))
                donor_ids = [
                    sid for sid in train_pool_ids if splits[sid] == bucket_names[donor]
                ]
                move_id = donor_ids[-1]
                splits[move_id] = bucket_names[i]
                bucket_counts[donor] -= 1
                bucket_counts[i] += 1

    for s in held_out:
        splits[s["session_id"]] = SPLIT_CROSS_DETECTOR

    return {
        "fold": fold,
        "variant": variant,
        "test_detector": test_detector,
        "splits": splits,
    }


def save_split_artifact(artifact: dict, path: str | Path) -> None:
    """Write split artifact to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write-then-rename so concurrent jobs (several seeds of one fold share this file) and
    # readers never see a truncated JSON.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w") as f:
            json.dump(artifact, f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_split_artifact(path: str | Path) -> dict:
    """Load split artifact from a JSON file."""
    with open(path) as f:
        return json.load(f)


HEADLINE_KEYS = ("ap", "auc_roc", "f1", "threshold")


def _nan_headline(y_score: np.ndarray, where: str = "") -> dict[str, float] | None:
    """NaN for the four headline keys, with one warning, when y_score is not all finite.

    Returns None when every score is finite. AP, AUC and F1 rank a NaN frame differently
    (first, last, never positive), so none of them is a measurement on such a score.
    """
    n_bad = int((~np.isfinite(y_score)).sum())
    if not n_bad:
        return None
    warnings.warn(
        f"{n_bad} non-finite score(s){where}: {', '.join(HEADLINE_KEYS)} are NaN",
        stacklevel=3,
    )
    return dict.fromkeys(HEADLINE_KEYS, float("nan"))


def run_on_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str = "cpu",
) -> dict[str, float]:
    """Run model on a DataLoader; return ap, auc_roc, f1, threshold.

    Model must output logits with shape [batch, 1], [batch], or [batch, 2].
    For [batch, 2], softmax is applied and the positive-class (index 1) column
    is used as the score. For [batch, 1] or [batch], sigmoid is applied.
    """
    model.to(device)
    model.eval()
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            if logits.ndim == 2 and logits.shape[1] == 2:
                scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            else:
                scores = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
            all_scores.append(scores)
            all_labels.append(labels.numpy())

    if not all_scores:
        return {
            "ap": float("nan"),
            "auc_roc": float("nan"),
            "f1": float("nan"),
            "threshold": float("nan"),
        }

    y_score = np.concatenate(all_scores)
    y_true = np.concatenate(all_labels)

    nan_keys = _nan_headline(y_score)
    if nan_keys is not None:
        return nan_keys
    best_f1, threshold = f1_at_optimal_threshold(y_true, y_score)
    return {
        "ap": average_precision(y_true, y_score),
        "auc_roc": auc_roc(y_true, y_score),
        "f1": best_f1,
        "threshold": threshold,
    }


def run_patch_agg(
    model: torch.nn.Module,
    session_map: dict[str, Path],
    session_ids: list[str],
    label_key: str = "entry_1/labels/hit",
    patch_size: int = 224,
    patch_stride: int = 224,
    min_hit_patches: int = 3,
    device: str = "cpu",
    inference_batch_size: int = INFERENCE_BATCH_SIZE_DEFAULT,
    aggregation: str = "vote",
    frame_cache: "FrameCache | None" = None,
    return_breakdown: bool = False,
    return_test_metrics: bool = False,
) -> dict[str, Any]:
    """Evaluate a model on full frames using patch-grid aggregation.

    For each frame: tile into complete patch_size×patch_size patches → GCN →
    LCN each patch → run all patches through the model in mini-batches →
    reduce to a single frame-level score (max softmax over patches or vote).

    Replaces run_on_loader for all evaluation steps (validation during training,
    in-domain test, and cross-detector test). The gradient-update training loop
    is unaffected.

    Args:
        model: Trained classifier with 2-class head.
        session_map: Mapping from session_id to CXI file path.
        session_ids: Subset of sessions to evaluate.
        label_key: HDF5 key for per-frame labels.
        patch_size: Patch side length in pixels (default 224).
        patch_stride: Step between patches in pixels.
        min_hit_patches: Reserved for future vote-based binary thresholding.
            Currently not used in any computation inside this function.
        device: Torch device string ('cpu' or 'cuda').
        inference_batch_size: Patches per forward pass.
        aggregation: Frame-score reduction over patches. "vote" (default):
            hit_count/n_patches where hit_count = patches with softmax[:,1] > 0.5.
            "max": max softmax across patches (kept for backward compat).
        frame_cache: Optional FrameCache. On a hit, the read/assembly/GCN prefix
            is skipped and the cached GCN'd frame is tiled directly. A miss
            falls back to the live path, so a partially built cache is safe.
        return_breakdown: Also return diagnostics for why the frame score moves
            (see `_breakdown_metrics`). Off by default so callers and results.json
            are unchanged.
        return_test_metrics: For the test splits. Also return recall at each fixed
            FPR (`RECALL_FPR_KEYS`), on the aggregation score and on the max-tile
            score, and, under "scores", the per-frame labels, vote and max-tile scores
            (both computed whatever the aggregation) and session ids as numpy arrays,
            for scores.npz; the caller removes "scores" before writing results. Off
            for validation, where too few negatives make 1e-3 meaningless.

    Returns:
        dict with keys: ap, auc_roc, f1, threshold, plus on request the breakdown
        keys, the RECALL_FPR_KEYS (recall at fixed FPR on the aggregation score and on
        the max-tile score) and "scores".
    """
    from src.data.frame_cache import CacheMissError
    from src.preprocessing.geometry import get_assembler, get_geometry
    from src.preprocessing.io import (
        read_detector_description,
        read_embedded_labels,
        read_frame,
    )
    from src.preprocessing.pipeline import (
        _to_2d,
        assemble_only,
        preprocess_eval_patches,
    )

    model.to(device)
    model.eval()

    all_scores: list[float] = []
    all_labels: list[int] = []
    all_vote_scores: list[float] = []
    all_max_scores: list[float] = []
    all_sessions: list[str] = []
    n_bad_patches = 0  # non-finite patch scores, and the frames that hold them
    n_bad_frames = 0

    for sid in session_ids:
        path = Path(session_map[sid])
        # Read labels once; read frames lazily one at a time (never load the whole
        # dataset into RAM). Frame reads use the same candidate-key reader as the
        # training path, so eval works for every detector's CXI key layout — not
        # just files whose data lives under entry_1/data_1/data.
        try:
            labels_arr = read_embedded_labels(path, label_key)
        except (KeyError, OSError) as e:
            warnings.warn(
                f"run_patch_agg: cannot read labels from {path}: {e}; session skipped.",
                stacklevel=2,
            )
            continue
        try:
            desc = read_detector_description(path)
        except (ValueError, KeyError, OSError) as e:
            warnings.warn(
                f"detector desc unavailable for {path}: {e}; "
                "eval LCN will be unmasked (train/eval distribution mismatch).",
                stacklevel=2,
            )
            desc = None

        for frame_idx in range(len(labels_arr)):
            patches_np = None
            patch_tensors = None
            if frame_cache is not None:
                try:
                    gcn_frame, valid_mask, _ = frame_cache.get(path, frame_idx)
                except CacheMissError:
                    pass
                else:
                    # NOTE: on a cache hit, assembly is precomputed, so the
                    # assemble_only() call below is entirely bypassed here. The
                    # cache manifest's staleness keys
                    # (src/data/frame_cache.py::_HITFINDER_KEYS + GCN/LCN
                    # constants + geometry file hashes + pipeline_version) do
                    # NOT cover the assembler-*selection* logic itself — only
                    # its numeric inputs. A future change to *how* a
                    # detector's assembler is chosen will silently keep
                    # serving frames built under the old selection logic
                    # unless the cache is rebuilt from scratch. Any such
                    # change must be paired with a full
                    # `scripts/build_frame_cache.py` rebuild, not just a
                    # manifest/config param bump.
                    from src.preprocessing.augment import patch_grid
                    from src.preprocessing.normalize import lcn_torch

                    tiles = patch_grid(gcn_frame, patch_size, patch_stride)
                    if not tiles:
                        warnings.warn(
                            f"patch_grid: no complete patch fits in frame "
                            f"{frame_idx} of {path} (shape {gcn_frame.shape}); "
                            "frame excluded from eval metrics.",
                            stacklevel=2,
                        )
                        continue
                    mask_tiles = patch_grid(valid_mask, patch_size, patch_stride)
                    # Safe only here: valid_mask from frame_cache.get() is always a real
                    # array (never None), so lcn_torch's zero-pad-only masked branch is
                    # the correct semantics. The live path below keeps preprocess_eval_patches
                    # (NumPy lcn) because its mask can be None, which needs reflect-pad.
                    patch_tensors = lcn_torch(
                        torch.from_numpy(np.stack(tiles, axis=0)).to(device),
                        masks=torch.from_numpy(np.stack(mask_tiles, axis=0)).to(device),
                    ).unsqueeze(1)

            if patches_np is None and patch_tensors is None:
                frame = read_frame(path, frame_idx)
                # Assemble to native resolution exactly as AsymmetricCXIDataset does,
                # so train and eval see identically-assembled images. Assembly errors
                # propagate uniformly across all 4 detectors instead of silently
                # degrading to an unassembled passthrough — except when desc is None
                # (detector description unreadable, warned above), where geometry
                # lookup is impossible and _to_2d() is the only option.
                if desc is None:
                    assembled = _to_2d(frame)
                else:
                    pads = get_geometry(desc)
                    assembler = get_assembler(desc)
                    assembled = assemble_only(frame, pads, desc, assembler=assembler)
                try:
                    patches_np = preprocess_eval_patches(
                        assembled,
                        patch_size=patch_size,
                        stride=patch_stride,
                        detector_desc=desc,
                    )
                except ValueError:
                    warnings.warn(
                        f"preprocess_eval_patches: no complete patch fits in frame "
                        f"{frame_idx} of {path} (shape {assembled.shape}); "
                        "frame excluded from eval metrics.",
                        stacklevel=2,
                    )
                    continue

            if patches_np is not None:
                patch_tensors = torch.from_numpy(patches_np).unsqueeze(1).to(device)
            patch_scores_list: list[np.ndarray] = []
            with torch.no_grad():
                for i in range(0, len(patch_tensors), inference_batch_size):
                    batch = patch_tensors[i : i + inference_batch_size]
                    logits = model(batch)
                    if logits.ndim == 2 and logits.shape[1] == 2:
                        s = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                    else:
                        s = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
                    patch_scores_list.append(s)

            patch_scores = np.concatenate(patch_scores_list)
            n_patches = len(patch_scores)
            n_bad = int((~np.isfinite(patch_scores)).sum())
            n_bad_patches += n_bad
            n_bad_frames += bool(n_bad)
            vote_frac = float((patch_scores > VOTE_SCORE_THRESHOLD).sum()) / max(
                n_patches, 1
            )
            if n_patches and n_bad == n_patches:
                # every patch is non-finite: no evidence either way
                vote_frac = math.nan
            if aggregation == "vote":
                frame_score = vote_frac
            elif aggregation == "max":
                frame_score = float(patch_scores.max())
            else:
                raise ValueError(
                    f"aggregation must be 'max' or 'vote', got {aggregation!r}"
                )
            all_scores.append(frame_score)
            all_vote_scores.append(vote_frac)
            all_max_scores.append(float(patch_scores.max()) if n_patches else 0.0)
            all_labels.append(int(round(float(labels_arr[frame_idx]))))
            all_sessions.append(sid)

    if n_bad_patches:
        warnings.warn(
            f"{n_bad_patches} non-finite patch score(s) in {n_bad_frames} frame(s) over"
            f" sessions {', '.join(session_ids)}: a NaN patch counts as no vote (a frame whose"
            " patches are all non-finite gets a NaN vote), and the frame's max-tile score is"
            " non-finite",
            stacklevel=2,
        )
    y_true = np.array(all_labels, dtype=int)
    vote = np.array(all_vote_scores, dtype=float)
    max_score = np.array(all_max_scores, dtype=float)
    if not all_scores:
        nan = float("nan")
        out: dict[str, Any] = {"ap": nan, "auc_roc": nan, "f1": nan, "threshold": nan}
        if return_test_metrics:  # no frames: NaN for every key
            out.update(_recall_metrics(y_true, vote, max_score, session_ids))
    else:
        y_score = np.array(all_scores)
        nan_keys = _nan_headline(y_score, f" over sessions {', '.join(session_ids)}")
        if nan_keys is not None:
            out = nan_keys
        else:
            best_f1, threshold = f1_at_optimal_threshold(y_true, y_score)
            out = {
                "ap": average_precision(y_true, y_score),
                "auc_roc": auc_roc(y_true, y_score),
                "f1": best_f1,
                "threshold": threshold,
            }
        if return_test_metrics:
            out.update(_recall_metrics(y_true, y_score, max_score, session_ids))
        if return_breakdown:
            out.update(_breakdown_metrics(y_true, vote, max_score))
    if return_test_metrics:
        out["scores"] = {
            "y_true": y_true.astype(np.int8),
            "vote": vote.astype(np.float32),
            "max": max_score.astype(np.float32),
            "session": np.array(all_sessions, dtype=str),
        }
    return out


def _recall_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    max_score: np.ndarray,
    session_ids: list[str] | None = None,
) -> dict[str, float]:
    """Recall at each fixed FPR, on the aggregation score and on the max-tile score.

    A score with any NaN or infinite value gets NaN for its keys and a warning naming
    the sessions, so one bad patch does not cost the fold its other test results.
    """
    out: dict[str, float] = {}
    targets = list(RECALL_FPR_TARGETS.values())

    def points(score: np.ndarray, name: str) -> list[tuple[float, float]]:
        n_bad = int((~np.isfinite(score)).sum())
        if n_bad:
            warnings.warn(
                f"{n_bad} non-finite {name} score(s) over sessions"
                f" {', '.join(session_ids or [])}: their recall_at_fpr keys are NaN",
                stacklevel=3,
            )
            return [(float("nan"), float("nan"))] * len(targets)
        return recall_at_fprs(y_true, score, targets)

    agg_points = points(y_score, "aggregation")
    max_points = points(max_score, "max-tile")
    for t, agg, mx in zip(RECALL_FPR_TARGETS, agg_points, max_points, strict=True):
        out[f"recall_at_fpr_{t}"], out[f"fpr_at_fpr_{t}"] = agg
        out[f"max_recall_at_fpr_{t}"], out[f"max_fpr_at_fpr_{t}"] = mx
    return out


def _tie_aware_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AP with each distinct score as one threshold (equals sklearn's average_precision_score)."""
    order = np.argsort(-y_score, kind="stable")
    y, sc = y_true[order], y_score[order]
    tp = np.cumsum(y)
    last_of_group = np.r_[sc[1:] != sc[:-1], True]
    tp_g, n_g = tp[last_of_group], (np.arange(len(y)) + 1)[last_of_group]
    precision, recall = tp_g / n_g, tp_g / y.sum()
    return float(np.sum(precision * np.diff(recall, prepend=0.0)))


def _tie_aware_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """ROC AUC where tied pos/neg pairs count 0.5 (Mann-Whitney)."""
    n_pos = int((y_true == 1).sum())
    n_neg = len(y_true) - n_pos
    # Midranks (tied scores share their average rank) give the Mann-Whitney U in
    # O(n log n) memory-flat time, equal to counting tied pairs as 0.5.
    _, inverse, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    midrank = (ends - counts + 1 + ends) / 2.0
    ranks = midrank[inverse]
    u = ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _breakdown_metrics(
    y_true: np.ndarray, vote: np.ndarray, max_score: np.ndarray
) -> dict[str, float]:
    """Diagnostics for a falling validation score.

    - pos_zero_vote_frac: hit frames where no tile scored > 0.5 (missed hits).
    - neg_any_vote_frac: non-hit frames where at least one tile scored > 0.5.
    - ap_max / auc_max: ranking quality when frames are scored by the best tile (tie-aware:
      saturated float32 tile scores can tie at exactly 1.0, so index order must not decide).
    - ap_vote_tieaware / auc_vote_tieaware: the vote score with tied scores treated as
      one threshold step (sklearn's convention). Our own AP (index-order ties) and AUC
      (positives-first ties) disagree on tied scores; a gap to these exposes it.
    - pos_vote_mean / neg_max_mean: mean vote on hits, mean best-tile score on non-hits.
    """
    pos, neg = y_true == 1, y_true == 0
    nan = float("nan")
    both = bool(pos.any() and neg.any())
    n_bad_max = int((~np.isfinite(max_score)).sum())  # np.unique collapses NaNs
    if n_bad_max:
        warnings.warn(
            f"{n_bad_max} non-finite max-tile score(s): ap_max and auc_max are NaN",
            stacklevel=3,
        )
    max_ok = both and not n_bad_max
    n_bad_vote = int((~np.isfinite(vote)).sum())
    if n_bad_vote:
        warnings.warn(
            f"{n_bad_vote} non-finite vote score(s) (a frame whose patches are all"
            " non-finite): the vote entries are NaN",
            stacklevel=3,
        )
    pos_ok, neg_ok = pos.any() and not n_bad_vote, neg.any() and not n_bad_vote
    vote_ok = both and not n_bad_vote
    return {
        "pos_zero_vote_frac": float((vote[pos] == 0).mean()) if pos_ok else nan,
        "neg_any_vote_frac": float((vote[neg] > 0).mean()) if neg_ok else nan,
        "ap_max": _tie_aware_ap(y_true, max_score) if max_ok else nan,
        "auc_max": _tie_aware_auc(y_true, max_score) if max_ok else nan,
        "ap_vote_tieaware": _tie_aware_ap(y_true, vote) if vote_ok else nan,
        "auc_vote_tieaware": _tie_aware_auc(y_true, vote) if vote_ok else nan,
        "pos_vote_mean": float(vote[pos].mean()) if pos_ok else nan,
        "neg_max_mean": float(max_score[neg].mean()) if neg.any() else nan,
    }


def run_fold(
    model: torch.nn.Module,
    split_artifact: dict,
    session_map: dict[str, Path],
    device: str = "cpu",
    patch_stride: int = 224,
    min_hit_patches: int = 3,
    label_key: str = "entry_1/labels/hit",
    aggregation: str = "vote",
) -> dict[str, float]:
    """Evaluate model on the held-out cross-detector sessions for one fold.

    Uses patch-grid aggregation: tiles each frame into 224×224 patches, runs
    all patches through the model, and reduces to a frame-level vote score.
    """
    held_out_ids = [
        sid
        for sid, split in split_artifact["splits"].items()
        if split == SPLIT_CROSS_DETECTOR
    ]
    metrics = run_patch_agg(
        model,
        session_map,
        held_out_ids,
        label_key=label_key,
        patch_stride=patch_stride,
        min_hit_patches=min_hit_patches,
        device=device,
        aggregation=aggregation,
    )
    metrics["test_detector"] = split_artifact["test_detector"]
    return metrics


def run_benchmark(
    model: torch.nn.Module,
    split_artifacts: list[dict],
    session_map: dict[str, Path],
    device: str = "cpu",
    patch_stride: int = 224,
    min_hit_patches: int = 3,
    label_key: str = "entry_1/labels/hit",
    aggregation: str = "vote",
) -> dict:
    """Run all folds and return per-fold results plus mean_ap and std_ap."""
    results: dict = {}
    for artifact in split_artifacts:
        fold_id = artifact.get("fold")
        if fold_id is None:
            raise ValueError(
                f"split_artifact for test_detector='{artifact.get('test_detector')}' "
                "has fold=None. Pass fold=<int> to build_session_stratified_split."
            )
        results[f"fold_{fold_id}"] = run_fold(
            model,
            artifact,
            session_map,
            device,
            patch_stride=patch_stride,
            min_hit_patches=min_hit_patches,
            label_key=label_key,
            aggregation=aggregation,
        )

    ap_values = [v["ap"] for v in results.values()]
    results["mean_ap"] = float(np.mean(ap_values))
    results["std_ap"] = float(np.std(ap_values, ddof=1))
    return results


def format_results_table(
    results: dict,
    oracle_ap: dict[str, float] | None = None,
) -> str:
    """Format a results table showing per-fold AP and optional oracle comparison.

    oracle_ap: {detector_name: oracle_AP} — within-detector upper bound.
    """
    has_oracle = oracle_ap is not None
    header = f"{'Fold':<8} {'Detector':<15} {'AP':>8}"
    if has_oracle:
        header += f"  {'Oracle AP':>10}  {'Rel. Gap':>9}"

    sep = "-" * len(header)
    lines = [header, sep]

    for fold_id in range(1, len(DETECTORS) + 1):
        fold_key = f"fold_{fold_id}"
        fold_data = results.get(fold_key, {})
        ap = fold_data.get("ap", float("nan"))
        detector = fold_data.get("test_detector", DETECTORS[fold_id - 1])
        line = f"{fold_key:<8} {detector:<15} {ap:>8.4f}"
        if has_oracle:
            o_ap = oracle_ap.get(detector, float("nan"))
            if o_ap is not None and o_ap > 0:
                gap = (o_ap - ap) / o_ap * 100
                line += f"  {o_ap:>10.4f}  {gap:>8.1f}%"
            else:
                line += f"  {'N/A':>10}  {'N/A':>9}"
        lines.append(line)

    lines.append(sep)
    mean_ap = results.get("mean_ap", float("nan"))
    std_ap = results.get("std_ap", float("nan"))
    mean_line = f"{'Mean':<8} {'':<15} {mean_ap:>8.4f}"
    if has_oracle:
        mean_line += f"  {'':>10}  {'+/-' + f' {std_ap:.4f}':>9}"
    else:
        mean_line += f"  +/- {std_ap:.4f}"
    lines.append(mean_line)
    return "\n".join(lines)
