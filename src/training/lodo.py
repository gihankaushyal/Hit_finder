"""Shared LODO fold-construction and train/eval loop (Track 1 + Track 2).

`_train_fold` accepts an optional `model_builder` callable so both the ResNet
asymmetric pipeline (Track 1) and the ViT fine-tune pipeline (Track 2) can
reuse the same loop without duplication.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

from src.data.dataloader import asymmetric_loader
from src.data.dataset import (
    CROP_SIZE,
    POSITIVE_JITTER_EDGE_PAD,
    POSITIVE_JITTER_NONE,
    POSITIVE_JITTER_UNIFORM,
    POSITIVE_JITTERS,
)
from src.data.frame_cache import FrameCache, verify_cache_or_raise
from src.evaluation.benchmark import (
    SPLIT_CROSS_DETECTOR,
    SPLIT_IN_DOMAIN_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    run_patch_agg,
)
from src.evaluation.metric_keys import TIEAWARE_KEYS
from src.evaluation.metrics import RECALL_FPR_KEYS, RECALL_FPR_TARGETS
from src.hitfinders.base import Hitfinder
from src.models.ssl import DROP_PATH_RATE_DEFAULT, HEAD_INIT_DEFAULT
from src.models.supervised import build_supervised_model
from src.training.checkpoint_io import atomic_torch_save, atomic_write
from src.training.inference_results import (
    RESULTS_NAME,
    SPLIT_RESULT_KEYS,
    assess_training,
    fetch_wandb_history,
    inference_block,
    inference_result_path,
    scores_path_for,
    summary_updates,
    training_block,
    wandb_enabled,
    write_scores,
)
from src.training.recipe import (
    DEFAULT_LAYER_DECAY,
    DEFAULT_WARMUP_EPOCHS,
    LR_CONSTANT,
    apply_lr_schedule,
    build_optimizer,
)
from src.training.train_supervised import _set_seeds, train_one_epoch
from src.training.wandb_identity import resolve_wandb_id, wandb_id_for_training

# Keys of the val metrics dict that are logged under their own names; every other key
# (the optional breakdown) is logged as `val/<key>`.
_BASE_VAL_KEYS = ("ap", "auc_roc", "f1", "threshold")

# Written every epoch so a resume continues where the run stopped; best.pt (the
# evaluated checkpoint) is written only when val F1 improves.
LAST_CHECKPOINT_NAME = "last.pt"
# A last.pt missing one of these was not written by _train_fold; resuming from it
# would silently reset the epoch or the early-stopping state.
LAST_REQUIRED_KEYS = (
    "epoch",
    "model_state_dict",
    "optimizer_state_dict",
    "best_f1",
    "epochs_no_improve",
)


def _load_restore_checkpoint(
    last_path: Path, best_path: Path
) -> tuple[Path | None, dict | None]:
    """The checkpoint a resume restores, loaded on the CPU, and its path.

    last.pt normally. best.pt when there is no last.pt (a run dir from before
    last.pt was written), or when best.pt is newer: best.pt is saved before last.pt
    in an epoch, so a kill between the two leaves it one epoch ahead, and resuming
    from it keeps the evaluated checkpoint and the resumed state in step.
    Loading on the CPU keeps a second copy of the weights off the GPU;
    load_state_dict moves them to the model's device.
    """

    def _load(path: Path) -> dict:
        # weights_only=False needed to restore optimizer_state_dict (our own file).
        return torch.load(path, map_location="cpu", weights_only=False)

    if not last_path.exists():
        return (best_path, _load(best_path)) if best_path.exists() else (None, None)
    last = _load(last_path)
    missing = sorted(set(LAST_REQUIRED_KEYS) - last.keys())
    if missing:
        raise RuntimeError(
            f"cannot resume {last_path}: missing key(s) {missing}. It was not "
            "written by this trainer; start a new run with --override-training."
        )
    if best_path.exists():
        # mmap maps the file: the comparison reads two values, not the weights.
        peek = torch.load(best_path, map_location="cpu", weights_only=False, mmap=True)
        best_epoch = peek.get("epoch", -1)
        newer = best_epoch > last["epoch"] and not np.isnan(
            peek.get("val_f1", float("nan"))
        )
        del peek
        if newer:
            print(
                f"  best.pt (epoch {best_epoch}) is newer than last.pt (epoch "
                f"{last['epoch']}): resuming from best.pt."
            )
            return best_path, _load(best_path)
    return last_path, last


def _build_intra_split(sessions: list[dict]) -> dict:
    """80/10/10 greedy split within a single detector — no cross-detector held-out set.

    Mirrors the greedy algorithm in build_session_stratified_split() but assigns
    every session to train/val/in_domain_test instead of segregating a test detector.
    """
    sorted_sessions = sorted(sessions, key=lambda s: s["frame_count"], reverse=True)
    bucket_names = [SPLIT_TRAIN, SPLIT_VAL, SPLIT_IN_DOMAIN_TEST]
    ratios = [0.80, 0.10, 0.10]
    bucket_targets = [r * len(sorted_sessions) for r in ratios]
    bucket_counts = [0, 0, 0]
    splits: dict[str, str] = {}
    for s in sorted_sessions:
        deficits = [bucket_targets[i] - bucket_counts[i] for i in range(3)]
        chosen = int(np.argmax(deficits))
        splits[s["session_id"]] = bucket_names[chosen]
        bucket_counts[chosen] += 1
    detector = sorted_sessions[0]["detector"] if sorted_sessions else "unknown"
    return {"fold": 0, "variant": "intra", "test_detector": detector, "splits": splits}


def build_sessions(
    lodo_cfg: dict,
) -> tuple[list[dict], dict[str, Path]]:
    """Discover CXI files under each detector dir and build session records.

    Returns:
        sessions:    List of dicts with keys session_id, detector, frame_count.
        session_map: Mapping from session_id to absolute CXI Path.
    """
    sessions: list[dict] = []
    session_map: dict[str, Path] = {}
    pattern = lodo_cfg.get("cxi_pattern", "compressed*.cxi")
    label_key = lodo_cfg.get("label_key", "entry_1/labels/hit")

    for detector, dir_str in lodo_cfg["detector_dirs"].items():
        det_dir = Path(dir_str)
        for cxi in sorted(det_dir.glob(pattern)):
            with h5py.File(cxi, "r") as f:
                n_frames = int(f[label_key].shape[0])
            sid = f"{detector}_{cxi.stem}"
            sessions.append(
                {"session_id": sid, "detector": detector, "frame_count": n_frames}
            )
            session_map[sid] = cxi

    return sessions, session_map


def _write_inference_summary(
    cfg: dict, run_name: str, updates: dict, wandb_id: str | None = None
) -> None:
    """Record an inference pass in the closed-out W&B run's summary, if W&B is on.

    Runs after the result file is written, so a W&B failure can never lose the
    metrics: it only warns. The run is touched only now that the metrics exist, so
    a failed evaluation cannot leave it marked crashed. No config or tags are sent,
    and the settings stop the resumed run from re-uploading metadata, console
    output, system stats or code.
    """
    import wandb

    if not wandb_enabled():
        return
    try:
        run = wandb.init(
            project=cfg["wandb"]["project"],
            entity=cfg["wandb"].get("entity"),
            id=wandb_id or run_name,
            name=run_name,
            resume="allow",
            settings=wandb.Settings(
                console="off",
                x_disable_stats=True,
                x_disable_meta=True,
                save_code=False,
            ),
        )
        try:
            for key, value in updates.items():
                run.summary[key] = value
        finally:
            wandb.finish()
    except Exception as exc:  # the local result file is already written
        print(f"  [wandb] could not record the inference summary: {exc!r}")


def check_crop_options(cfg: dict) -> None:
    """Validate the crop-placement keys and demand a run suffix when they are non-default.

    Called by both entry points right after the config is loaded, i.e. before the checkpoint
    collision gate can rotate or delete a run directory.
    """
    asym = cfg.get("asymmetric", {})
    jitter = asym.get("positive_jitter", POSITIVE_JITTER_NONE)
    pad = asym.get("jitter_edge_pad", POSITIVE_JITTER_EDGE_PAD)
    if jitter not in POSITIVE_JITTERS:
        raise ValueError(
            f"asymmetric.positive_jitter must be one of {POSITIVE_JITTERS}, got {jitter!r}"
        )
    if not 0 <= pad < CROP_SIZE // 2:
        raise ValueError(
            f"asymmetric.jitter_edge_pad must be in [0, {CROP_SIZE // 2}), got {pad}"
        )
    require_run_suffix_for_crop_options(
        jitter,
        bool(asym.get("crop_within_frame", False)),
        cfg.get("wandb", {}).get("run_suffix", ""),
        "the v2 baseline run",
    )


# Last dash-separated word of the run suffix that each non-default crop arm must carry, so a
# typed --run-suffix cannot send one arm into another arm's run directory (the ViT configs
# take their suffix from the command line, not from the YAML).
CROP_ARM_SUFFIX_TOKENS = {
    (POSITIVE_JITTER_UNIFORM, True): "jitter",
    (POSITIVE_JITTER_UNIFORM, False): "jitteronly",
    (POSITIVE_JITTER_NONE, True): "inframe",
}
_RESERVED_ARM_WORDS = frozenset(CROP_ARM_SUFFIX_TOKENS.values())
# One leading dash, words joined by single dashes (the form fold_run_name concatenates verbatim),
# each word in the alphabet the ViT CLI already allows (RUN_SUFFIX_RE), which is also what a
# W&B run id accepts.
_ARM_SUFFIX_FORM = re.compile(r"-[A-Za-z0-9_.]+(?:-[A-Za-z0-9_.]+)*")


def require_run_suffix_for_crop_options(
    positive_jitter: str, crop_within_frame: bool, run_suffix: str, baseline_name: str
) -> None:
    """A run's crop options and its run suffix must name the same crop arm.

    Non-default crop options need a suffix (else the run lands in the baseline directory) of the
    form `-word[-word...]` whose last word names the arm: jitter, jitteronly or inframe (a recipe
    prefix such as `careful-` may come before it), and which holds no other arm word. Default
    crop options must not carry any arm word, or the run would look like one of the arms.
    """
    crop_within_frame = bool(crop_within_frame)
    run_suffix = run_suffix or ""  # an empty YAML key (`run_suffix:`) loads as None
    words = run_suffix.lstrip("-").split("-")
    last_word = words[-1]
    # case-folded and stripped: a stray newline or capital must not slip past the check
    arm_words = [
        w.strip().lower() for w in words if w.strip().lower() in _RESERVED_ARM_WORDS
    ]
    if positive_jitter == POSITIVE_JITTER_NONE and not crop_within_frame:
        if arm_words:
            raise ValueError(
                f"default crop options (positive_jitter='none', crop_within_frame=False) but "
                f"wandb.run_suffix {run_suffix!r} names the '{arm_words[0]}' crop arm; a "
                "baseline-crop run must not carry an arm word anywhere in its suffix."
            )
        return
    if not run_suffix:
        raise ValueError(
            "the crop options are non-default (positive_jitter / crop_within_frame) but "
            "wandb.run_suffix is empty; the run "
            f"would resolve to the baseline directory {baseline_name}. "
            "Set a run suffix (e.g. -jitter)."
        )
    token = CROP_ARM_SUFFIX_TOKENS.get((positive_jitter, crop_within_frame))
    if token is None:
        raise ValueError(
            f"no run-suffix rule for positive_jitter={positive_jitter!r} with "
            f"crop_within_frame={crop_within_frame}; add it to CROP_ARM_SUFFIX_TOKENS."
        )
    if not _ARM_SUFFIX_FORM.fullmatch(run_suffix):
        raise ValueError(
            f"wandb.run_suffix {run_suffix!r} must start with a single '-' and join words of "
            "letters, digits, '_' or '.' with single '-' (for example -careful-"
            + token
            + ")."
        )
    if last_word != token:
        raise ValueError(
            f"positive_jitter={positive_jitter!r} with crop_within_frame={crop_within_frame} is "
            f"the '{token}' arm, but wandb.run_suffix is {run_suffix!r}: its last dash-separated "
            f"word must end in '{token}' (e.g. -{token} or -careful-{token}) so the run cannot "
            "land in another arm's directory."
        )
    if len(arm_words) > 1:
        raise ValueError(
            f"wandb.run_suffix {run_suffix!r} names more than one crop arm ({arm_words}); an "
            f"arm run carries exactly one arm word, '{token}', and it comes last."
        )


def _train_fold(
    fold: dict,
    split_artifact: dict,
    session_map: dict[str, Path],
    cfg: dict,
    hitfinder: Hitfinder,
    device: str,
    num_workers_override: int | None = None,
    resume_training: bool = False,
    model_builder: Callable[[], nn.Module] | None = None,
    run_name_prefix: str | None = None,
    extra_results: dict | None = None,
    frame_cache: FrameCache | None = None,
    inference_only: bool = False,
) -> dict:
    """Train one LODO fold and return metrics.

    `model_builder`: when provided, replaces the default ResNet construction.
      The callable takes no arguments and returns an uninitialised `nn.Module`.
      Backbone/num_classes checkpoint validation is skipped for custom builders.
    `run_name_prefix`: overrides the default `{backbone}-asymmetric` prefix in
      the wandb run name and checkpoint directory.
    `extra_results`: extra keys merged into the per-fold results.json. The key
      `training` is reserved for the training loop (see `training_block`).
    `frame_cache`: optional two-tier FrameCache. When supplied, its manifest is
      verified against `cfg` before any training starts, and it is forwarded to
      the training loader and to every run_patch_agg call.
    `inference_only`: evaluate an existing best.pt on the in-domain and
      cross-detector sets without training. The training loader, optimizer and
      epoch loop are never built; W&B (when enabled) only receives run-summary
      entries under `inference/`; the result goes to results.json if the run
      has none, else to results.inference.json (see inference_results.py).
    """
    if extra_results and "training" in extra_results:
        raise ValueError(
            "extra_results may not set 'training': that key is written by the training loop"
        )

    import wandb

    verify_cache_or_raise(frame_cache, cfg)

    backbone = cfg["model"].get("backbone", "vit_small_mae")
    seed = cfg["seed"]
    fold_id = fold["fold_id"]
    batch_size = cfg["training"]["batch_size"]
    num_workers = (
        num_workers_override
        if num_workers_override is not None
        else cfg["training"]["num_workers"]
    )
    epochs = cfg["training"]["epochs"]
    patience = cfg["training"].get("early_stopping_patience", 10)
    # Opt-in diagnostics (default off): extra val metrics per epoch, and weights
    # saved as epoch<N>.pt at the listed epochs, independent of best.pt.
    log_val_breakdown = cfg["training"].get("log_val_breakdown", False)
    save_epochs = set(cfg["training"].get("save_epochs", []))
    _tr, _ssl = cfg["training"], cfg.get("ssl", {})
    print(
        "  recipe: "
        f"lr={_tr.get('learning_rate')} wd={_tr.get('weight_decay')} epochs={epochs} "
        f"patience={patience} warmup_epochs={_tr.get('warmup_epochs', DEFAULT_WARMUP_EPOCHS)} "
        f"lr_schedule={_tr.get('lr_schedule', LR_CONSTANT)} "
        f"layer_decay={_tr.get('layer_decay', DEFAULT_LAYER_DECAY)} "
        + (
            f"drop_path_rate={_ssl.get('drop_path_rate', DROP_PATH_RATE_DEFAULT)} "
            f"head_init={_ssl.get('head_init', HEAD_INIT_DEFAULT)} "
            if _ssl  # ViT-only settings; a ResNet run has no ssl block
            else ""
        )
        + f"log_val_breakdown={log_val_breakdown} save_epochs={sorted(save_epochs)}"
    )
    if any(e > epochs for e in save_epochs):
        print(f"  Warning: save_epochs {sorted(save_epochs)} exceeds epochs={epochs}")

    prefix = run_name_prefix or f"{backbone}-asymmetric"
    run_suffix = cfg.get("wandb", {}).get("run_suffix", "")
    run_name = f"{prefix}-fold{fold_id}-seed{seed}{run_suffix}"

    label_key = cfg["lodo"].get("label_key", "entry_1/labels/hit")
    hit_frac = cfg.get("asymmetric", {}).get("hit_frac", 0.5)
    hard_neg_max_attempts = cfg.get("asymmetric", {}).get("hard_neg_max_attempts", 50)
    crops_per_frame = cfg.get("asymmetric", {}).get("crops_per_frame", 1)
    positive_jitter = cfg.get("asymmetric", {}).get(
        "positive_jitter", POSITIVE_JITTER_NONE
    )
    jitter_edge_pad = cfg.get("asymmetric", {}).get(
        "jitter_edge_pad", POSITIVE_JITTER_EDGE_PAD
    )
    crop_within_frame = bool(cfg.get("asymmetric", {}).get("crop_within_frame", False))
    require_run_suffix_for_crop_options(
        positive_jitter,
        crop_within_frame,
        run_suffix,
        f"{prefix}-fold{fold_id}-seed{seed}",
    )
    print(
        f"  crops: hit_frac={hit_frac} crops_per_frame={crops_per_frame} "
        f"positive_jitter={positive_jitter} jitter_edge_pad={jitter_edge_pad} "
        f"crop_within_frame={crop_within_frame}"
    )

    ckpt_dir = Path("checkpoints") / run_name
    # Must run AFTER check_checkpoint_collisions' real (non-dry) pass, which may
    # rotate wandb_id.txt; resolving earlier would log to the superseded run.
    wandb_id = resolve_wandb_id(ckpt_dir, run_name)
    ckpt_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / LAST_CHECKPOINT_NAME
    if inference_only:
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"--inference-only needs an existing checkpoint: {ckpt_path}"
            )
    else:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if ckpt_path.exists() and not resume_training:
            raise RuntimeError(
                f"{ckpt_path} already exists: pass resume_training or inference_only "
                "(the entry points gate this before calling _train_fold)."
            )
    # Recorded in results.json (training_block); stay None/False when nothing trains here.
    last_epoch: int | None = None
    early_stopped = False

    train_dl = None
    if not inference_only:
        train_ids = [
            sid for sid, s in split_artifact["splits"].items() if s == SPLIT_TRAIN
        ]
        train_dl = asymmetric_loader(
            session_map=session_map,
            session_ids=train_ids,
            hitfinder=hitfinder,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,
            label_key=label_key,
            frame_cache=frame_cache,
            hit_frac=hit_frac,
            hard_neg_max_attempts=hard_neg_max_attempts,
            crops_per_frame=crops_per_frame,
            positive_jitter=positive_jitter,
            jitter_edge_pad=jitter_edge_pad,
            crop_within_frame=crop_within_frame,
            seed=seed,
        )

    bench_cfg = cfg.get("benchmark", {})
    patch_stride = bench_cfg.get("patch_stride", 224)
    min_hit_patches = bench_cfg.get("min_hit_patches", 3)
    aggregation = bench_cfg.get("aggregation", "vote")

    val_ids = [sid for sid, s in split_artifact["splits"].items() if s == SPLIT_VAL]
    in_domain_ids = [
        sid for sid, s in split_artifact["splits"].items() if s == SPLIT_IN_DOMAIN_TEST
    ]
    cross_ids = [
        sid for sid, s in split_artifact["splits"].items() if s == SPLIT_CROSS_DETECTOR
    ]

    if inference_only:
        train_desc = "train=skipped (inference only)"
    else:
        n_train_frames = len(train_dl.dataset)
        n_train = n_train_frames * crops_per_frame
        train_desc = (
            f"train={n_train} crops ({n_train_frames} frames x {crops_per_frame} "
            "crops/frame)"
        )
    n_val = len(val_ids)
    n_indomain = len(in_domain_ids)
    n_cross = len(cross_ids)

    print(
        f"\n{'='*60}\n"
        f"Fold {fold_id}  |  held-out: {fold['test_detector']}\n"
        f"  {train_desc}  "
        f"val={n_val} sessions  in_domain_test={n_indomain} sessions  cross={n_cross} sessions\n"
        f"{'='*60}"
    )

    _set_seeds(seed)
    if model_builder is not None:
        model = model_builder().to(device)
    else:
        model = build_supervised_model(
            backbone=backbone,
            # best.pt supplies every weight; skip the pretrained-weights download.
            pretrained=cfg["model"]["pretrained"] and not inference_only,
            num_classes=cfg["model"]["num_classes"],
        ).to(device)

    if not inference_only:
        restore_path, _ckpt = (
            _load_restore_checkpoint(last_path, ckpt_path)
            if resume_training
            else (None, None)
        )
        wandb_id = wandb_id_for_training(
            ckpt_dir,
            run_name,
            cfg["wandb"]["project"],
            cfg["wandb"].get("entity"),
            restored_epoch=None if _ckpt is None else _ckpt.get("epoch", 0),
        )
        wandb.init(
            project=cfg["wandb"]["project"],
            entity=cfg["wandb"].get("entity"),
            id=wandb_id,
            name=run_name,
            config={**cfg, "fold_id": fold_id, "test_detector": fold["test_detector"]},
            tags=cfg["wandb"].get("tags", []),
            resume="allow",
        )
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")
        # No step-less wandb.log here: it would take the step the first resumed epoch
        # logs to, and W&B drops that epoch. The backend is in the config already.

    if inference_only:
        print(f"  --inference-only: evaluating {ckpt_path}; no training.")
    else:
        optimizer = build_optimizer(model, cfg["training"])
        criterion = nn.CrossEntropyLoss()

        best_f1 = -1.0
        epochs_no_improve = 0
        start_epoch = 1

        if _ckpt is not None:
            model.load_state_dict(_ckpt["model_state_dict"])
            if "optimizer_state_dict" in _ckpt:
                _n_saved = len(_ckpt["optimizer_state_dict"]["param_groups"])
                if _n_saved != len(optimizer.param_groups):
                    raise RuntimeError(
                        f"cannot resume {restore_path}: it was saved with {_n_saved} optimizer "
                        f"param group(s) but this config builds {len(optimizer.param_groups)} "
                        "(layer_decay / wd_skip_norm_bias change the grouping). Resume with the "
                        "recipe the run started with, or start a new run."
                    )
                optimizer.load_state_dict(_ckpt["optimizer_state_dict"])
            else:
                print(
                    "  Warning: checkpoint has no optimizer state — starting with fresh optimizer."
                )
            if restore_path == last_path:
                best_f1 = -1.0 if np.isnan(_ckpt["best_f1"]) else _ckpt["best_f1"]
                epochs_no_improve = _ckpt["epochs_no_improve"]
                start_epoch = _ckpt["epoch"] + 1
            else:
                # best.pt is the best model, saved when it improved.
                _saved_f1 = _ckpt.get("val_f1", -1.0)
                best_f1 = -1.0 if np.isnan(_saved_f1) else _saved_f1
                epochs_no_improve = _ckpt.get("epochs_no_improve", 0)
                start_epoch = _ckpt.get("epoch", 0) + 1
                if last_path.exists():
                    # Killed between best.pt and last.pt: the epoch never reached its
                    # W&B log. Its val F1 is all best.pt holds; W&B is at epoch - 1.
                    wandb.log(
                        {"epoch": _ckpt["epoch"], "val/f1": _saved_f1},
                        step=_ckpt["epoch"],
                    )
                    print(
                        f"  Epoch {_ckpt['epoch']} logged to W&B from best.pt (val F1 "
                        "only; its train and other val metrics were not saved)."
                    )
            # From the counter and the current patience, not the saved flag: a resume
            # with a larger patience continues an early-stopped run.
            early_stopped = epochs_no_improve >= patience
            print(
                f"  Resuming training from epoch {start_epoch} ({restore_path.name}; "
                f"best val F1 so far: {best_f1:.4f})"
            )
            if early_stopped:
                print(
                    f"  The run early-stopped: {epochs_no_improve} epoch(s) without "
                    f"improvement by epoch {start_epoch - 1} (patience {patience}). "
                    "Nothing left to train — proceeding to evaluation."
                )
            if start_epoch > epochs:
                print(
                    f"  Warning: checkpoint epoch {start_epoch - 1} >= config epochs {epochs}. "
                    "Nothing left to train — proceeding to evaluation."
                )
            del _ckpt  # restored; do not hold a second copy through training

        last_epoch = start_epoch - 1
        for epoch in range(start_epoch, 1 if early_stopped else epochs + 1):
            train_dl.dataset.set_epoch(epoch)
            apply_lr_schedule(optimizer, epoch, epochs, cfg["training"])
            train_m = train_one_epoch(model, train_dl, optimizer, criterion, device)
            val_m = run_patch_agg(
                model,
                session_map,
                val_ids,
                label_key=label_key,
                patch_stride=patch_stride,
                min_hit_patches=min_hit_patches,
                device=device,
                aggregation=aggregation,
                frame_cache=frame_cache,
                return_breakdown=log_val_breakdown,
            )

            last_epoch = epoch
            print(
                f"  Epoch {epoch:3d}/{epochs}  "
                f"train_loss={train_m['loss']:.4f}  "
                f"val_AP={val_m['ap']:.4f}  val_F1={val_m['f1']:.4f}"
            )
            # Breakdown metrics beyond the base ones; NaN (an empty class) is not a measurement.
            val_extra = {
                k: v
                for k, v in val_m.items()
                if k not in _BASE_VAL_KEYS and not np.isnan(v)
            }
            # Checkpoints first, W&B log last: a kill in between leaves W&B behind the
            # restorable state, never ahead of it (a resume keeps the W&B id).
            # Order: epoch<N>.pt, best.pt, last.pt. A resume may start after best.pt's
            # epoch, so the snapshot goes first.
            if epoch in save_epochs:
                atomic_torch_save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "val_f1": val_m["f1"],
                        "backbone": backbone,
                        "num_classes": cfg["model"]["num_classes"],
                    },
                    ckpt_path.parent / f"epoch{epoch}.pt",
                )
            if not np.isnan(val_m["f1"]) and val_m["f1"] > best_f1:
                best_f1 = val_m["f1"]
                epochs_no_improve = 0
                atomic_torch_save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "val_f1": best_f1,
                        "epochs_no_improve": 0,
                        "inference_threshold": val_m["threshold"],
                        "backbone": backbone,
                        "num_classes": cfg["model"]["num_classes"],
                    },
                    ckpt_path,
                )
                print(f"    → checkpoint saved (val F1={best_f1:.4f})")
            else:
                epochs_no_improve += 1
                early_stopped = epochs_no_improve >= patience
            # last.pt goes last: a resume starts after its epoch, so anything that
            # epoch writes must already be on disk.
            atomic_torch_save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_f1": best_f1,
                    "epochs_no_improve": epochs_no_improve,
                    "early_stopped": early_stopped,
                    "backbone": backbone,
                    "num_classes": cfg["model"]["num_classes"],
                },
                last_path,
            )

            wandb.log(
                {
                    "epoch": epoch,
                    "train/loss": train_m["loss"],
                    "train/realized_hit_frac": train_m["hit_frac"],
                    "val/ap": val_m["ap"],
                    "val/auc": val_m["auc_roc"],
                    "val/f1": val_m["f1"],
                    "hitfinder/n_peaks_mean": float("nan"),
                    **{f"val/{k}": v for k, v in val_extra.items()},
                },
                step=epoch,
            )
            if log_val_breakdown:
                print(
                    "    val breakdown: "
                    + "  ".join(f"{k}={v:.4f}" for k, v in val_extra.items())
                )
            if early_stopped:
                print(
                    f"  Early stopping at epoch {epoch} (no improvement for {patience} epochs)"
                )
                break

        if not ckpt_path.exists():
            print(
                "  No val-F1 improvement recorded — saving final epoch as checkpoint."
            )
            atomic_torch_save(
                {
                    "epoch": epochs,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1": float("nan"),
                    "epochs_no_improve": patience,
                    "inference_threshold": float("nan"),
                    "backbone": backbone,
                    "num_classes": cfg["model"]["num_classes"],
                },
                ckpt_path,
            )

    # Evaluate best checkpoint on in-domain and cross-detector test sets.
    # weights_only=False: checkpoints contain optimizer_state_dict; all values are
    # tensors/primitives and we own the files. On the CPU, so the optimizer state is
    # not held on the GPU through evaluation; load_state_dict moves the weights.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Skip backbone/num_classes sanity check when caller provides a custom model_builder
    # (ViT fine-tune checkpoints use a different schema).
    if model_builder is None:
        ckpt_backbone = ckpt.get("backbone")
        ckpt_num_classes = ckpt.get("num_classes")
        if ckpt_backbone is not None and ckpt_backbone != backbone:
            raise RuntimeError(
                f"Checkpoint backbone={ckpt_backbone!r} does not match config backbone={backbone!r}. "
                "Delete the checkpoint or update the config."
            )
        if (
            ckpt_num_classes is not None
            and ckpt_num_classes != cfg["model"]["num_classes"]
        ):
            raise RuntimeError(
                f"Checkpoint num_classes={ckpt_num_classes} does not match config "
                f"num_classes={cfg['model']['num_classes']}. Delete the checkpoint or update the config."
            )

    model.load_state_dict(ckpt["model_state_dict"])

    training_check = None
    if inference_only:
        training_check = assess_training(
            configured_epochs=epochs,
            checkpoint_epoch=ckpt.get("epoch"),
            history=fetch_wandb_history(
                cfg["wandb"]["project"], cfg["wandb"].get("entity"), wandb_id
            ),
        )
        for warning in training_check["warnings"]:
            print(f"  [inference] WARNING: {warning}")

    _saved_thresh = ckpt.get("inference_threshold", float("nan"))
    inference_threshold: float = _saved_thresh if not np.isnan(_saved_thresh) else 0.5
    print(
        f"  Inference threshold: {inference_threshold:.4f} (option {'1 — val-set' if not np.isnan(_saved_thresh) else '2 — fixed 0.5'})"
    )

    in_domain_m = run_patch_agg(
        model,
        session_map,
        in_domain_ids,
        label_key=label_key,
        patch_stride=patch_stride,
        min_hit_patches=min_hit_patches,
        device=device,
        aggregation=aggregation,
        frame_cache=frame_cache,
        return_test_metrics=True,
    )
    cross_m = run_patch_agg(
        model,
        session_map,
        cross_ids,
        label_key=label_key,
        patch_stride=patch_stride,
        min_hit_patches=min_hit_patches,
        device=device,
        aggregation=aggregation,
        frame_cache=frame_cache,
        return_test_metrics=True,
    )
    in_domain_scores = in_domain_m.pop("scores")
    cross_scores = cross_m.pop("scores")

    print(
        f"  In-domain test:    AP={in_domain_m['ap']:.4f}  AUC={in_domain_m['auc_roc']:.4f}  F1={in_domain_m['f1']:.4f}"
    )
    print(
        f"  Cross-detector:    AP={cross_m['ap']:.4f}  AUC={cross_m['auc_roc']:.4f}  F1={cross_m['f1']:.4f}"
    )
    recall = " / ".join(
        f"{cross_m[f'recall_at_fpr_{t}']:.4f}" for t in RECALL_FPR_TARGETS
    )
    print(f"  Recall @ FPR {' / '.join(RECALL_FPR_TARGETS)} (cross): {recall}")

    if not inference_only:
        wandb.log(
            {
                "in_domain/ap": in_domain_m["ap"],
                "in_domain/auc": in_domain_m["auc_roc"],
                "in_domain/f1": in_domain_m["f1"],
                "cross/ap": cross_m["ap"],
                "cross/auc": cross_m["auc_roc"],
                "cross/f1": cross_m["f1"],
                **{f"in_domain/{k}": in_domain_m[k] for k in RECALL_FPR_KEYS},
                **{f"cross/{k}": cross_m[k] for k in RECALL_FPR_KEYS},
                **{f"in_domain/{k}": in_domain_m[k] for k in TIEAWARE_KEYS},
                **{f"cross/{k}": cross_m[k] for k in TIEAWARE_KEYS},
                "inference_threshold": inference_threshold,
            }
        )
        wandb.finish()

    result: dict = {
        "fold_id": fold_id,
        "test_detector": fold["test_detector"],
        "inference_threshold": inference_threshold,
        "cross": {k: cross_m[k] for k in SPLIT_RESULT_KEYS},
        "in_domain": {k: in_domain_m[k] for k in SPLIT_RESULT_KEYS},
    }
    result.update(extra_results or {})
    if inference_only:
        results_path = inference_result_path(ckpt_dir)
        # Always recorded, so a results.json completed by an inference pass is
        # distinguishable from one written by a finished training run.
        result["inference"] = inference_block(
            aggregation=aggregation,
            patch_stride=patch_stride,
            min_hit_patches=min_hit_patches,
            checkpoint=ckpt,
            training_check=training_check,
        )
    else:
        results_path = ckpt_dir / RESULTS_NAME
        result["training"] = training_block(
            configured_epochs=epochs,
            last_epoch=last_epoch,
            best_epoch=ckpt.get("epoch"),
            early_stopped=early_stopped,
        )
    # Scores before results: the results file marks the evaluation complete. Both
    # carry the same evaluation_id, which pairs them even after a copy resets times.
    result["evaluation_id"] = uuid.uuid4().hex
    scores_path = scores_path_for(results_path)
    write_scores(
        scores_path,
        {"cross": cross_scores, "in_domain": in_domain_scores},
        aggregation=aggregation,
        evaluation_id=result["evaluation_id"],
    )
    print(f"  Per-frame scores → {scores_path}")
    text = json.dumps(result, indent=2)
    atomic_write(results_path, lambda f: f.write(text.encode()))
    print(f"  Results saved → {results_path}")

    if inference_only:
        _write_inference_summary(
            cfg,
            run_name,
            summary_updates(in_domain_m, cross_m, inference_threshold),
            wandb_id=wandb_id,
        )

    return {
        "test_detector": fold["test_detector"],
        "ap": cross_m["ap"],
        "in_domain_ap": in_domain_m["ap"],
        "auc_roc": cross_m["auc_roc"],
        "f1": cross_m["f1"],
    }
