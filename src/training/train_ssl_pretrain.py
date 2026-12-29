"""MAE pretraining loop — Track 2, strict LODO (one run per fold).

Run naming convention (--run-name-prefix, REQUIRED, no default):

    mae-<backbone>-v<N>          e.g. mae-vits16-v2

    <N> is the pipeline generation, as defined in src/training/run_naming.py.
    The prefix becomes the wandb run id/name (mae-vits16-v2-fold{N}-seed{S})
    and the checkpoint directory (checkpoints/mae-vits16-v2-fold{N}-seed{S}/).
    If last.pt already exists under the resolved name, the script exits and
    asks for --resume-training (continue) or --override-training (discard
    last.pt and the epoch*.pt snapshots, then restart; the old W&B run is kept and
    tagged 'overridden', the restart logs to <run_name>-o<N>).

--seed S overrides the config's seed (default 42) and names the run ...-seed<S>, so
repeats at other seeds get their own checkpoint directory and W&B run.

Usage:
    python -m src.training.train_ssl_pretrain --config configs/ssl/mae_pretrain.yaml \
        --fold 1 --run-name-prefix mae-vits16-v2 [--seed 43]
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import numpy as np
import torch
import wandb

from src.data.dataloader import ssl_crop_loader
from src.data.frame_cache import FrameCache, frame_cache_from_cfg, verify_cache_or_raise
from src.hitfinders import get_hitfinder
from src.models.ssl import MASKING_PEAK_AWARE, build_mae_model
from src.training.checkpoint_io import TMP_GLOB, atomic_torch_save
from src.training.lodo import build_sessions
from src.training.run_naming import (
    SSL_PRETRAIN_CONVENTION,
    SSL_PRETRAIN_EXAMPLE,
    SSL_PRETRAIN_PREFIX_RE,
    check_checkpoint_collisions,
    effective_resume,
    fold_run_name,
    validate_run_name_prefix,
)
from src.training.train_supervised import _set_seeds
from src.training.wandb_identity import override_hook_from_cfg, wandb_id_for_training
from src.utils.config import apply_seed_override, load_config, seed_arg

CHECKPOINT_DIR_DEFAULT = "checkpoints"
PRETRAIN_CHECKPOINT_NAME = "last.pt"
EPOCH_SNAPSHOT_GLOB = "epoch*.pt"


def prepare_pretrain_run(
    run_name_prefix: str,
    fold_id: int,
    cfg: dict,
    resume_training: bool = False,
    override_training: bool = False,
    dry_run: bool = False,
    continued: set[str] | None = None,
) -> str:
    """Validate the prefix, apply the checkpoint gate and return the run name.

    `continued`, when given, is updated in place with the run names whose override
    this launch already applied (resume them via `effective_resume`).

    With `dry_run` the gate only checks (exits on an unresolved collision) and
    deletes nothing; call again without it right before training.
    """
    validate_run_name_prefix(
        run_name_prefix,
        SSL_PRETRAIN_PREFIX_RE,
        SSL_PRETRAIN_CONVENTION,
        SSL_PRETRAIN_EXAMPLE,
    )
    run_name = fold_run_name(run_name_prefix, fold_id, cfg["seed"])
    result = check_checkpoint_collisions(
        {fold_id: run_name},
        PRETRAIN_CHECKPOINT_NAME,
        resume_training,
        override_training,
        extra_delete=(EPOCH_SNAPSHOT_GLOB, TMP_GLOB),  # TMP_GLOB: a kill mid-save
        checkpoint_root=cfg.get("checkpoint_dir", CHECKPOINT_DIR_DEFAULT),
        dry_run=dry_run,
        on_override=override_hook_from_cfg(cfg),
    )
    if continued is not None:
        continued |= result
    return run_name


def _cosine_lr(base_lr: float, epoch: int, warmup: int, total: int) -> float:
    if epoch < warmup:
        return base_lr * (epoch + 1) / max(warmup, 1)
    t = (epoch - warmup) / max(total - warmup, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * t))


def run_pretrain(
    cfg: dict,
    session_map: dict[str, Path],
    session_ids: list[str],
    run_name: str,
    device: str,
    resume: bool = False,
    frame_cache: "FrameCache | None" = None,
) -> dict:
    verify_cache_or_raise(frame_cache, cfg)

    _set_seeds(cfg["seed"])
    ssl_cfg = cfg["ssl"]
    tr = cfg["training"]
    masking = ssl_cfg.get("masking", "random")
    hitfinder = get_hitfinder(cfg) if masking == MASKING_PEAK_AWARE else None

    dl = ssl_crop_loader(
        session_map=session_map,
        session_ids=session_ids,
        batch_size=tr["batch_size"],
        num_workers=tr.get("num_workers", 8),
        shuffle=True,
        seed=cfg["seed"],
        crops_per_frame=ssl_cfg.get("crops_per_frame", 1),
        hitfinder=hitfinder,
        min_valid_frac=ssl_cfg.get("min_valid_frac", 0.5),
        frame_cache=frame_cache,
    )
    model = build_mae_model(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=tr["learning_rate"], weight_decay=tr["weight_decay"]
    )
    ckpt_dir = Path(cfg.get("checkpoint_dir", CHECKPOINT_DIR_DEFAULT)) / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_dir / PRETRAIN_CHECKPOINT_NAME

    start_epoch = 1
    restored_epoch: int | None = None
    if resume and last_path.exists():
        # On the CPU: load_state_dict copies to the model's device, and a GPU-mapped
        # load would hold a second copy there.
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model_state_dict"])
        opt.load_state_dict(state["optimizer_state_dict"])
        start_epoch = state["epoch"] + 1
        restored_epoch = state["epoch"]

    wandb_id = wandb_id_for_training(
        ckpt_dir,
        run_name,
        cfg["wandb"].get("project"),
        cfg["wandb"].get("entity"),
        restored_epoch=restored_epoch,
    )
    wandb.init(
        project=cfg["wandb"]["project"],
        entity=cfg["wandb"].get("entity"),
        id=wandb_id,
        name=run_name,
        config=cfg,
        tags=cfg["wandb"].get("tags", []),
        resume="allow",
    )
    wandb.define_metric("epoch")
    wandb.define_metric("pretrain/loss", step_metric="epoch")
    wandb.define_metric("pretrain/lr", step_metric="epoch")

    epochs = tr["epochs"]
    final_loss = float("nan")
    epochs_run = 0
    for epoch in range(start_epoch, epochs + 1):
        dl.dataset.set_epoch(epoch)
        lr = _cosine_lr(
            tr["learning_rate"], epoch - 1, tr.get("warmup_epochs", 0), epochs
        )
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        losses = []
        for batch in dl:
            if batch is None:
                continue
            crops, peak_patches, valid_masks = batch
            crops = crops.to(device)
            # Only transfer peak_patches when the masking mode actually uses them
            peak_patches_dev = (
                peak_patches.to(device) if masking == MASKING_PEAK_AWARE else None
            )
            loss, _, _ = model(
                crops,
                mask_ratio=ssl_cfg.get("mask_ratio", 0.6),
                masking=masking,
                peak_patches=peak_patches_dev,
                peak_mask_frac=ssl_cfg.get("peak_mask_frac", 1.0),
                valid_mask=valid_masks.to(device),
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tr.get("grad_clip", 1.0))
            opt.step()
            losses.append(loss.item())
        if not losses:
            # Every batch in this epoch collated to None (e.g. all crops
            # failed min_valid_frac). Skip the checkpoint write rather than
            # persisting a NaN-loss state — resume will simply retry this
            # epoch next time.
            warnings.warn(
                f"[ssl-pretrain] epoch {epoch}: all batches were empty after "
                "collate; skipping checkpoint save for this epoch.",
                stacklevel=2,
            )
            continue
        final_loss = float(np.mean(losses))
        epochs_run += 1
        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "loss": final_loss,
            "backbone": cfg.get("model", {}).get("backbone", "mae_vit_small_patch16"),
            "ssl": ssl_cfg,
            # detector_dirs snapshot lets resume validation detect data-source drift
            # (e.g. a different --stage-dir that wasn't copied from the same NFS source).
            "detector_dirs": dict(cfg.get("lodo", {}).get("detector_dirs", {})),
        }
        # Save first, log second: W&B never runs ahead of the restorable state. The
        # snapshot goes before last.pt: a resume starts after last.pt's epoch.
        if epoch % tr.get("checkpoint_every", 20) == 0:
            atomic_torch_save(ckpt_payload, ckpt_dir / f"epoch{epoch}.pt")
        atomic_torch_save(ckpt_payload, last_path)
        wandb.log(
            {"epoch": epoch, "pretrain/loss": final_loss, "pretrain/lr": lr}, step=epoch
        )
    wandb.finish()
    return {
        "epochs_run": epochs_run,
        "final_loss": final_loss,
        "checkpoint": str(last_path),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument(
        "--fold",
        type=int,
        required=True,
        help="LODO fold ID (1-4); the fold's test detector is EXCLUDED from pretraining",
    )
    p.add_argument("--device", default=None)
    p.add_argument(
        "--run-name-prefix",
        required=True,
        help=(
            "Required. Naming convention: mae-<backbone>-v<N> (e.g. mae-vits16-v2). "
            "Becomes the wandb run id/name and checkpoint directory. "
            "See module docstring for details."
        ),
    )
    resume_group = p.add_mutually_exclusive_group()
    resume_group.add_argument(
        "--resume-training",
        action="store_true",
        help=(
            "When last.pt exists for the resolved run name, continue from it "
            "instead of exiting. Has no effect when no checkpoint is present."
        ),
    )
    resume_group.add_argument(
        "--override-training",
        action="store_true",
        help=(
            "When last.pt exists for the resolved run name, discard it and the "
            "epoch*.pt snapshots and start from scratch under the same run name. The old W&B run is kept "
            "and tagged 'overridden'; the restart logs to '<run_name>-o<N>'."
        ),
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override training.epochs from config (e.g. 100 for a smoke run).",
    )
    p.add_argument(
        "--seed",
        type=seed_arg,
        default=None,
        help="Override the config's top-level seed (run name suffix -seed<S>; seeds initialisation, "
        "shuffling, masking and crop sampling). The session split does not depend on the seed.",
    )
    p.add_argument(
        "--stage-dir",
        default=None,
        metavar="DIR",
        help=(
            "Local directory containing pre-staged CXI subdirs "
            "(e.g. /tmp/sfx_stage_12345). Replaces the parent path of every "
            "lodo.detector_dirs entry so training reads from local NVMe "
            "instead of NFS."
        ),
    )
    p.add_argument(
        "--cache-root",
        default=None,
        help="Override cache.root — the permanent NFS frame cache directory.",
    )
    p.add_argument(
        "--cache-nvme",
        default=None,
        help="Override cache.nvme_root — the local NVMe frame cache tier, "
        "checked before cache.root.",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable the frame cache and recompute assembly/hitfinder/GCN live.",
    )
    args = p.parse_args()

    cfg = load_config(args.config)
    # Before the checkpoint gate: it names the run (and, with --override-training, the
    # directory it deletes) from cfg["seed"].
    apply_seed_override(cfg, args.seed)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    run_name = prepare_pretrain_run(
        args.run_name_prefix,
        args.fold,
        cfg,
        resume_training=args.resume_training,
        override_training=args.override_training,
        dry_run=True,  # fail fast; the real override happens just before training
    )
    if args.stage_dir is not None:
        from pathlib import Path as _Path

        stage = _Path(args.stage_dir)
        remapped = []
        for det, nfs_path in cfg["lodo"]["detector_dirs"].items():
            staged = stage / _Path(nfs_path).name
            if staged.is_dir():
                cfg["lodo"]["detector_dirs"][det] = str(staged)
                remapped.append(det)
        print(f"[stage] detector_dirs remapped to {args.stage_dir}: {remapped}")
    cache_cfg = cfg.setdefault("cache", {})
    if args.cache_root is not None:
        cache_cfg["root"] = args.cache_root
    if args.cache_nvme is not None:
        cache_cfg["nvme_root"] = args.cache_nvme
    if args.no_cache:
        cache_cfg["enabled"] = False
    frame_cache = frame_cache_from_cfg(cfg)
    print(
        f"[cache] {'roots: ' + ', '.join(str(r) for r in frame_cache.roots) if frame_cache else 'disabled — computing live'}"
    )
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    sessions, session_map = build_sessions(cfg["lodo"])

    from src.evaluation.benchmark import build_lodo_folds

    fold = next(f for f in build_lodo_folds() if f["fold_id"] == args.fold)
    held_out = fold["test_detector"]
    pretrain_ids = [s["session_id"] for s in sessions if s["detector"] != held_out]
    print(f"Fold {args.fold}: excluding {held_out}; {len(pretrain_ids)} sessions")
    # Everything that can fail before training has succeeded: only now discard
    # the previous attempt's checkpoints.
    continued: set[str] = set()
    prepare_pretrain_run(
        args.run_name_prefix,
        args.fold,
        cfg,
        resume_training=args.resume_training,
        override_training=args.override_training,
        continued=continued,
    )
    summary = run_pretrain(
        cfg,
        session_map,
        pretrain_ids,
        run_name,
        device,
        resume=effective_resume(args.resume_training, run_name, continued),
        frame_cache=frame_cache,
    )
    print(summary)


if __name__ == "__main__":
    main()
