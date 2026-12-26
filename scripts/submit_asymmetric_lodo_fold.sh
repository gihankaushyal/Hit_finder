#!/bin/bash
# submit_asymmetric_lodo_fold.sh — SLURM job: ResNet18 LODO training for a single fold.
#
# Reads preprocessed frames from the on-disk frame cache (read→assemble→PF8→GCN,
# precomputed once — see configs/supervised/resnet18_asymmetric.yaml's cache:
# block). The copy on scg020's NVMe (cache.nvme_root, see
# scripts/sync_frame_cache.sh) is read when it is current; otherwise the job warns
# and reads from NFS.
#
# Run naming convention (--run-name-prefix, REQUIRED): <backbone>-asymmetric-v<N>
# e.g. resnet18-asymmetric-v2. See src/training/train_asymmetric.py's module
# docstring for the full rationale. If a checkpoint already exists for the
# resolved run name (checkpoints/<prefix>-fold<N>-seed<S>/best.pt),
# train_asymmetric.py exits with a collision error unless RESUME_FLAG below
# resolves to --resume-training or --override-training. This script runs
# non-interactively on the compute node (no tty) — the interactive "resume or
# override?" prompt lives in submit_asymmetric_lodo_all.sh, which runs directly
# in the user's terminal *before* calling sbatch, and passes its answer down
# via the RESUME_FLAG environment variable (--export=ALL,RESUME_FLAG=...).
#
# Usage:
#   sbatch scripts/submit_asymmetric_lodo_fold.sh <fold_id> <run_name_prefix>
#   bash   scripts/submit_asymmetric_lodo_fold.sh --help
#
# Arguments:
#   fold_id           LODO fold to train (1–4). Determines which detector is held out.
#   run_name_prefix   Required. <backbone>-asymmetric-v<N>, e.g. resnet18-asymmetric-v2.
#
# Options:
#   -h, --help   Show this help message and exit.
#
# Examples:
#   sbatch scripts/submit_asymmetric_lodo_fold.sh 3 resnet18-asymmetric-v2
#
# Environment variables (RESUME_FLAG is set automatically by submit_asymmetric_lodo_all.sh):
#   TRAIN_CONFIG  (direct sbatch only; submit_asymmetric_lodo_all.sh always checks the baseline run)
#                 Training config (default configs/supervised/resnet18_asymmetric.yaml), e.g.
#                 configs/supervised/resnet18_asymmetric_jitter.yaml (writes ...-seed<S>-jitter).
#   TRAIN_SEED    Training seed (default: the config's seed, 42). Names the run ...-seed<S>[suffix].
#                 Single-fold scripts only: the *_all.sh orchestrators do not forward it.
#   CACHE_NVME    Local frame-cache copy to read instead of the config's
#                 cache.nvme_root. Kept up to date by scripts/sync_frame_cache.sh.
#   RESUME_FLAG   --resume-training (default), --override-training or
#                 --inference-only (evaluate the existing best.pt without
#                 training), resolved by the orchestrator's interactive prompt.
#                 A requeued job keeps its SLURM_JOB_ID, and the training entry point
#                 applies --override-training only once per job id (override_applied.json),
#                 so a requeue never deletes its own progress.
#
# See also:
#   scripts/submit_asymmetric_lodo_all.sh   multi-fold submission after an NVMe cache sync
#   scripts/sync_frame_cache.sh             NVMe cache sync job
#   configs/supervised/resnet18_asymmetric.yaml   training hyperparameters
#   src/training/train_asymmetric.py        training entry point
#SBATCH --job-name=sfx-lodo-fold
#SBATCH -p general
#SBATCH -q grp_cxfel
#SBATCH --gres=gpu:h100:1
#SBATCH --nodelist=scg020
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/lodo-cached-fold-%j.out
#SBATCH --error=logs/lodo-cached-fold-%j.err

set -euo pipefail

usage() {
    sed -n '2,/^#SBATCH/{ /^#SBATCH/d; s/^# \{0,1\}//; p }' "$0"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

FOLD="${1:?fold id required (1-4)}"
RUN_NAME_PREFIX="${2:?run_name_prefix required, e.g. resnet18-asymmetric-v2}"
RESUME_FLAG="${RESUME_FLAG:---resume-training}"
SEED_ARGS=()
if [[ -n "${TRAIN_SEED:-}" ]]; then
    # Same range as apply_seed_override (numpy seeds are < 2**32); the length guard keeps bash
    # arithmetic from overflowing on absurd input.
    [[ "${TRAIN_SEED}" =~ ^[0-9]{1,10}$ ]] && (( 10#${TRAIN_SEED} < 4294967296 )) || { echo "Error: TRAIN_SEED must be an integer in [0, 4294967296), got '${TRAIN_SEED}'." >&2; exit 1; }
    SEED_ARGS=(--seed "${TRAIN_SEED}")
fi

NVME_ARGS=()
if [[ -n "${CACHE_NVME:-}" ]]; then
    NVME_ARGS=(--cache-nvme "${CACHE_NVME}")
fi

module load mamba/latest
source activate sfx-hitfinder
source .secrets/wandb.env
mkdir -p logs

python -u -m src.training.train_asymmetric \
    --config "${TRAIN_CONFIG:-configs/supervised/resnet18_asymmetric.yaml}" \
    --run-name-prefix "${RUN_NAME_PREFIX}" \
    --folds "${FOLD}" \
    "${NVME_ARGS[@]}" \
    "${RESUME_FLAG}" \
    "${SEED_ARGS[@]}" \
    --tags supervised,resnet18,asymmetric-pipeline,lodo-cached
