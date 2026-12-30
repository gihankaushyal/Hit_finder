#!/bin/bash
# submit_ssl_pretrain.sh — SLURM job: MAE SSL pretraining for a single LODO fold.
#
# Reads preprocessed frames from the on-disk frame cache (read→assemble→PF8→GCN,
# precomputed once — see configs/ssl/mae_pretrain.yaml's cache: block). The copy
# on scg020's NVMe (cache.nvme_root, see scripts/sync_frame_cache.sh) is read when
# it is current; otherwise the job warns and reads from NFS.
#
# Run naming convention (run_name_prefix, REQUIRED): mae-<backbone>-v<N>
# e.g. mae-vits16-v2. See src/training/train_ssl_pretrain.py's module docstring.
# Checkpoints land in checkpoints/<prefix>-fold<N>-seed<S>/.
#
# Usage:
#   sbatch scripts/submit_ssl_pretrain.sh <fold_id> <run_name_prefix> [epochs]
#   bash   scripts/submit_ssl_pretrain.sh --help
#
# Arguments:
#   fold_id           LODO fold to train (1–4). Determines which detector is held out.
#   run_name_prefix   Required. mae-<backbone>-v<N>, e.g. mae-vits16-v2.
#   epochs            Optional epoch count override. Omit for the full 400-epoch run.
#
# Options:
#   -h, --help   Show this help message and exit.
#
# Examples:
#   sbatch scripts/submit_ssl_pretrain.sh 3 mae-vits16-v2          # full 400-epoch run, fold 3
#   sbatch scripts/submit_ssl_pretrain.sh 1 mae-vits16-v2 100      # smoke run, 100 epochs
#
# Environment variables (set automatically by submit_ssl_pretrain_all.sh):
#   CACHE_NVME    Local frame-cache copy to read instead of the config's
#                 cache.nvme_root. Kept up to date by scripts/sync_frame_cache.sh.
#   RESUME_FLAG   --resume-training (default) or --override-training. Decides what
#                 happens when last.pt already exists for the resolved run name.
#                 The default lets a job resubmitted after a timeout continue.
#                 A requeued job keeps its SLURM_JOB_ID, and the training entry point
#                 applies --override-training only once per job id (override_applied.json),
#                 so a requeue never deletes its own progress.
#   SFX_PYTHON_BIN Interpreter to run (default: the sfx-hitfinder conda env's python).
#   TRAIN_SEED    Pretraining seed (default: the config's seed, 42; set but empty is an error). Names the run
#                 ...-seed<S>, so it gets its own checkpoint directory and W&B run, e.g.
#                 sbatch --export=ALL,TRAIN_SEED=43 scripts/submit_ssl_pretrain.sh 1 mae-vits16-v2
#
# See also:
#   scripts/submit_ssl_pretrain_all.sh   multi-fold submission after an NVMe cache sync
#   scripts/sync_frame_cache.sh          NVMe cache sync job
#   configs/ssl/mae_pretrain.yaml        pretraining hyperparameters
#   src/training/train_ssl_pretrain.py   training entry point
#SBATCH --job-name=sfx-ssl-pretrain
#SBATCH -p general
#SBATCH -q grp_cxfel
#SBATCH --gres=gpu:h100:1
#SBATCH --nodelist=scg020
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH --time=96:00:00
#SBATCH --output=logs/ssl-pretrain-%j.out
#SBATCH --error=logs/ssl-pretrain-%j.err

set -euo pipefail

usage() {
    sed -n '2,/^#SBATCH/{ /^#SBATCH/d; s/^# \{0,1\}//; p }' "$0"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

FOLD="${1:?fold id required (1-4)}"
RUN_NAME_PREFIX="${2:?run_name_prefix required, e.g. mae-vits16-v2}"
EPOCHS="${3:-}"   # optional; omit for full 400-epoch run
RESUME_FLAG="${RESUME_FLAG:---resume-training}"
# Overridable so a test can put a stub interpreter here and read the argv this script builds.
SFX_PYTHON_BIN="${SFX_PYTHON_BIN:-/home/gketawal/.conda/envs/sfx-hitfinder/bin/python}"

SEED_ARGS=()
if [[ -v TRAIN_SEED ]]; then
    # A set-but-empty value (TRAIN_SEED=$UNSET_VAR) is refused, not read as "no seed": it would
    # quietly run seed 42.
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

EPOCHS_ARG=""
if [ -n "${EPOCHS}" ]; then
    EPOCHS_ARG="--epochs ${EPOCHS}"
fi

echo "python: ${SFX_PYTHON_BIN}"  # which interpreter ran, in the job log
"${SFX_PYTHON_BIN}" -u -m src.training.train_ssl_pretrain \
    --config configs/ssl/mae_pretrain.yaml \
    --fold "${FOLD}" \
    --run-name-prefix "${RUN_NAME_PREFIX}" \
    "${RESUME_FLAG}" \
    "${NVME_ARGS[@]}" \
    "${SEED_ARGS[@]}" \
    ${EPOCHS_ARG}
