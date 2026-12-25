#!/bin/bash
# submit_ssl_finetune.sh — SLURM job: MAE fine-tune or linear probe for one LODO fold.
#
# Loads the MAE pretrain checkpoint of the same fold and trains through the
# unchanged asymmetric pipeline, reading frames from the frame cache.
#
# Run naming convention (run_name_prefix, REQUIRED): <backbone>-mae-v<N>
# e.g. vits16-mae-v2. The training script expands it to
# <backbone>-mae-finetune-v<N> or, with --linear-probe, <backbone>-mae-probe-v<N>.
# See src/training/train_ssl_finetune.py's module docstring.
#
# The pretrain checkpoint is derived from pretrain_run_prefix:
#   checkpoints/<pretrain_run_prefix>-fold<N>-seed<S>/last.pt
#
# Usage:
#   sbatch scripts/submit_ssl_finetune.sh <fold_id> <run_name_prefix> <pretrain_run_prefix> [--linear-probe]
#   bash   scripts/submit_ssl_finetune.sh --help
#
# Arguments:
#   fold_id               LODO fold (1–4).
#   run_name_prefix       Required. <backbone>-mae-v<N>, e.g. vits16-mae-v2.
#   pretrain_run_prefix   Required. Prefix of the pretrain run to load, e.g. mae-vits16-v2.
#   --linear-probe        Optional. Freeze the encoder (linear probe).
#
# Examples:
#   sbatch scripts/submit_ssl_finetune.sh 1 vits16-mae-v2 mae-vits16-v2
#   sbatch scripts/submit_ssl_finetune.sh 1 vits16-mae-v2 mae-vits16-v2 --linear-probe
#
# Environment variables (set automatically by submit_ssl_finetune_all.sh):
#   TRAIN_CONFIG  Fine-tune config (default configs/ssl/mae_finetune.yaml), e.g.
#                 configs/ssl/mae_finetune_jitter.yaml. Configs that change the recipe or crop
#                 placement need a run suffix, passed as extra arguments, e.g.
#                   TRAIN_CONFIG=configs/ssl/mae_finetune_jitter.yaml \
#                     sbatch scripts/submit_ssl_finetune.sh 4 vits16-mae-v2 mae-vits16-v2 --run-suffix jitter
#   TRAIN_SEED    Fine-tune seed (default: the config's seed, 42). Names the run ...-seed<S>[suffix].
#                 Single-fold scripts only: the *_all.sh orchestrators do not forward it.
#                 The pretrain checkpoint is NOT re-seeded: it is always the config-seed one.
#   CACHE_NVME    Local frame-cache copy to read instead of the config's
#                 cache.nvme_root. Kept up to date by scripts/sync_frame_cache.sh.
#   RESUME_FLAG   --resume-training (default), --override-training or --inference-only.
#                 Decides what happens when best.pt already exists for the resolved
#                 run name. --inference-only evaluates it without training and needs
#                 neither the pretrain checkpoint nor the pretrain_run_prefix to exist.
#                 A requeued job keeps its SLURM_JOB_ID, and the training entry point
#                 applies --override-training only once per job id (override_applied.json),
#                 so a requeue never deletes its own progress.
#
# See also:
#   scripts/submit_ssl_finetune_all.sh   multi-fold submission after an NVMe cache sync
#   src/training/train_ssl_finetune.py   training entry point
#SBATCH --job-name=sfx-ssl-finetune
#SBATCH -p general
#SBATCH -q grp_cxfel
#SBATCH --gres=gpu:h100:1
#SBATCH --nodelist=scg020
#SBATCH -N 1
#SBATCH -c 32
#SBATCH --mem=128G
#SBATCH --time=96:00:00
#SBATCH --output=logs/ssl-finetune-%j.out
#SBATCH --error=logs/ssl-finetune-%j.err

set -euo pipefail

usage() {
    sed -n '2,/^#SBATCH/{ /^#SBATCH/d; s/^# \{0,1\}//; p }' "$0"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

FOLD="${1:?fold id required (1-4)}"
RUN_NAME_PREFIX="${2:?run_name_prefix required, e.g. vits16-mae-v2}"
PRETRAIN_RUN_PREFIX="${3:?pretrain_run_prefix required, e.g. mae-vits16-v2}"
shift 3
EXTRA=("$@")
RESUME_FLAG="${RESUME_FLAG:---resume-training}"

CONFIG="configs/ssl/mae_finetune.yaml"
CONFIG="${TRAIN_CONFIG:-${CONFIG}}"  # the seed lookup below follows the config actually used
# seed lives in base.yaml and may be overridden in the model config (load_config()
# deep-merges base.yaml with model values winning) — check the model file first.
# Only a top-level `seed:` counts (python reads cfg["seed"]); nested keys are ignored.
# This script reads only the fine-tune config; tests/test_submit_script_parity.py
# pins that its seed equals the pretrain config's, which names the pretrain checkpoint.
SEED="$({ grep -hE '^seed:' "${CONFIG}" configs/base.yaml 2>/dev/null || true; } | head -1 | awk '{print $2}')" || SEED=""
if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
    echo "Error: could not read a top-level integer 'seed:' from ${CONFIG} or configs/base.yaml." >&2
    echo "Run this script from the repository root." >&2
    exit 1
fi
PRETRAIN_CKPT="checkpoints/${PRETRAIN_RUN_PREFIX}-fold${FOLD}-seed${SEED}/last.pt"
PRETRAIN_ARGS=(--pretrain-checkpoint "${PRETRAIN_CKPT}")
if [[ "${RESUME_FLAG}" == "--inference-only" ]]; then
    # best.pt already holds every weight; the pretrain checkpoint may be archived.
    PRETRAIN_ARGS=()
elif [ ! -f "${PRETRAIN_CKPT}" ]; then
    echo "Error: pretrain checkpoint not found: ${PRETRAIN_CKPT}" >&2
    exit 1
fi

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

python -m src.training.train_ssl_finetune \
    --config "${CONFIG}" \
    --fold "${FOLD}" \
    --run-name-prefix "${RUN_NAME_PREFIX}" \
    "${PRETRAIN_ARGS[@]}" \
    "${NVME_ARGS[@]}" \
    "${RESUME_FLAG}" \
    "${SEED_ARGS[@]}" \
    "${EXTRA[@]}"
