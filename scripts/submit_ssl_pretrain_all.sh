#!/bin/bash
# submit_ssl_pretrain_all.sh — Orchestrate MAE SSL pretraining across LODO folds.
#
# Submits one sync job, which brings the persistent NVMe copy of the frame cache
# on scg020 up to date (seconds when nothing changed), then every fold's
# pretraining job at once, each waiting for the sync only. If the sync fails the
# jobs still run, reading the cache from NFS with a warning.
#
# Job chain (SLURM dependencies):
#   sync → pretrain(N) for every fold, in parallel
#
# Run naming convention (--run-name-prefix, REQUIRED): mae-<backbone>-v<N>
# e.g. mae-vits16-v2. See src/training/train_ssl_pretrain.py's module docstring
# for the full rationale. Before submitting each fold, this script checks
# checkpoints/<prefix>-fold<N>-seed<S>/last.pt for every requested fold; where one
# already exists it prompts interactively — type "resume" or "override" — since
# this script runs directly in your terminal (unlike the SLURM batch jobs it
# submits, which have no tty and cannot prompt). All questions are asked first,
# before anything is submitted, so Ctrl-C or EOF at a prompt queues nothing.
#
# Usage:
#   bash scripts/submit_ssl_pretrain_all.sh --run-name-prefix <prefix> [OPTIONS]
#
# Options:
#   --run-name-prefix <prefix>   Required. mae-<backbone>-v<N>, e.g. mae-vits16-v2.
#   --folds <1 2 3 4>            Space-separated fold IDs to run (default: 1 2 3 4).
#   --epochs <N>                 Optional epoch count override, passed to every fold.
#   --seed <S>                   Pretraining seed for every fold (default: the config's, 42).
#                                Names the runs <prefix>-fold<N>-seed<S>, and the checkpoint
#                                prompt below looks at that seed's directory.
#   -h, --help                   Show this help message and exit.
#
# Examples:
#   bash scripts/submit_ssl_pretrain_all.sh --run-name-prefix mae-vits16-v2
#   bash scripts/submit_ssl_pretrain_all.sh --run-name-prefix mae-vits16-v2 --seed 43
#   bash scripts/submit_ssl_pretrain_all.sh --run-name-prefix mae-vits16-v2 --folds 3 4
#   bash scripts/submit_ssl_pretrain_all.sh --run-name-prefix mae-vits16-v2 --epochs 100
#
# See also:
#   scripts/submit_ssl_pretrain.sh    single-fold submission (reads CACHE_NVME/RESUME_FLAG env vars)
#   scripts/sync_frame_cache.sh       NVMe cache sync job (called automatically)

set -euo pipefail

usage() {
    sed -n '2,/^set -/{ /^set -/d; s/^# \{0,1\}//; p }' "$0"
}

FOLDS=(1 2 3 4)
EPOCHS=""
RUN_NAME_PREFIX=""
SEED_OVERRIDE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --run-name-prefix) shift; RUN_NAME_PREFIX="${1:?--run-name-prefix requires a value}"; shift ;;
        --folds) shift; FOLDS=(); while [[ $# -gt 0 && "$1" =~ ^[1-4]$ ]]; do FOLDS+=("$1"); shift; done ;;
        --epochs) shift; EPOCHS="${1:?--epochs requires a value}"; shift ;;
        --seed) shift; SEED_OVERRIDE="${1:?--seed requires a value}"; shift ;;
        *) echo "Error: unknown option '$1'" >&2; echo "Run '$0 --help' for usage." >&2; exit 1 ;;
    esac
done

if [ -z "${RUN_NAME_PREFIX}" ]; then
    echo "Error: --run-name-prefix is required, e.g. mae-vits16-v2" >&2
    echo "Run '$0 --help' for usage." >&2
    exit 1
fi

# Same pattern as SSL_PRETRAIN_PREFIX_RE in src/training/run_naming.py — checked
# here too so a typo fails now, not hours later when the batch job starts.
if [[ ! "${RUN_NAME_PREFIX}" =~ ^mae-[a-z0-9]+-v[0-9]+$ ]]; then
    echo "Error: invalid --run-name-prefix '${RUN_NAME_PREFIX}' — expected mae-<backbone>-v<N>, e.g. mae-vits16-v2" >&2
    exit 1
fi

if [ "${#FOLDS[@]}" -eq 0 ]; then
    echo "Error: no valid fold IDs provided." >&2; exit 1
fi

for fold in "${FOLDS[@]}"; do
    if [[ ! "${fold}" =~ ^[1-4]$ ]]; then
        echo "Error: invalid fold_id '${fold}' — must be 1–4." >&2; exit 1
    fi
done

# TRAIN_SEED belongs to the single-fold script. sbatch --export=ALL would hand it to every fold
# job below, while the prompt here only looks at one seed's checkpoints: use --seed instead.
if [[ -v TRAIN_SEED ]]; then
    echo "Error: TRAIN_SEED is set (${TRAIN_SEED:-empty}); this orchestrator takes --seed instead. Unset it." >&2
    exit 1
fi

if [[ -n "${SEED_OVERRIDE}" ]]; then
    # Same range as apply_seed_override (numpy seeds are < 2**32); the length guard keeps bash
    # arithmetic from overflowing on absurd input.
    [[ "${SEED_OVERRIDE}" =~ ^[0-9]{1,10}$ ]] && (( 10#${SEED_OVERRIDE} < 4294967296 )) || { echo "Error: --seed must be an integer in [0, 4294967296), got '${SEED_OVERRIDE}'." >&2; exit 1; }
fi

CONFIG="configs/ssl/mae_pretrain.yaml"
# seed lives in base.yaml and may be overridden in the model config (load_config()
# deep-merges base.yaml with model values winning) — check the model file first.
# Only a top-level `seed:` counts (python reads cfg["seed"]); nested keys are ignored.
SEED="$({ grep -hE '^seed:' "${CONFIG}" configs/base.yaml 2>/dev/null || true; } | head -1 | awk '{print $2}')" || SEED=""
if [[ ! "${SEED}" =~ ^[0-9]+$ ]]; then
    echo "Error: could not read a top-level integer 'seed:' from ${CONFIG} or configs/base.yaml." >&2
    echo "Run this script from the repository root." >&2
    exit 1
fi

# --seed wins over the config. 10# drops leading zeros, so the directory name matches the int
# python prints in the run name.
EXPORT_SEED=""
if [[ -n "${SEED_OVERRIDE}" ]]; then
    SEED=$(( 10#${SEED_OVERRIDE} ))
    EXPORT_SEED=",TRAIN_SEED=${SEED}"
fi

mkdir -p logs

# Pass 1: resolve every resume/override answer before submitting anything.
# Interactive prompt — only possible here (a terminal); the SLURM batch job this
# submits has no tty and cannot prompt.
declare -A RESUME_FLAGS
for fold in "${FOLDS[@]}"; do
    CKPT_PATH="checkpoints/${RUN_NAME_PREFIX}-fold${fold}-seed${SEED}/last.pt"
    RESUME_FLAGS[${fold}]="--resume-training"
    if [[ -f "${CKPT_PATH}" ]]; then
        echo "Checkpoint already exists for fold ${fold}: ${CKPT_PATH}"
        while true; do
            if ! read -r -p "Type 'resume' to continue training, or 'override' to discard the checkpoint and restart under a new W&B run (the old run is kept, tagged overridden): " choice; then
                echo "No answer read — nothing submitted." >&2
                exit 1
            fi
            case "${choice}" in
                resume) RESUME_FLAGS[${fold}]="--resume-training"; break ;;
                override) RESUME_FLAGS[${fold}]="--override-training"; break ;;
                *) echo "Please type exactly 'resume' or 'override'." ;;
            esac
        done
    fi
done

# Pass 2: submit.
SYNC_JID=$(sbatch --parsable --export=ALL,CONFIG="${CONFIG}" scripts/sync_frame_cache.sh)
echo "Cache sync:      ${SYNC_JID}"

for fold in "${FOLDS[@]}"; do
    RESUME_FLAG="${RESUME_FLAGS[${fold}]}"

    JID=$(sbatch --parsable --dependency=afterany:"${SYNC_JID}" \
        --export=ALL,RESUME_FLAG="${RESUME_FLAG}${EXPORT_SEED}" \
        scripts/submit_ssl_pretrain.sh "${fold}" "${RUN_NAME_PREFIX}" "${EPOCHS}")
    echo "Pretrain fold ${fold}: ${JID} (after ${SYNC_JID}, seed ${SEED})"
done

echo ""
echo "Watch queue:  squeue -u \$USER"
