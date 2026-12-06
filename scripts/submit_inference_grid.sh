#!/bin/bash
# submit_inference_grid.sh — re-score finished grid runs with --inference-only.
#
# Each job loads best.pt and re-evaluates the in-domain and cross-detector test sets. It writes
# results.inference.json and scores.inference.npz next to results.json (never touching
# results.json) and adds inference/* summary keys to the original W&B run. The new files carry
# the recall-at-fixed-FPR keys and the per-frame scores that scripts/recall_fpr_stability.py reads.
#
# Usage (from a terminal, any directory):
#   bash scripts/submit_inference_grid.sh pilot             # dry run: print the 2 pilot commands
#   bash scripts/submit_inference_grid.sh pilot --submit    # submit them
#   bash scripts/submit_inference_grid.sh all               # dry run: print every job still to do
#   bash scripts/submit_inference_grid.sh all --submit      # submit them (skips finished ones)
#   bash scripts/submit_inference_grid.sh --help
#
# Modes:
#   pilot   fold 3, seed 43: the ResNet18 baseline and the ViT fine-tune (the 2 runs that
#           logged AP 0.9322 / 0.8844 in the original results.json, so the numbers can be compared).
#   all     the full grid: 4 folds x 3 seeds x 8 arms = 96 runs. A run is skipped when its
#           results.inference.json is non-empty and newer than best.pt and its
#           scores.inference.npz is there (a finished re-score).
#
# Every selected run needs its best.pt and results.json: --submit submits nothing if any is
# missing (the dry run lists them and still prints the other commands).
#
# --submit refuses to run while jobs named sfx-infer-* of yours are still pending or running,
# so a batch cannot be submitted twice; resubmit after the queued jobs have finished. If sbatch
# fails part-way, the script stops and says how many jobs were submitted; they are in the manifest.
#
# Why sbatch runs under `env -i`: jobs submitted with --export=ALL inherit the submitting shell's
# environment. From a shell with the sfx-hitfinder environment already active (for example a
# Claude Code session), `source activate sfx-hitfinder` in the job then leaves the base python
# in place and the job dies on `import numpy` within seconds (jobs 2885794 and 2885795,
# 2026-12-01). Starting sbatch from a clean environment gives the job the same environment
# the original 96 jobs had. It also means that variables of your shell are not passed on
# (CACHE_NVME, WANDB_MODE, ...): the per-fold scripts' defaults apply, as in the original batch
# (CACHE_NVME=/tmp/sfx_frame_cache). To pass one on, add it to CLEAN_ENV below.
#
# Jobs read the live checkout: do not switch branches or pull while they are queued.

set -euo pipefail

MODE="${1:-}"
case "${MODE}" in
    -h|--help|"")
        sed -n '2,/^set -euo/{ /^set -euo/d; s/^# \{0,1\}//; p }' "$0"
        exit 0 ;;
    pilot|all) shift ;;
    *) echo "Error: first argument must be 'pilot' or 'all', got '${MODE}'." >&2; exit 1 ;;
esac
SUBMIT=0
if [[ "${1:-}" == "--submit" ]]; then SUBMIT=1; shift; fi
if [[ $# -gt 0 ]]; then echo "Error: unexpected argument '$1'." >&2; exit 1; fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO}"
SBATCH="$(command -v sbatch)" || { echo "Error: sbatch not found on PATH." >&2; exit 1; }
USER_NAME="${USER:-$(id -un)}"
HOME_DIR="${HOME:-$(cd ~ && pwd)}"
# What sbatch runs under (see "Why sbatch runs under env -i" above); the dry run prints it too.
CLEAN_ENV=(env -i HOME="${HOME_DIR}" USER="${USER_NAME}" LOGNAME="${USER_NAME}"
           PATH=/usr/local/bin:/usr/bin:/bin)

# Evaluation only, so far shorter than the training jobs' 24 h (ResNet18) and 96 h (ViT).
TIME_LIMIT=06:00:00

# arm | submit script | TRAIN_CONFIG | extra arguments | run folder (F = fold, S = seed)
# These match the sacct submit lines of the original grid jobs (run prefixes and --run-suffix
# included), so each job resolves to the checkpoint folder it is meant to re-score.
ARMS=(
    "r18|scripts/submit_asymmetric_lodo_fold.sh|configs/supervised/resnet18_asymmetric.yaml||resnet18-asymmetric-v2-foldF-seedS"
    "r18-jitter|scripts/submit_asymmetric_lodo_fold.sh|configs/supervised/resnet18_asymmetric_jitter.yaml||resnet18-asymmetric-v2-foldF-seedS-jitter"
    "ft|scripts/submit_ssl_finetune.sh|configs/ssl/mae_finetune.yaml||vits16-mae-finetune-v2-foldF-seedS"
    "ft-jitter|scripts/submit_ssl_finetune.sh|configs/ssl/mae_finetune_jitter.yaml|--run-suffix jitter|vits16-mae-finetune-v2-foldF-seedS-jitter"
    "ft-careful|scripts/submit_ssl_finetune.sh|configs/ssl/mae_finetune_careful.yaml|--run-suffix careful|vits16-mae-finetune-v2-foldF-seedS-careful"
    "ft-careful-jitter|scripts/submit_ssl_finetune.sh|configs/ssl/mae_finetune_careful_jitter.yaml|--run-suffix careful-jitter|vits16-mae-finetune-v2-foldF-seedS-careful-jitter"
    "probe|scripts/submit_ssl_finetune.sh|configs/ssl/mae_finetune.yaml|--linear-probe|vits16-mae-probe-v2-foldF-seedS"
    "probe-jitter|scripts/submit_ssl_finetune.sh|configs/ssl/mae_finetune_jitter.yaml|--linear-probe --run-suffix jitter|vits16-mae-probe-v2-foldF-seedS-jitter"
)

if [[ "${MODE}" == "pilot" ]]; then
    FOLDS=(3); SEEDS=(43); WANTED=" r18 ft "
else
    FOLDS=(1 2 3 4); SEEDS=(42 43 44); WANTED=""
fi

if (( SUBMIT )); then
    # Fail closed: without a working squeue the check cannot be made, so nothing is submitted.
    if ! command -v squeue >/dev/null 2>&1; then
        echo "Error: squeue not found, cannot check for queued sfx-infer-* jobs; not submitting." >&2
        exit 1
    fi
    if ! queue="$(squeue -u "${USER_NAME}" -h -o '%j')"; then
        echo "Error: squeue failed, cannot check for queued sfx-infer-* jobs; not submitting." >&2
        exit 1
    fi
    queued="$(printf '%s\n' "${queue}" | grep -c '^sfx-infer-' || true)"
    if (( queued > 0 )); then
        echo "Error: ${queued} job(s) named sfx-infer-* are still pending or running for ${USER_NAME};" \
             "wait for them (or scancel them) before submitting again." >&2
        exit 1
    fi
fi

# The run folder of one (pattern, fold, seed).
run_dir() { local d="${1/foldF/fold$2}"; echo "checkpoints/${d/seedS/seed$3}"; }

# Pass 1: every selected run needs its inputs. With --submit nothing is submitted otherwise.
RUNS=(); missing=0
for fold in "${FOLDS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        for spec in "${ARMS[@]}"; do
            IFS='|' read -r arm script cfg extra pattern <<<"${spec}"
            [[ -n "${WANTED}" && "${WANTED}" != *" ${arm} "* ]] && continue
            dir="$(run_dir "${pattern}" "${fold}" "${seed}")"
            if [[ ! -f "${dir}/best.pt" || ! -f "${dir}/results.json" ]]; then
                echo "MISSING best.pt or results.json: ${dir}" >&2; missing=$((missing + 1)); continue
            fi
            RUNS+=("${fold}|${seed}|${spec}")
        done
    done
done
if (( SUBMIT && missing > 0 )); then
    echo "Error: ${missing} run(s) have no best.pt or results.json (listed above); not submitting any job." >&2
    exit 1
fi

# A manifest of what was submitted, so the jobs can be matched to their run folders afterwards.
MANIFEST="logs/inference_grid_${MODE}_$(date +%Y%m%d-%H%M%S).txt"
if (( SUBMIT )); then mkdir -p logs; : > "${MANIFEST}"; fi

# Pass 2: skip the finished re-scores, then print (dry run) or submit one job per remaining run.
n=0; skipped=0; submitted=0
for entry in "${RUNS[@]+"${RUNS[@]}"}"; do
    IFS='|' read -r fold seed arm script cfg extra pattern <<<"${entry}"
    dir="$(run_dir "${pattern}" "${fold}" "${seed}")"
    inf="${dir}/results.inference.json"
    if [[ -s "${inf}" && -s "${dir}/scores.inference.npz" && "${inf}" -nt "${dir}/best.pt" ]]; then
        echo "skip (results.inference.json is newer than best.pt, scores.inference.npz is there): ${dir}"
        skipped=$((skipped + 1)); continue
    fi
    if [[ -e "${inf}" || -e "${dir}/scores.inference.npz" ]]; then
        echo "note: ${dir} has no finished re-score (results.inference.json empty or older than" \
             "best.pt, or scores.inference.npz missing); re-scoring" >&2
    fi
    if [[ "${script}" == *asymmetric* ]]; then
        args=("${fold}" resnet18-asymmetric-v2)
    else
        args=("${fold}" vits16-mae-v2 mae-vits16-v2)
    fi
    # shellcheck disable=SC2206  # ${extra} is split on purpose
    cmd=("${SBATCH}" --parsable --time="${TIME_LIMIT}" --job-name="sfx-infer-${arm}"
         "--export=ALL,TRAIN_SEED=${seed},RESUME_FLAG=--inference-only,TRAIN_CONFIG=${cfg}"
         "${script}" "${args[@]}" ${extra})
    n=$((n + 1))
    if (( SUBMIT )); then
        if ! jid="$("${CLEAN_ENV[@]}" "${cmd[@]}")" || [[ -z "${jid}" ]]; then
            echo "Error: sbatch failed or returned no job id for ${dir}; ${submitted} job(s)" \
                 "were submitted before it, listed in ${MANIFEST}." >&2
            exit 1
        fi
        submitted=$((submitted + 1))
        echo "${jid} ${dir}" | tee -a "${MANIFEST}"
    else
        printf '%q ' "${CLEAN_ENV[@]}" "${cmd[@]}"; echo
    fi
done

echo "---"
echo "jobs: ${n}  skipped: ${skipped}  missing inputs: ${missing}"
if (( SUBMIT )); then
    echo "job ids and run folders: ${MANIFEST}"
elif (( missing > 0 )); then
    echo "dry run: nothing submitted. --submit would refuse until the missing runs above are fixed."
else
    echo "dry run: nothing submitted. Add --submit to submit."
fi
(( missing == 0 ))
