#!/bin/bash
# sync_frame_cache.sh — SLURM job: update the persistent NVMe copy of the frame cache.
#
# Copies cache.root into a folder of cache.nvme_root on scg020 (both from the
# config) named after the cache manifest, only the files that differ, so a rerun
# with nothing to do finishes in seconds. Training jobs read the folder that
# matches the current manifest and fall back to NFS with a warning otherwise.
# Submitted by the *_all.sh orchestrators, ahead of their fold jobs; run it by
# hand after rebuilding the cache.
#
# Each rebuild of the cache is copied in full into a new folder. Old folders and
# cache files are never deleted: remove them by hand once no job uses them. The
# copy is private to the user who ran the sync. When the script refuses, its
# message says what to do by hand (e.g. delete a directory that holds other
# contents, another source, or files that cache.root no longer has). It also
# refuses while a rebuild of cache.root is running or if one did not finish.
#
# Usage:
#   sbatch scripts/sync_frame_cache.sh
#   bash   scripts/sync_frame_cache.sh --help
#
# Environment:
#   CONFIG      config to read cache.root and cache.nvme_root from
#               (default configs/ssl/mae_finetune.yaml)
#   CACHE_NVME  destination, instead of cache.nvme_root
#
# See also:
#   scripts/sync_frame_cache.py    the copy itself
#   scripts/build_frame_cache.py   builds the permanent cache
#SBATCH --job-name=sfx-cache-sync
#SBATCH -p general
#SBATCH -q grp_cxfel
#SBATCH --nodelist=scg020
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/cache-sync-%j.out
#SBATCH --error=logs/cache-sync-%j.err

set -euo pipefail

usage() {
    sed -n '2,/^#SBATCH/{ /^#SBATCH/d; s/^# \{0,1\}//; p }' "$0"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

CONFIG="${CONFIG:-configs/ssl/mae_finetune.yaml}"

module load mamba/latest
source activate sfx-hitfinder
mkdir -p logs

python -m scripts.sync_frame_cache --config "${CONFIG}" \
    ${CACHE_NVME:+--dst "${CACHE_NVME}"}
