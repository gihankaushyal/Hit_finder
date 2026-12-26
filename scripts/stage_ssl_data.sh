#!/bin/bash
#SBATCH --job-name=sfx-ssl-stage
#SBATCH -p general
#SBATCH -N 1
#SBATCH -c 1
#SBATCH --mem=1G
#SBATCH --time=00:01:00
#SBATCH --output=logs/ssl-stage-%j.out
#SBATCH --error=logs/ssl-stage-%j.err

# DEPRECATED: staging of raw CXI files to /tmp for SSL pretraining.
# Each SLURM job on Sol gets a private /tmp, removed when the job ends, so a copy
# staged by one job was never seen by the training job (every '[cache] roots:' log
# line shows NFS only). The persistent copy on scg020 replaces it. This script
# refuses to run; the header asks for no GPU or node, so the refusal job starts at
# once and its notice appears in the .err log.
echo "DEPRECATED: $(basename "$0") staged into a per-job /tmp that training jobs never saw." >&2
echo "Use instead:" >&2
echo '  sbatch scripts/sync_frame_cache.sh' >&2
exit 1
