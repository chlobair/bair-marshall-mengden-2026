#!/bin/bash
#SBATCH --job-name=detect
#SBATCH --output=logs/detect_%x_%j.out
#SBATCH --error=logs/detect_%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#
# Whole-brain c-Fos detection (detect.py) for one brain on a SLURM cluster.
# Submit from the cfos/ folder, after editing cluster_config.sh:
#
#   sbatch 03_detect/detect.sbatch idisco_brain1
#   sbatch 03_detect/detect.sbatch idisco_brain1 8        # 8 worker processes
#
# Memory: each worker holds one block plus filter intermediates (~3.5 GB peak),
# so 16 workers need ~56 GB. Runtime is tens of core-hours per brain, more at
# finer voxel sizes; output is written only at the end, so the time limit must
# cover the whole run.
#
# The output is threshold-agnostic: every candidate above a permissive floor is
# stored with its snr, and the threshold is applied in cells_to_atlas.py.

set -euo pipefail

# SLURM_CPUS_PER_TASK can be inherited from the submitting shell; srun then
# aborts because it disagrees with SLURM_TRES_PER_TASK. Use the job's own request.
if [ -n "${SLURM_TRES_PER_TASK:-}" ]; then
    _cpt="${SLURM_TRES_PER_TASK##*cpu=}"
    _cpt="${_cpt%%,*}"
    if [ -n "$_cpt" ] && [ "${SLURM_CPUS_PER_TASK:-}" != "$_cpt" ]; then
        export SLURM_CPUS_PER_TASK="$_cpt"
    fi
fi

BRAIN="${1:?usage: sbatch 03_detect/detect.sbatch <brain> [n_processes]}"
NPROC="${2:-${SLURM_CPUS_PER_TASK:-16}}"

CFOS=${SLURM_SUBMIT_DIR:-$(pwd)}
[ -f "$CFOS/cluster_config.sh" ] || { echo "submit from the cfos/ folder"; exit 1; }
source "$CFOS/cluster_config.sh"
setup_python

echo "brain $BRAIN   $NPROC workers   job ${SLURM_JOB_ID:-interactive} on $(hostname)"
python3 -c "import numpy, scipy, skimage, tifffile" || {
    echo "REFUSING: the python environment is missing requirements.txt packages"; exit 1; }

srun --cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" \
    python3 "$CFOS/03_detect/detect.py" "$BRAIN" --processes "$NPROC"

echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ)  ->  $IDISCO_ROOT/processed/$BRAIN/cells/"
echo "next: python 04_cells_to_atlas/cells_to_atlas.py $BRAIN"
