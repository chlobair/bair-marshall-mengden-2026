#!/bin/bash
#SBATCH --job-name=dsamp
#SBATCH --output=logs/downsample_%x_%j.out
#SBATCH --error=logs/downsample_%x_%j.err
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#
# Run downsample.py for one brain on a SLURM cluster, next to the data.
# Submit from the cfos/ folder, after editing cluster_config.sh:
#
#   sbatch 02_register/downsample.sbatch idisco_brain1
#   sbatch 02_register/downsample.sbatch idisco_brain1 reference 10   # finer, for visual QC
#
# The reduction streams plane by plane, so memory does not grow with brain
# size; 16 GB is ample.

set -euo pipefail

BRAIN="${1:?usage: sbatch 02_register/downsample.sbatch <brain> [reference|signal] [target_um]}"
ROLE="${2:-reference}"
TARGET_UM="${3:-25}"

CFOS=${SLURM_SUBMIT_DIR:-$(pwd)}
[ -f "$CFOS/cluster_config.sh" ] || { echo "submit from the cfos/ folder"; exit 1; }
source "$CFOS/cluster_config.sh"
setup_python

echo "brain $BRAIN   $ROLE   ${TARGET_UM} um   job ${SLURM_JOB_ID:-interactive} on $(hostname)"

# Check the imports before an hour of work rather than during it.
python3 -c "import numpy, scipy, skimage, tifffile" || {
    echo "REFUSING: the python environment is missing requirements.txt packages"; exit 1; }

srun python3 "$CFOS/02_register/downsample.py" "$BRAIN" --role "$ROLE" --target-um "$TARGET_UM"
echo "finished $(date -u +%Y-%m-%dT%H:%M:%SZ)  ->  $IDISCO_ROOT/processed/$BRAIN/downsampled/"
