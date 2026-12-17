# Settings for the SLURM job scripts (01_stitch/, 02_register/downsample.sbatch,
# 03_detect/detect.sbatch). Edit for your cluster; every job script sources
# this file. Submit jobs from the cfos/ folder so that it can be found, and
# create cfos/logs/ first (SLURM writes the job logs there).

# Where processed/, qc/ and analysis/ live (the same folder as IDISCO_ROOT for
# the Python scripts). Raw and volume paths in data/brains.csv are relative to it.
export IDISCO_ROOT=/path/to/project/storage

# Fast per-job working space for the stitching intermediates (about 2.5x the
# raw acquisition per brain in flight).
SCRATCH_DIR=${SCRATCH:-/tmp}/idisco

# Make python3 the environment with requirements.txt installed, e.g.
#   module load python/3.12   then   source /path/to/venv/bin/activate
setup_python() {
    source /path/to/venv/bin/activate
}

# Command that starts Fiji (with BigStitcher installed). A plain install:
#   FIJI_CMD=/path/to/Fiji.app/ImageJ-linux64
# or inside a container, binding the storage and scratch folders:
#   FIJI_CMD="apptainer exec -B $IDISCO_ROOT -B $SCRATCH_DIR image.sif /opt/Fiji.app/ImageJ-linux64"
# JAVA_TOOL_OPTIONS is exported by stitch.sbatch and must reach the JVM
# (apptainer passes the environment through unless --cleanenv is used).
FIJI_CMD=/path/to/Fiji.app/ImageJ-linux64
