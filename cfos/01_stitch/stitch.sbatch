#!/bin/bash
#SBATCH --job-name=stitch
#SBATCH --output=logs/stitch_%x_%j.out
#SBATCH --error=logs/stitch_%x_%j.err
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#
# Stitches and fuses one brain headlessly with BigStitcher (Hoerl et al. 2019)
# in Fiji, one stage at a time. The raw acquisition is the raw_file column of
# data/brains.csv (any tiled format Bio-Formats reads). A brain that is already
# stitched skips this step: put its volumes in reference_file / signal_file.
# The overall pipeline is adapted from Zimmerman et al. 2025 (Nature 642,
# 700-709; github.com/cazimmerman/cta).
#
# Submit from the cfos/ folder, after editing cluster_config.sh:
#   sbatch 01_stitch/stitch.sbatch idisco_brain1 resave   # define_resave.ijm (the slow step)
#   sbatch 01_stitch/stitch.sbatch idisco_brain1 stitch   # stitch.ijm (minutes)
#   sbatch 01_stitch/stitch.sbatch idisco_brain1 fuse     # fuse.ijm
#   sbatch 01_stitch/stitch.sbatch idisco_brain1 all
# Add your partition or account with sbatch -p / -A as your cluster needs.
#
# The raw file is copied to scratch (unless NO_STAGE=1), the multiresolution
# dataset and XML are written to scratch, and the fused TIFFs are renamed to
# <brain>_reference.tif / <brain>_signal.tif and copied to processed/<brain>/fused/.
# BigStitcher 3.0.8 writes OME-Zarr in the resave despite the HDF5 setting;
# stitching and fusion read either. Scratch intermediates are left in place.
#
# Environment overrides: NO_STAGE=1, THREADS_OVERRIDE=<n>, STALL_MINUTES=<n>.

set -euo pipefail

BRAIN="${1:?usage: sbatch 01_stitch/stitch.sbatch <brain> <resave|stitch|fuse|all>}"
STAGE="${2:?usage: sbatch 01_stitch/stitch.sbatch <brain> <resave|stitch|fuse|all>}"

# ---- paths -----------------------------------------------------------------
CFOS=${SLURM_SUBMIT_DIR:-$(pwd)}
[ -f "$CFOS/cluster_config.sh" ] || { echo "submit from the cfos/ folder (no cluster_config.sh in $CFOS)"; exit 1; }
source "$CFOS/cluster_config.sh"
CODE=$CFOS/01_stitch
MANIFEST=${IDISCO_BRAINS:-$CFOS/data/brains.csv}
LOGDIR=$CFOS/logs

WORK=$SCRATCH_DIR/$BRAIN
OUT=$IDISCO_ROOT/processed/$BRAIN

for p in "$MANIFEST" "$CODE/define_resave.ijm" "$CODE/stitch.ijm" "$CODE/fuse.ijm"; do
    [ -e "$p" ] || { echo "MISSING: $p"; exit 1; }
done

mkdir -p "$WORK" "$OUT" "$LOGDIR"
setup_python

echo "=========================================================="
echo "brain   : $BRAIN"
echo "stage   : $STAGE"
echo "job     : ${SLURM_JOB_ID:-interactive}"
echo "node    : $(hostname)"
echo "cpus    : ${SLURM_CPUS_PER_TASK:-?}"
echo "mem     : ${SLURM_MEM_PER_NODE:-?} MB"
echo "started : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "=========================================================="

# ---- this brain's row of brains.csv -----------------------------------------
field() {
    python3 - "$MANIFEST" "$BRAIN" "$1" <<'PYEOF'
import csv, sys
path, brain, name = sys.argv[1:4]
with open(path, newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        if row.get("brain") == brain:
            print(row.get(name, "") or "")
            break
    else:
        sys.exit(f"brain {brain} not found in {path}")
PYEOF
}

RAW_REL=$(field raw_file)
VOX_X=$(field voxel_x_um)
VOX_Z=$(field voxel_z_um)
REF_CH=$(field reference_channel); REF_CH=${REF_CH:-0}
SIG_CH=$(field signal_channel);    SIG_CH=${SIG_CH:-1}

[ -n "$RAW_REL" ] || { echo "REFUSING: $BRAIN has no raw_file in $MANIFEST."; exit 1; }
if [ -z "$VOX_X" ] || [ -z "$VOX_Z" ]; then
    echo "REFUSING: $BRAIN has no voxel size in $MANIFEST (voxel_x_um, voxel_z_um)."
    exit 1
fi
case "$RAW_REL" in /*) RAW_SRC=$RAW_REL ;; *) RAW_SRC=$IDISCO_ROOT/$RAW_REL ;; esac
[ -f "$RAW_SRC" ] || { echo "raw file not found: $RAW_SRC"; exit 1; }
echo "raw: $RAW_SRC  voxel=$VOX_X x $VOX_X x $VOX_Z um  channels: reference $REF_CH, signal $SIG_CH"

# ---- pairwise-shift downsampling from this brain's anisotropy ----------------
# Aim for a roughly isotropic downsampled voxel.
DS=$(python3 - "$VOX_X" "$VOX_Z" <<'PYEOF'
import sys
vx, vz = float(sys.argv[1]), float(sys.argv[2])
best = min((2, 4, 8), key=lambda d: abs(vx * d - vz))
print(f"{best} {best} 1  # anisotropy {vz / vx:.2f}:1, downsampled voxel "
      f"{vx*best:.2f} x {vx*best:.2f} x {vz:.2f} um")
PYEOF
)
DS_X=$(echo "$DS" | awk '{print $1}')
DS_Y=$(echo "$DS" | awk '{print $2}')
DS_Z=$(echo "$DS" | awk '{print $3}')
echo "downsampling for pairwise shifts: $DS"

# ---- thread count -----------------------------------------------------------
# BigStitcher holds one tile per thread in the JVM heap; too many threads for
# the heap and the JVM garbage-collects without progress or error. Java ignores
# the SLURM allocation, so -XX:ActiveProcessorCount caps the threads, scaled
# from the raw file size (GiB).
RAW_BYTES=$(stat -c%s "$RAW_SRC" 2>/dev/null || echo "")
RAW_GB=${RAW_BYTES:+$((RAW_BYTES / 1073741824))}
if   [ -z "$RAW_GB" ];        then THREADS=4
elif [ "$RAW_GB" -lt 300 ];   then THREADS=8
elif [ "$RAW_GB" -lt 500 ];   then THREADS=4
elif [ "$RAW_GB" -lt 700 ];   then THREADS=3
else                               THREADS=2
fi
THREADS=${THREADS_OVERRIDE:-$THREADS}
echo "raw size: ${RAW_GB} GB  ->  ${THREADS} JVM threads (-XX:ActiveProcessorCount)"

RAW_LOCAL="$SCRATCH_DIR/$(basename "$RAW_SRC")"
XML="$WORK/${BRAIN}.xml"
FUSEDIR="$WORK/fused"

# Macros are templates containing @@TOKENS@@; a concrete copy is written under
# $WORK, run, and kept as the record of what ran for this brain.
render_macro() {
    local template="$1" out="$2"; shift 2
    cp "$template" "$out"
    while [ $# -gt 0 ]; do
        # | as delimiter so paths containing / are safe
        sed -i "s|@@$1@@|$2|g" "$out"
        shift 2
    done
    if grep -q '@@[A-Z_]*@@' "$out"; then
        echo "ERROR: unsubstituted tokens remain in $out:"
        grep -n '@@[A-Z_]*@@' "$out"
        exit 1
    fi
}

# The JVM heap (Fiji --mem) is kept well below the SLURM allocation: the JVM and
# the OS need memory outside the heap.
run_fiji() {
    JAVA_TOOL_OPTIONS="-XX:ActiveProcessorCount=$THREADS" \
        $FIJI_CMD --mem="${2:-48g}" --headless --run "$1"
}

# Watchdog for a stalled JVM: cancel the job after STALL_MINUTES with no log
# output AND no disk growth. Both are needed - the resave can compute for a long
# time while writing little, and the fuse writes for a long time without printing.
STALL_MINUTES=${STALL_MINUTES:-60}
start_watchdog() {
    local watchdir="${1:-$WORK}"
    local logfile="${SLURM_JOB_NAME:-job}"
    logfile="$LOGDIR/stitch_${logfile}_${SLURM_JOB_ID:-0}.out"
    (
        local lastlog=0 lastdisk=0 stalled=0 curlog curdisk
        while true; do
            sleep 300
            curlog=$(stat -c%s "$logfile" 2>/dev/null || echo 0)
            curdisk=$(du -sb "$watchdir" 2>/dev/null | awk '{print $1}')
            curdisk=${curdisk:-0}
            if [ "$curlog" -le "$lastlog" ] && [ "$curdisk" -le "$lastdisk" ]; then
                stalled=$((stalled + 5))
                if [ "$stalled" -ge "$STALL_MINUTES" ]; then
                    echo ""
                    echo "WATCHDOG: no log output AND no disk growth for ${STALL_MINUTES} minutes."
                    echo "  watching log : $logfile"
                    echo "  watching disk: $watchdir"
                    echo "  A healthy job does one or the other: the resave prints while"
                    echo "  computing pyramid levels, the fuse writes while saving. Neither"
                    echo "  means the JVM is thrashing. Confirm on the node:"
                    echo "    top -b -n1 -u \$USER | grep main"
                    echo "  RES pinned at the heap limit with CPU above ~1000% means"
                    echo "  too many threads for the heap. Resubmit with fewer:"
                    echo "    sbatch --export=ALL,NO_STAGE=1,THREADS_OVERRIDE=2 \\"
                    echo "      01_stitch/stitch.sbatch $BRAIN $STAGE"
                    scancel "${SLURM_JOB_ID:-0}"
                    exit 1
                fi
            else
                stalled=0
            fi
            lastlog=$curlog
            lastdisk=$curdisk
        done
    ) &
    WATCHDOG_PID=$!
}

stop_watchdog() {
    [ -n "${WATCHDOG_PID:-}" ] && kill "$WATCHDOG_PID" 2>/dev/null || true
}

# ---- stale work dirs and XML validation -------------------------------------
# The work dir is reused across runs, and BigStitcher will not overwrite an
# existing dataset, so a work dir left by a different acquisition would be
# stitched and fused silently.
#   guard_stale_workdir  before the resave: a work dir not stamped as made from
#                        THIS file (path + size + mtime) is moved aside.
#   validate_xml         before stitch/fuse and after the resave: the dataset's
#                        voxel size must match brains.csv.
guard_stale_workdir() {
    local want stamp="$WORK/_source.txt"
    want="$RAW_SRC $(stat -c '%s %Y' "$RAW_SRC")"
    if [ -n "$(ls -A "$WORK" 2>/dev/null)" ]; then
        if [ ! -f "$stamp" ] || [ "$(cat "$stamp")" != "$want" ]; then
            local dest
            dest="$SCRATCH_DIR/_stale/${BRAIN}_$(date -u +%Y%m%dT%H%M%SZ)"
            mkdir -p "$SCRATCH_DIR/_stale"
            echo "STALE WORK DIR: $WORK was not made from this file."
            echo "  moving it to $dest (delete it yourself once nothing needs it)"
            mv "$WORK" "$dest"
            mkdir -p "$WORK"
        fi
    fi
}

validate_xml() {
    python3 - "$XML" "$VOX_X" <<'PYEOF'
import re, sys
xml, want = sys.argv[1], float(sys.argv[2])
x = open(xml).read()
n_views = len(re.findall(r"<ViewSetup>", x))
vox = re.search(r"<voxelSize>.*?<size>\s*([\d.eE+-]+)\s+[\d.eE+-]+\s+([\d.eE+-]+)\s*</size>", x, re.S)
if not vox or abs(float(vox.group(1)) - want) / want > 0.005:
    print(f"XML voxel {vox.group(1) if vox else '?'} um does not match brains.csv ({want} um):")
    print("    a stale or failed resave, or a wrong voxel size in brains.csv")
    sys.exit(1)
print(f"xml matches brains.csv: {n_views} views, voxel {want} um")
PYEOF
}

# A macro that fails to run leaves Fiji exiting 0, so success must be proven by
# the sentinel the macro itself writes.
require_sentinel() {
    if [ ! -f "$1" ]; then
        echo ""
        echo "FAILED: $2 did not complete - no sentinel at $1"
        echo "Fiji may have exited without running the macro. Check the .err log."
        exit 1
    fi
    echo "sentinel: $(cat "$1")"
}

# ---- stage: resave ---------------------------------------------------------
# NO_STAGE=1 reads the raw file in place instead of copying it to scratch:
#   sbatch --export=ALL,NO_STAGE=1 01_stitch/stitch.sbatch <brain> all
if [ "$STAGE" = "resave" ] || [ "$STAGE" = "all" ]; then
    if [ "${NO_STAGE:-0}" = "1" ]; then
        echo "--- NO_STAGE=1: reading the raw file in place ---"
        RAW_INPUT="$RAW_SRC"
    else
        echo "--- copying the raw file to scratch ---"
        if [ ! -f "$RAW_LOCAL" ] || \
           [ "$(stat -c%s "$RAW_LOCAL")" != "$(stat -c%s "$RAW_SRC")" ]; then
            rsync -a --info=progress2 "$RAW_SRC" "$RAW_LOCAL"
        else
            echo "already copied, sizes match: $RAW_LOCAL"
        fi
        RAW_INPUT="$RAW_LOCAL"
    fi

    guard_stale_workdir
    echo "--- define + resave ---"
    echo "    input: $RAW_INPUT"
    echo "    started: $(date -u +%H:%M:%SZ)"
    rm -f "$WORK/_resave_done.txt"
    render_macro "$CODE/define_resave.ijm" "$WORK/_run_resave.ijm" \
        RAW "$RAW_INPUT" OUTDIR "$WORK" NAME "$BRAIN"
    # The resave heap scales with tile count x z-depth, so give it most of the allocation.
    start_watchdog "$WORK"
    run_fiji "$WORK/_run_resave.ijm" 140g
    stop_watchdog
    require_sentinel "$WORK/_resave_done.txt" "define+resave"
    # The sentinel is written even when the resave errors; BigStitcher prints
    # "resave finished" only on success.
    LOGFILE="$LOGDIR/stitch_${SLURM_JOB_NAME:-job}_${SLURM_JOB_ID:-0}.out"
    if [ -f "$LOGFILE" ] && ! grep -q "resave finished" "$LOGFILE"; then
        echo "FAILED: BigStitcher never reported 'resave finished'; the sentinel is"
        echo "not proof on its own. Check the .err log for the real error."
        exit 1
    fi
    validate_xml || exit 1
    echo "$RAW_SRC $(stat -c '%s %Y' "$RAW_SRC")" > "$WORK/_source.txt"
    echo "    resave finished: $(date -u +%H:%M:%SZ)"
    ls -lh "$WORK"
fi

# ---- stage: stitch ---------------------------------------------------------
if [ "$STAGE" = "stitch" ] || [ "$STAGE" = "all" ]; then
    echo "--- pairwise shifts, filter, optimize ---"
    [ -f "$XML" ] || { echo "no XML at $XML - run the resave stage first"; exit 1; }
    validate_xml || exit 1

    rm -f "$WORK/_stitch_done.txt"
    render_macro "$CODE/stitch.ijm" "$WORK/_run_stitch.ijm" \
        XML "$XML" DS_X "$DS_X" DS_Y "$DS_Y" DS_Z "$DS_Z" \
        MIN_R 0.5 MAX_SHIFT_XY 100 MAX_SHIFT_Z 30 WORKDIR "$WORK"
    run_fiji "$WORK/_run_stitch.ijm" 140g
    require_sentinel "$WORK/_stitch_done.txt" "stitch"

    cp "$XML" "$OUT/${BRAIN}.xml"
    echo "stitching transforms copied to $OUT/${BRAIN}.xml"
fi

# ---- stage: fuse -----------------------------------------------------------
# Full resolution: the voxel size in brains.csv is then the fused voxel size.
if [ "$STAGE" = "fuse" ] || [ "$STAGE" = "all" ]; then
    echo "--- fuse ---"
    [ -f "$XML" ] || { echo "no XML at $XML - run earlier stages first"; exit 1; }
    validate_xml || exit 1
    mkdir -p "$FUSEDIR"

    rm -f "$FUSEDIR/_fuse_done.txt"
    render_macro "$CODE/fuse.ijm" "$WORK/_run_fuse.ijm" \
        XML "$XML" OUTDIR "$FUSEDIR" PREFIX "$BRAIN" DOWNSAMPLING 1
    start_watchdog "$FUSEDIR"
    run_fiji "$WORK/_run_fuse.ijm" 110g
    stop_watchdog
    require_sentinel "$FUSEDIR/_fuse_done.txt" "fuse"

    shopt -s nullglob
    for f in "$FUSEDIR"/*_ch_"$REF_CH".tif; do mv -v "$f" "$FUSEDIR/${BRAIN}_reference.tif"; done
    for f in "$FUSEDIR"/*_ch_"$SIG_CH".tif; do mv -v "$f" "$FUSEDIR/${BRAIN}_signal.tif"; done
    shopt -u nullglob
    ls -lh "$FUSEDIR"

    echo "--- copying fused volumes to $OUT/fused ---"
    mkdir -p "$OUT/fused"
    rsync -a --info=progress2 "$FUSEDIR/${BRAIN}_reference.tif" "$FUSEDIR/${BRAIN}_signal.tif" "$OUT/fused/"
fi

# ---- run record ------------------------------------------------------------
cat > "$OUT/stitch_${STAGE}_run.json" <<JSON
{
  "brain": "$BRAIN",
  "stage": "$STAGE",
  "job_id": "${SLURM_JOB_ID:-interactive}",
  "node": "$(hostname)",
  "finished_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "cpus": "${SLURM_CPUS_PER_TASK:-}",
  "raw_file": "$RAW_SRC",
  "copied_to_scratch": $([ "${NO_STAGE:-0}" = "1" ] && echo false || echo true),
  "voxel_um": [$VOX_X, $VOX_X, $VOX_Z],
  "channels": {"reference": $REF_CH, "signal": $SIG_CH},
  "pairwise_downsampling": [$DS_X, $DS_Y, $DS_Z],
  "jvm_threads": $THREADS,
  "raw_size_gb": ${RAW_GB:-null},
  "min_r": 0.5,
  "max_shift_px": [100, 100, 30],
  "optimization": "Two-Round RELAXED (5.0x / 7.0px)",
  "fusion_downsampling": 1,
  "pixel_type": "16-bit unsigned integer",
  "preserve_anisotropy": true,
  "input_range": [0, 65535],
  "fiji": "$FIJI_CMD"
}
JSON

echo "=========================================================="
echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "run record: $OUT/stitch_${STAGE}_run.json"
echo "=========================================================="
