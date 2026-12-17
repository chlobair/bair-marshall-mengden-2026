#!/bin/bash
# Submit stitch.sbatch for several brains: the brains named, or every included
# brain in data/brains.csv with a raw_file. Run from the cfos/ folder.
#
#   ./01_stitch/submit_batch.sh all --dry-run                 # show what would be submitted
#   ./01_stitch/submit_batch.sh all                           # submit
#   ./01_stitch/submit_batch.sh resave idisco_brain3 idisco_brain4
#   ./01_stitch/submit_batch.sh all -- -p mypartition         # extra sbatch options after --
#
# Time limit 24 h rather than stitch.sbatch's 8 h default: the resave scales
# with file size, and a job killed at the limit loses the whole resave.

set -euo pipefail

STAGE="${1:?usage: ./01_stitch/submit_batch.sh <stage> [brain ...] [--dry-run] [-- sbatch options]}"
shift

DRY_RUN=0
BRAINS=()
EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --)        shift; EXTRA=("$@"); break ;;
        *)         BRAINS+=("$1"); shift ;;
    esac
done

[ -f cluster_config.sh ] || { echo "run from the cfos/ folder"; exit 1; }
source cluster_config.sh
setup_python
MANIFEST=${IDISCO_BRAINS:-data/brains.csv}
TIME_LIMIT=24:00:00
mkdir -p logs

if [ ${#BRAINS[@]} -eq 0 ]; then
    mapfile -t BRAINS < <(python3 - "$MANIFEST" <<'PYEOF'
import csv, sys
with open(sys.argv[1], newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        if row.get("included", "").lower() in ("yes", "true", "1") and row.get("raw_file"):
            print(row["brain"])
PYEOF
)
fi
[ ${#BRAINS[@]} -gt 0 ] || { echo "no brains with a raw_file in $MANIFEST"; exit 1; }

echo "stage      : $STAGE"
echo "time limit : $TIME_LIMIT"
echo "brains     : ${#BRAINS[@]}"
printf '             %s\n' "${BRAINS[@]}"

# Rough disk estimate from the raw file sizes.
python3 - "$MANIFEST" "$IDISCO_ROOT" "${BRAINS[@]}" <<'PYEOF'
import csv, os, sys
path, root, brains = sys.argv[1], sys.argv[2], set(sys.argv[3:])
total = 0.0
with open(path, newline="", encoding="utf-8") as fh:
    for row in csv.DictReader(fh):
        raw = os.path.join(root, row.get("raw_file", ""))
        if row["brain"] in brains and os.path.isfile(raw):
            total += os.path.getsize(raw) / 2**30
print(f"raw total  : {total:,.0f} GB")
print(f"scratch    : ~{total * 2.5:,.0f} GB peak if all run at once")
print(f"output     : ~{total * 0.55:,.0f} GB of fused TIFFs")
PYEOF

for B in "${BRAINS[@]}"; do
    CMD=(sbatch --time="$TIME_LIMIT" --job-name="st_$B" "${EXTRA[@]}" 01_stitch/stitch.sbatch "$B" "$STAGE")
    if [ "$DRY_RUN" = "1" ]; then
        echo "  ${CMD[*]}"
    else
        echo "submitted $B -> job $("${CMD[@]}" | awk '{print $NF}')"
    fi
done
[ "$DRY_RUN" = "1" ] && echo "DRY RUN - nothing submitted."
echo "watch with: squeue -u \$USER    logs in: logs/"
