#!/bin/bash
# Submit the whole gap-fill pipeline to Slurm. Run this on a login node.
#
#   1. edit the settings below
#   2. bash slurm/submit.sh
#
# It can be run again at any time: finished work is skipped.
set -euo pipefail

# ---- what to make ----
RUN=${RUN:-$PWD/run}                 # put this on scratch: it can grow to hundreds of GB
BBOX=${BBOX:-"-92 24 -75 37"}        # W S E N; start small, then try "-180 0 0 90"
TILE_LIST=${TILE_LIST:-}             # optional file of tiles to use, e.g. tile_lists/conus.txt
SENSORS=${SENSORS:-"noaa20"}         # VIIRS: snpp noaa20 noaa21; MODIS: "terra aqua"
CLIM_YEARS=${CLIM_YEARS:-"2018 2024"}
DATES=${DATES:-"2025-07-04"}         # one or more dates, separated by spaces
RES=${RES:-0.005}
PLAN_EXTRA=${PLAN_EXTRA:-}           # extra plan options, e.g. "--drop-shadow"

# ---- your cluster ----
SBATCH_EXTRA=${SBATCH_EXTRA:-}       # e.g. "--account=myproject --partition=normal"
DOWNLOAD_EXTRA=${DOWNLOAD_EXTRA:-}   # extra options for download jobs, e.g. "--partition=transfer"
DOWNLOAD_ON=${DOWNLOAD_ON:-jobs}     # "jobs", or "login" if compute nodes have no internet
KEEP_RAW=${KEEP_RAW:-no}             # "yes" keeps the downloaded files after stacking
FILL_TIME=${FILL_TIME:-01:00:00}     # limit per tile for the fill step; raise it for many dates
PYTHON=${PYTHON:-python}             # Python from the viirs_lai environment

# ---- end of settings ----
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PIPE="$HERE/pipeline.py"
export OMP_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE PYTHONUNBUFFERED=1

# word splitting is intended for the settings that hold several values
# shellcheck disable=SC2086
"$PYTHON" "$PIPE" plan --run "$RUN" --bbox $BBOX --sensors $SENSORS --clim-years $CLIM_YEARS \
    --dates $DATES --res "$RES" ${TILE_LIST:+--tiles "$TILE_LIST"} $PLAN_EXTRA
read -r NTILES NDATES < "$RUN/counts.txt"
TILES="0-$((NTILES - 1))"
LOGS="$RUN/logs"
mkdir -p "$LOGS"

submit() {  # submit NAME [sbatch options...] -- pipeline arguments
    local name=$1 opts=()
    shift
    while [ "$1" != "--" ]; do opts+=("$1"); shift; done
    shift
    # shellcheck disable=SC2086
    sbatch --parsable --job-name="lai_$name" --output="$LOGS/${name}_%A_%a.out" \
        $SBATCH_EXTRA "${opts[@]}" \
        --wrap "$(printf '%q ' "$PYTHON" "$PIPE" "$@")${INDEX:-}" | cut -d';' -f1
}
BY_INDEX='--index $SLURM_ARRAY_TASK_ID'

AFTER_DOWNLOAD=()
if [ "$DOWNLOAD_ON" = login ]; then
    for ((i = 0; i < NTILES; i++)); do "$PYTHON" "$PIPE" download --run "$RUN" --index "$i"; done
else
    # at most 4 tiles at once, to go easy on NASA's servers
    # shellcheck disable=SC2086
    D=$(INDEX=$BY_INDEX submit download --array="$TILES%4" --cpus-per-task=2 --mem=4G \
        --time=04:00:00 $DOWNLOAD_EXTRA -- download --run "$RUN")
    AFTER_DOWNLOAD=(--dependency="aftercorr:$D")  # each tile starts once its own files are in
    echo "download $D"
fi
DELETE=(--delete-raw)
if [ "$KEEP_RAW" = yes ]; then DELETE=(); fi

P=$(INDEX=$BY_INDEX submit process --array="$TILES" ${AFTER_DOWNLOAD[@]+"${AFTER_DOWNLOAD[@]}"} \
    --cpus-per-task=4 --mem=16G --time=02:00:00 -- process --run "$RUN" ${DELETE[@]+"${DELETE[@]}"})
echo "process  $P"
F=$(submit fit --dependency="afterok:$P" --cpus-per-task=1 --mem=4G --time=00:30:00 \
    -- fit --run "$RUN")
echo "fit      $F"
G=$(INDEX=$BY_INDEX submit fill --array="$TILES" --dependency="afterok:$F" --cpus-per-task=4 \
    --mem=16G --time="$FILL_TIME" -- fill --run "$RUN")
echo "fill     $G"
M=$(INDEX=$BY_INDEX submit merge --array="0-$((NDATES - 1))" --dependency="afterok:$G" \
    --cpus-per-task=8 --mem=32G --time=02:00:00 -- merge --run "$RUN")
echo "merge    $M"
echo "Check progress:  squeue -u \$USER   and   $PYTHON $PIPE status --run $RUN"
