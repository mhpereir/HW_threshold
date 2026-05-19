#!/bin/bash
#PBS -S /bin/bash
#PBS -N hw_extrap_test
#PBS -l select=1:ncpus=6:mem=24gb
#PBS -j oe
#PBS -o /dev/null
# PBS -o /home/mhpereir/HW_thresholds/logs/

LOGFILE="/home/mhpereir/HW_thresholds/logs/${PBS_JOBID}_hw_extrap_test.log"
exec > >(tee -a "${LOGFILE}") 2>&1

set -euo pipefail

export MAMBA_ROOT_PREFIX=/home/mhpereir/miniconda3
source /home/mhpereir/miniconda3/etc/profile.d/mamba.sh
mamba activate dev_env

cd /home/mhpereir/HW_thresholds

mkdir -p logs

SCRIPT_PATH="/home/mhpereir/HW_thresholds/scripts/hw_threshold_extrapolation_testing.py"
LOG_PATH="logs/hw_threshold_extrapolation_testing_era5.log"
OUT_ROOT="/home/mhpereir/HW_thresholds/outputs"
INPUT_FILE="/home/mhpereir/data-mhpereir/standard_grid_daily/REANALYSIS/ERA5/tas/tas_daily_ERA5_*_2x2_bil.nc"
VAR="tas"
Q=95
REGION="pnw_bartusek"
STARTYR=1940
ENDYR=2020
HALF_DAY_WINDOW=15
HALF_YEAR_WINDOW=15
CROP_START_YEAR=1965
CROP_END_YEAR=2005

# echo "[info] $(date -Is) starting extrapolation benchmark"
# echo "[info] script=${SCRIPT_PATH}"
# echo "[info] DASK_N_WORKERS=${DASK_N_WORKERS} DASK_THREADS_PER_WORKER=${DASK_THREADS_PER_WORKER} DASK_MEMORY_LIMIT=${DASK_MEMORY_LIMIT}"

/usr/bin/time -v python "$SCRIPT_PATH" \
  --in "$INPUT_FILE" \
  --var "$VAR" \
  --q "$Q" \
  --time-start "$STARTYR" \
  --time-end "$ENDYR" \
  --half-day-window "$HALF_DAY_WINDOW" \
  --half-year-window "$HALF_YEAR_WINDOW" \
  --region "$REGION" \
  --crop-start-year "$CROP_START_YEAR" \
  --crop-end-year "$CROP_END_YEAR" \
  --out-root "$OUT_ROOT" \
  --dataset ERA5 \
  --method evolving \
  --drop-leap \
  2>&1 | tee "$LOG_PATH"

echo "[info] $(date -Is) finished extrapolation benchmark"
