#!/bin/bash
#PBS -S /bin/bash
#PBS -N hw_threshold_era5
#PBS -l select=1:ncpus=6:mem=24gb,walltime=02:00:00
#PBS -j oe
#PBS -o ./logs/

# Adjust array range (1–N) to the number of ensemble members you have

export MAMBA_ROOT_PREFIX=/home/mhpereir/miniconda3
source /home/mhpereir/miniconda3/etc/profile.d/mamba.sh
mamba activate dev_env


cd /home/mhpereir/HW_thresholds

# 👇 Run these regions sequentially (edit to match names your script expects)
REGIONS=(pnw_bartusek)

# ======= USER CONFIGURATION =======
BASE_DIR="/home/mhpereir/data-mhpereir/standard_grid_daily/REANALYSIS/ERA5/tas"
SCRIPT_PATH="/home/mhpereir/HW_thresholds/scripts/hw_threshold_evolving.py"
OUT_ROOT="/home/mhpereir/HW_thresholds/outputs"
VAR="tas"
Q=99
HALFWIN=15
EXTRAP_METHOD="linear_tail_single_fit"
STARTYR=1940
ENDYR=2024


# ==================================

mkdir -p "$OUT_ROOT" logs

INPUT_FILE="${BASE_DIR}/tas_daily_ERA5_*_2x2_bil.nc"

for REGION in "${REGIONS[@]}"; do
  if /usr/bin/time -v python "$SCRIPT_PATH" \
      --in "$INPUT_FILE" \
      --var "$VAR" \
      --q "$Q" \
      --time-start "$STARTYR" \
      --time-end "$ENDYR" \
      --half-day-window "$HALFWIN" \
      --half-year-window "$HALFWIN" \
      --extrap-method "$EXTRAP_METHOD" \
      --region "$REGION" \
      --out-root "$OUT_ROOT" \
      --dataset ERA5 \
      --method evolving \
      --drop-leap \
      --decode-times 2>&1 | tee "logs/ERA5_${REGION,,}.log"; then
    echo "[info] $(date -Is) done REGION=${REGION}"
  else
    echo "[warn] $(date -Is) REGION=${REGION} failed (continuing to next)"
  fi
done


echo "[info] Completed ERA5 threshold computation"
