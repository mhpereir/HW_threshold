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
REGIONS=PNW_bartusek

# ======= USER CONFIGURATION =======
BASE_DIR="/home/mhpereir/data-mhpereir/standard_grid_daily/REANALYSIS/ERA5/tas"
SCRIPT_PATH="/home/mhpereir/HW_thresholds/scripts/hw_threshold_evolving.py"
OUT_DIR="/home/mhpereir/HW_thresholds/${REGIONS}/thresholds/ERA5/evolving"
VAR="tas"
Q=95
HALFWIN=15
STARTYR=1950
ENDYR=2010

OUT_DIR=$OUT_DIR/q$Q


# ==================================

mkdir -p "$OUT_DIR" logs

INPUT_FILE="${BASE_DIR}/tas_daily_ERA_*_2x2_bil.nc"
# run regions in series

OUTPUT_FILE="${OUT_DIR}/ERA5_HWthresh_evolving_${STARTYR}_${ENDYR}_${VAR}_q${Q}_${REGION,,}.nc"

# run each region; keep job alive even if one region fails
if /usr/bin/time -v python "$SCRIPT_PATH" \
    --in "$INPUT_FILE" \
    --var "$VAR" \
    --q "$Q" \
    --time-start "$STARTYR" \
    --time-end "$ENDYR" \
    --half-window "$HALFWIN" \
    --region "$REGION" \
    --out "$OUTPUT_FILE" \
    --drop-leap \
    --decode-times 2>&1 | tee "logs/ERA5_${REGION,,}.log"; then
  echo "[info] $(date -Is) done REGION=${REGION}"
else
  echo "[warn] $(date -Is) REGION=${REGION} failed (continuing to next)"
fi


echo "[info] Completed ERA5 threshold computation"
