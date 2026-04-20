#!/bin/bash
#PBS -S /bin/bash
#PBS -N hw_threshold_canesm
#PBS -l select=1:ncpus=6:mem=24gb,walltime=02:00:00
#PBS -J 1-20
#PBS -j oe
#PBS -o ./logs/

# Adjust array range (1–N) to the number of ensemble members you have

export MAMBA_ROOT_PREFIX=/home/mhpereir/miniconda3
source /home/mhpereir/miniconda3/etc/profile.d/mamba.sh
mamba activate dev_env


set -euo pipefail

cd /home/mhpereir/HW_thresholds

# 👇 Run these regions sequentially (edit to match names your script expects)
REGION=PNW_bartusek

# ======= USER CONFIGURATION =======
DATA_DIR="/home/mhpereir/data-mhpereir/standard_grid_daily/CMIP6/CanESM5/tas/historical"
SCRIPT_PATH="/home/mhpereir/HW_thresholds/scripts/hw_threshold_evolving.py"
OUT_DIR="/home/mhpereir/HW_thresholds/${REGION}/thresholds/CanESM5/evolving"
VAR="tas"
Q=95
HALFWIN=15
STARTYR=1950
ENDYR=2010

OUT_DIR=$OUT_DIR/q$Q

# ==================================

mkdir -p "$OUT_DIR" logs

# List of ensemble members
mapfile -t members < /home/mhpereir/HW_thresholds/schedulers/members.txt
member=${members[$PBS_ARRAY_INDEX-1]}

echo "[info] Member: $member"
INPUT_FILE="${DATA_DIR}/${VAR}_daily_CanESM5_historical_${member}_1850_2014_2x2_bil.nc"

out="${OUT_DIR}/CanESM5_HWthresh_evolving_${STARTYR}_${ENDYR}_${VAR}_q${Q}_${REGION,,}_${member}.nc"
echo "[info] $(date -Is) starting REGION=${REGION} → ${out}"

# run each region; keep job alive even if one region fails
if /usr/bin/time -v python "$SCRIPT_PATH" \
    --in "$INPUT_FILE" \
    --var "$VAR" \
    --q "$Q" \
    --time-start "$STARTYR" \
    --time-end "$ENDYR" \
    --half-window "$HALFWIN" \
    --region "$REGION" \
    --out "$out" \
    --drop-leap \
    --decode-times 2>&1 | tee "logs/${member}_${REGION,,}.log"; then
  echo "[info] $(date -Is) done REGION=${REGION}"
else
  echo "[warn] $(date -Is) REGION=${REGION} failed (continuing to next)"
fi

echo "[info] Completed member ${member}"
