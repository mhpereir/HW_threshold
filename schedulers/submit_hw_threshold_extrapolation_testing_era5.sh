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

# echo "[info] $(date -Is) starting extrapolation benchmark"
# echo "[info] script=${SCRIPT_PATH}"
# echo "[info] DASK_N_WORKERS=${DASK_N_WORKERS} DASK_THREADS_PER_WORKER=${DASK_THREADS_PER_WORKER} DASK_MEMORY_LIMIT=${DASK_MEMORY_LIMIT}"

/usr/bin/time -v python "$SCRIPT_PATH" 2>&1 | tee "$LOG_PATH"

echo "[info] $(date -Is) finished extrapolation benchmark"
