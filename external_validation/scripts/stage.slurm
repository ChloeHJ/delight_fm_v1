#!/usr/bin/env bash
# Resource requests and dependencies are supplied by submit_workflow.py.
#SBATCH --time=1-00:00:00
set -euo pipefail
CONFIG="${1:?Configuration path}"
STAGE="${2:?Stage name}"
shift 2
EXTERNAL_DIR="$(cd "$(dirname "$CONFIG")/.." && pwd)"
if type module >/dev/null 2>&1; then
    module load cuda/11.8
fi
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$EXTERNAL_DIR"
exec "${PYTHON_BIN:-python}" scripts/run_stage.py --config "$CONFIG" --stage "$STAGE" "$@"
