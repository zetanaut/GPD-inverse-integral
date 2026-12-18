#!/usr/bin/env bash
#SBATCH --job-name=gpd-v8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=gpd-v8-%j.log
# Submit from the repository root with an activated Python 3.12 environment.
# Override resources and account on the sbatch command line.
set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:?Submit this script from the repository root with sbatch}"
[[ -f prc_v8/run.py ]] || { echo "Missing prc_v8/run.py" >&2; exit 1; }
mode=${1:-replay}
if (( $# )); then shift; fi
for arg in "$@"; do
    case "$arg" in --jobs|--jobs=*) echo "Use sbatch --cpus-per-task to set workers" >&2; exit 1;; esac
done
exec "${GPD_PYTHON:-python}" -B -u prc_v8/run.py "$mode" --jobs "${SLURM_CPUS_PER_TASK:-1}" "$@"
