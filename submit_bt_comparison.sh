#!/bin/bash
#SBATCH --job-name=eureka-bt-plots
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=log-eureka/bt-comparison-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
project_root=$PWD
comparison_python=${EUREKA_PYTHON:-"$HOME/.conda/envs/eureka/bin/python"}
if [[ ! -x "$comparison_python" ]]; then
    echo "Set EUREKA_PYTHON to the Python executable in your Isaac Gym eureka environment." >&2
    exit 1
fi
comparison_env=$(dirname "$(dirname "$comparison_python")")
export PATH="$comparison_env/bin:$PATH"
export LD_LIBRARY_PATH="$comparison_env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$project_root/eureka${PYTHONPATH:+:$PYTHONPATH}"
# One GPU, checkpoint playback only. No Qwen server, training, or database updates.
"$comparison_python" -u -m preferences.compare_runs --root "$project_root" --replay-missing "$@"
