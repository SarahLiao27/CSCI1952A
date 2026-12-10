#!/bin/bash
#SBATCH --job-name=eureka
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --output=eureka-%j.out

set -euo pipefail

# Initialize Conda on Oscar
module load miniforge3/25.3.0-3
source "${MAMBA_ROOT_PREFIX}/etc/profile.d/conda.sh"

# Submit from the repository root. Arguments to sbatch override Eureka defaults below.
cd "${SLURM_SUBMIT_DIR:?}"
if [[ ! -f eureka/eureka.py ]]; then
    echo "Run sbatch submit_batch.sh from the Eureka repository root." >&2
    exit 1
fi

IFS=, read -r qwen_gpu training_gpu extra_gpu <<< "${CUDA_VISIBLE_DEVICES:-}"
if [[ -z "$qwen_gpu" || -z "$training_gpu" || -n "$extra_gpu" ]]; then
    echo "Expected two GPUs in CUDA_VISIBLE_DEVICES, got '${CUDA_VISIBLE_DEVICES:-}'." >&2
    exit 1
fi

model=cyankiwi/Qwen3.8-27B-AWQ-INT4
port=${QWEN_PORT:-8000}
base_url="http://127.0.0.1:$port/v1"
server_log="$PWD/vllm-${SLURM_JOB_ID}.log"

# eval "$(conda shell.bash hook)"
conda activate vllm #conda activate eureka-vllm
export PYTHONNOUSERSITE=1
unset PYTHONPATH
if curl -s --max-time 2 "$base_url/models" >/dev/null; then
    echo "Port $port is already serving HTTP on $(hostname). Set QWEN_PORT to another port." >&2
    exit 1
fi

CUDA_VISIBLE_DEVICES="$qwen_gpu" VLLM_USE_FLASHINFER_SAMPLER=0 \
    "$CONDA_PREFIX/bin/vllm" serve "$model" --host 127.0.0.1 --port "$port" \
    --language-model-only --gpu-memory-utilization 0.97 \
    --max-model-len 8192 --max-num-seqs 1 --enforce-eager \
    >"$server_log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Waiting for Qwen on $(hostname), GPU $qwen_gpu. Server log: $server_log"
deadline=$((SECONDS + 900))
until curl -fsS --max-time 2 "$base_url/models" >/dev/null 2>&1; do
    if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS >= deadline )); then
        echo "Qwen did not start. See $server_log." >&2
        tail -n 30 "$server_log" >&2
        exit 1
    fi
    sleep 5
done

conda activate eureka
export EUREKA_PREFERENCE_DIR="${EUREKA_PREFERENCE_DIR:-$PWD/preference-data}"
echo "If preferences are enabled, training waits at the configured boundaries."
echo "Review from a separate VS Code terminal on Oscar (same shared filesystem):"
echo "  cd $PWD/eureka"
echo "  python -m preferences.server --data $EUREKA_PREFERENCE_DIR --port 8765"
echo "Forward port 8765 from that VS Code session and open it in your browser."
echo "Waiting retains this GPU allocation and counts against Slurm walltime."
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="$training_gpu"
# Each child sees one CUDA device. Start camera playback with ordinal 0.
export EUREKA_GRAPHICS_DEVICE_ID="${EUREKA_GRAPHICS_DEVICE_ID:-0}"
cd eureka
echo "Starting Eureka on GPU $training_gpu"
python -c 'import isaacgym'
# python -u eureka.py env=humanoid sample=8 iteration=5 max_iterations=1000 \
#     capture_video=False llm_max_tokens=1024 \
#     max_parallel_training=4 num_eval=3 \
#     preferences.mode=every_n preferences.every_n=1 \
#     preferences.include_previous_winner=true \
#     preferences.max_candidates=3 \
#     "model=$model" "llm_base_url=$base_url" "$@"
# python -u eureka.py env=shadow_hand_door_close_inward sample=8 iteration=5 max_iterations=1000 \
#     capture_video=False llm_max_tokens=2048 \
#     max_parallel_training=4 num_eval=3 \
#     preferences.mode=every_n preferences.every_n=1 \
#     preferences.include_previous_winner=true \
#     preferences.max_candidates=3 \
#     preferences.resume_from=eureka/outputs/eureka/2026-12-05_01-28-15/preference_checkpoint_iter3.json \
#     "model=$model" "llm_base_url=$base_url" "$@"

# python -u eureka.py env=humanoid sample=8 iteration=5 max_iterations=1000 \
#     capture_video=False llm_max_tokens=1024 \
#     max_parallel_training=4 num_eval=3 \
#     preferences.mode=none \
#     "model=$model" "llm_base_url=$base_url" "$@"
# python -u eureka.py env=shadow_hand_door_close_inward sample=8 iteration=5 max_iterations=1000 \
#     capture_video=False llm_max_tokens=2048 \
#     max_parallel_training=4 num_eval=3 \
#     preferences.mode=none \
#     "model=$model" "llm_base_url=$base_url" "$@"

# Base Eureka by default. Override with preferences.mode=text for written feedback,
# or preferences.mode=every_n preferences.every_n=1 for pairwise + text.
python -u eureka.py env=humanoid sample=8 iteration=5 max_iterations=1000 \
    capture_video=False llm_max_tokens=2048 max_parallel_training=1 num_eval=3 \
    preferences.mode=none "model=$model" "llm_base_url=$base_url" "$@"
