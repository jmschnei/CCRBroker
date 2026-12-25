#!/bin/bash
# RouterArena sub_10 en Slurm (scripts/run_routerarena.py, evaluador oficial).
#
#   ./slurm/arena/submit.sh setup        # CPU: clona RouterArena (commit fijado), su entorno y el dataset
#   ./slurm/arena/submit.sh generate     # GPU: un trabajo por modelo (TP del pool), 809 respuestas cada uno
#   ./slurm/arena/submit.sh candidates   # CPU: evaluador oficial, cada modelo como router de un solo modelo
#
# Variables: MODELS=small|large|all|"org/a org/b"  (como slurm/phase0; por defecto small)
#            DEPENDENCY=afterok:<jobid>   PARTITION_VLLM (por defecto la lista de config.sh, sin Blackwell)
#            candidates: ARENA_MEM (64G), ROUTERARENA_EVAL_WORKERS (8)
# Requiere el entorno de vLLM y los modelos de la Fase 0 (./slurm/phase0/submit.sh setup).
set -euo pipefail
export REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
source "$REPO_DIR/slurm/llmrb/config.sh"
cd "$REPO_DIR"
mkdir -p outputs/slurm
export MODELS="${MODELS:-small}"
dep=(${DEPENDENCY:+--dependency=$DEPENDENCY})

models() { MODELS="$MODELS" bash slurm/phase0/submit.sh list; }

case "${1:-}" in
setup)
    sbatch --parsable --export=ALL --job-name=arena-setup --partition="$PARTITION_CPU" \
        --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=03:00:00 ${dep[@]+"${dep[@]}"} \
        slurm/arena/job.sbatch setup
    ;;
generate)
    models | while read -r name tp; do
        sbatch --parsable --export=ALL,MODEL="$name" --job-name="arena-${name##*/}" \
            --partition="$PARTITION_VLLM" --gpus="$tp" --nodes=1 --ntasks=1 \
            --cpus-per-task=$((8 * tp)) --mem=$((64 * tp))G --time=06:00:00 ${dep[@]+"${dep[@]}"} \
            slurm/arena/job.sbatch generate
    done
    ;;
candidates)
    export ARENA_MODELS="$(models | awk '{print $1}' | paste -sd, -)"
    # ROUTERARENA_EVAL_WORKERS hilos del evaluador (por defecto 8), ~2 GB de pico cada uno
    sbatch --parsable --export=ALL --job-name=arena-candidates --partition="$PARTITION_CPU" \
        --nodes=1 --ntasks=1 --cpus-per-task=8 --mem="${ARENA_MEM:-64G}" --time=08:00:00 ${dep[@]+"${dep[@]}"} \
        slurm/arena/job.sbatch candidates
    ;;
*)
    sed -n '2,11p' "$0"
    exit 2
    ;;
esac
