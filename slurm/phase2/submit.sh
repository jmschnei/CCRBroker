#!/bin/bash
# Piloto de la Fase 2 (ConfigRoute) en Slurm: generate/run_phase2.py con configs/configroute_pilot.yaml.
#
#   ./slurm/phase2/submit.sh queries     # CPU: datasets (red, token HF para GPQA), muestra de 1 000 consultas y rejilla
#   ./slurm/phase2/submit.sh generate    # GPU: un trabajo por modelo (TP del pool), todas sus configuraciones
#   ./slurm/phase2/submit.sh report      # CPU: REPORT.md con acierto, tokens, cumplimiento y coste proyectado
#   ./slurm/phase2/submit.sh judge-setup # CPU: descarga de los jueces del pool (red, token HF para Llama-3.3)
#   ./slurm/phase2/submit.sh judge       # GPU: un trabajo por juez (tp del pool), tareas abiertas de RUN_DIR
#   ./slurm/phase2/submit.sh judge-merge # CPU: junta los jueces, mide su acuerdo y regenera REPORT.md
#
# Variables: MODELS=small|large|all|"org/a org/b" (por defecto all)   DEPENDENCY=afterok:<jobid>
#            JUDGES="org/a org/b" (por defecto, todos los del pool)   JUDGE_TIME (04:00:00; el juez es reanudable)
#            PARTITION_VLLM (lista de config.sh, sin Blackwell)   REPORT_MEM (32G: enroot descomprime la imagen en memoria)
#            RUN_DIR (data/pilot)   QUERIES_DIR (data/queries_pilot)   PILOT_CFG (configs/configroute_pilot.yaml)
# Requiere el entorno de vLLM y los modelos de la Fase 0 (./slurm/phase0/submit.sh setup).
set -euo pipefail
export REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
source "$REPO_DIR/slurm/llmrb/config.sh"
cd "$REPO_DIR"
mkdir -p outputs/slurm
export MODELS="${MODELS:-all}"
export RUN_DIR="${RUN_DIR:-data/pilot}" QUERIES_DIR="${QUERIES_DIR:-data/queries_pilot}"
export PILOT_CFG="${PILOT_CFG:-configs/configroute_pilot.yaml}"
dep=(${DEPENDENCY:+--dependency=$DEPENDENCY})

models() { MODELS="$MODELS" bash slurm/phase0/submit.sh list; }
# modelos de la lista `models:` de PILOT_CFG (los demás no tienen configuraciones en RUN_DIR)
# jueces del pool: «nombre tp» (tp 1 si no se indica)
judges() {
    sed -nE 's/^ *- *\{name: *([^, ]+),.*/\1/p' configs/pool_openweights.yaml | while read -r n; do
        tp=$(grep -F "{name: $n," configs/pool_openweights.yaml | sed -nE 's/.*[ ,]tp: *([0-9]+).*/\1/p')
        echo "$n ${tp:-1}"
    done
}
cfg_models() { awk '/^models:/{f=1;next} f&&/^[^ #]/{f=0} f&&/^ *- /{sub(/^ *- */,"");sub(/ *#.*/,"");print}' "$PILOT_CFG"; }

case "${1:-}" in
queries)
    sbatch --parsable --export=ALL --job-name=p2-queries --partition="$PARTITION_CPU" \
        --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=02:00:00 ${dep[@]+"${dep[@]}"} \
        slurm/phase2/job.sbatch queries
    ;;
generate)
    models | while read -r name tp; do
        cfg_models | grep -qxF "$name" || { echo "omitido (no está en $PILOT_CFG): $name" >&2; continue; }
        sbatch --parsable --export=ALL,MODEL="$name" --job-name="p2-${name##*/}" \
            --partition="$PARTITION_VLLM" --gpus="$tp" --nodes=1 --ntasks=1 \
            --cpus-per-task=$((8 * tp)) --mem=$((64 * tp))G --time=12:00:00 ${dep[@]+"${dep[@]}"} \
            slurm/phase2/job.sbatch generate
    done
    ;;
report)
    sbatch --parsable --export=ALL --job-name=p2-report --partition="$PARTITION_CPU" \
        --nodes=1 --ntasks=1 --cpus-per-task=4 --mem="${REPORT_MEM:-32G}" --time=01:00:00 ${dep[@]+"${dep[@]}"} \
        slurm/phase2/job.sbatch report
    ;;
judge-setup)
    sbatch --parsable --export=ALL --job-name=p2-judge-setup --partition="$PARTITION_CPU" \
        --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=06:00:00 ${dep[@]+"${dep[@]}"} \
        slurm/phase2/job.sbatch judge-setup
    ;;
judge)
    judges | while read -r name tp; do
        [ -z "${JUDGES:-}" ] || [[ " $JUDGES " == *" $name "* ]] || continue
        sbatch --parsable --export=ALL,JUDGE="$name" --job-name="p2-judge-${name##*/}" \
            --partition="$PARTITION_VLLM" --gpus="$tp" --nodes=1 --ntasks=1 \
            --cpus-per-task=$((8 * tp)) --mem=$((64 * tp))G --time="${JUDGE_TIME:-04:00:00}" ${dep[@]+"${dep[@]}"} \
            slurm/phase2/job.sbatch judge
    done
    ;;
judge-merge)
    sbatch --parsable --export=ALL --job-name=p2-judge-merge --partition="$PARTITION_CPU" \
        --nodes=1 --ntasks=1 --cpus-per-task=4 --mem="${REPORT_MEM:-32G}" --time=01:00:00 ${dep[@]+"${dep[@]}"} \
        slurm/phase2/job.sbatch judge-merge
    ;;
*)
    sed -n '2,15p' "$0"
    exit 2
    ;;
esac
