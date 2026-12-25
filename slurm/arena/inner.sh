#!/bin/bash
# Pasos de RouterArena DENTRO del contenedor (los lanza job.sbatch).
#   inner.sh setup        CPU: checkout de RouterArena, `uv sync` y preparación del dataset (red)
#   inner.sh generate     GPU: respuestas de MODEL a sub_10 (caché reanudable por modelo)
#   inner.sh candidates   CPU: evaluador oficial para cada modelo de ARENA_MODELS
set -euo pipefail
source "$REPO_DIR/slurm/llmrb/config.sh"
cd "$REPO_DIR"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
# vLLM: arrancar el motor con spawn (como scripts/benchmark_vllm.py)
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PY="$REPO_DIR/.venv-vllm/bin/python"
[ -x "$PY" ] || { echo "falta .venv-vllm: ejecuta antes ./slurm/phase0/submit.sh setup" >&2; exit 1; }
# uv en netscratch (lo instala `./slurm/llmrb/submit.sh setup`; si falta, se instala aquí)
if ! command -v uv >/dev/null; then
    mkdir -p "$TOOLS_BIN"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$TOOLS_BIN" sh
fi

echo "[$(date -Is)] $(hostname) paso=$1 job=${SLURM_JOB_ID:-?} model=${MODEL:-} models=${ARENA_MODELS:-}"

case "$1" in
setup)
    "$PY" scripts/run_routerarena.py setup
    ;;

generate)
    nvidia-smi --query-gpu=name,memory.total --format=csv
    # pesos descargados en el setup de la Fase 0
    export HF_HUB_OFFLINE=1
    "$PY" scripts/run_routerarena.py generate --backend vllm --models "$MODEL"
    ;;

candidates)
    "$PY" scripts/run_routerarena.py candidates --backend vllm --models "$ARENA_MODELS"
    ;;

*)
    echo "paso desconocido: $1" >&2
    exit 2
    ;;
esac
echo "[$(date -Is)] fin paso=$1"
