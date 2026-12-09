#!/bin/bash
# Pasos de la Fase 0 DENTRO del contenedor (los lanza job.sbatch).
#   inner.sh setup     CPU: venv propio con vLLM (.venv-vllm) y descarga de los modelos de MODELS
#   inner.sh measure   GPU: scripts/benchmark_vllm.py para MODEL
set -euo pipefail
source "$REPO_DIR/slurm/llmrb/config.sh"
cd "$REPO_DIR"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
VENV="$REPO_DIR/.venv-vllm"
PY="$VENV/bin/python"

echo "[$(date -Is)] $(hostname) paso=$1 job=${SLURM_JOB_ID:-?} model=${MODEL:-}"

case "$1" in
setup)
    # uv en netscratch (igual que slurm/llmrb/inner.sh setup)
    if ! command -v uv >/dev/null; then
        mkdir -p "$TOOLS_BIN"
        curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$TOOLS_BIN" sh
    fi
    echo "uv: $(command -v uv)  TOOLS_BIN=$TOOLS_BIN"
    uv --version
    [ -x "$PY" ] || uv venv --python 3.12 "$VENV"
    # el proyecto + vLLM (trae su propio torch con CUDA)
    uv pip install --python "$PY" -e ".[vllm]"
    "$PY" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda)"
    uv pip freeze --python "$PY" >outputs/phase0/env_freeze_cluster.txt
    # descarga de los pesos en la revisión fijada (en $HF_HOME, netscratch)
    bash slurm/phase0/submit.sh list | while read -r name tp; do
        echo "--- $name (tp=$tp)"
        "$PY" - "$name" <<'EOF'
import sys, yaml
from huggingface_hub import snapshot_download
name = sys.argv[1]
rev = yaml.safe_load(open("configs/pool_openweights.yaml"))["models"][name]["revision"]
print(snapshot_download(name, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py"]))
EOF
    done
    ;;

measure)
    nvidia-smi --query-gpu=name,memory.total --format=csv
    # pesos ya descargados en `setup`: sin descargas en paralelo sobre la caché compartida de HF
    export HF_HUB_OFFLINE=1
    slug="${MODEL//\//__}"
    "$PY" scripts/benchmark_vllm.py --model "$MODEL" \
        --gpu-usd-hour "$GPU_USD_H" --gpu-price-source "$GPU_PRICE_SOURCE" \
        --output "outputs/phase0/throughput/${slug}.jsonl"
    ;;

*)
    echo "paso desconocido: $1" >&2
    exit 2
    ;;
esac
echo "[$(date -Is)] fin paso=$1"
