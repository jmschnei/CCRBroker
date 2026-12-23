#!/bin/bash
# Pasos del piloto de la Fase 2 DENTRO del contenedor (los lanza job.sbatch).
#   inner.sh queries    CPU: consultas de HF (revisiones fijadas) y rejilla completa en RUN_DIR
#   inner.sh generate   GPU: todas las configuraciones de MODEL (reanudable: repetir continúa)
#   inner.sh report     CPU: RUN_DIR/REPORT.md
#   inner.sh judge-setup  CPU: descarga de los jueces del pool (revisión fijada)
#   inner.sh judge        GPU: puntuaciones del juez JUDGE en RUN_DIR/judge_scores_<juez>.jsonl
#   inner.sh judge-merge  CPU: labels_judge.jsonl + judge_agreement.json y REPORT.md
set -euo pipefail
source "$REPO_DIR/slurm/llmrb/config.sh"
cd "$REPO_DIR"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
PY="$REPO_DIR/.venv-vllm/bin/python"
[ -x "$PY" ] || { echo "falta .venv-vllm: ejecuta antes ./slurm/phase0/submit.sh setup" >&2; exit 1; }
POOL=configs/pool_openweights.yaml
common=(--pool "$POOL" --cfg "$PILOT_CFG" --queries "$QUERIES_DIR" --out "$RUN_DIR")

echo "[$(date -Is)] $(hostname) paso=$1 job=${SLURM_JOB_ID:-?} model=${MODEL:-}${JUDGE:+ judge=$JUDGE} run=$RUN_DIR"

case "$1" in
queries)
    if ! command -v uv >/dev/null; then
        mkdir -p "$TOOLS_BIN"
        curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$TOOLS_BIN" sh
    fi
    "$PY" -c "import datasets" 2>/dev/null || uv pip install --python "$PY" "datasets>=2.16,<4.0"
    # GPQA es de acceso restringido: acepta sus condiciones en Hugging Face con la cuenta del token
    "$PY" -m generate.run_phase2 build-queries --cfg "$PILOT_CFG" --out "$QUERIES_DIR"
    "$PY" -m generate.run_phase2 prepare "${common[@]}"
    ;;

generate)
    nvidia-smi --query-gpu=name,memory.total --format=csv
    export HF_HUB_OFFLINE=1
    # los verificadores de código ejecutan las respuestas de HumanEval: solo dentro del contenedor
    "$PY" -m generate.run_phase2 pilot "${common[@]}" --models "$MODEL"
    ;;

report)
    "$PY" -m generate.run_phase2 report --run-dir "$RUN_DIR" --pool "$POOL" --cfg "$PILOT_CFG"
    ;;

judge-setup)
    # Llama-3.3 es de acceso restringido: acepta su licencia en Hugging Face con la cuenta del token
    "$PY" - <<'EOF'
import yaml
from huggingface_hub import snapshot_download
default = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py"]
for j in yaml.safe_load(open("configs/pool_openweights.yaml"))["judges"]:
    print("---", j["name"], flush=True)
    print(snapshot_download(j["name"], revision=j["revision"], allow_patterns=j.get("download") or default))
EOF
    ;;

judge)
    nvidia-smi --query-gpu=name,memory.total --format=csv
    export HF_HUB_OFFLINE=1
    "$PY" -m generate.run_phase2 judge --run-dir "$RUN_DIR" --pool "$POOL" --cfg "$PILOT_CFG" --judge "$JUDGE"
    ;;

judge-merge)
    "$PY" -m generate.run_phase2 judge-merge --run-dir "$RUN_DIR" --cfg "$PILOT_CFG"
    "$PY" -m generate.run_phase2 report --run-dir "$RUN_DIR" --pool "$POOL" --cfg "$PILOT_CFG"
    ;;

*)
    echo "paso desconocido: $1" >&2
    exit 2
    ;;
esac
echo "[$(date -Is)] fin paso=$1"
