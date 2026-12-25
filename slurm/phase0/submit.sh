#!/bin/bash
# Fase 0 en Slurm: throughput de vLLM por modelo del pool (scripts/benchmark_vllm.py).
#
#   ./slurm/phase0/submit.sh setup               # CPU: venv con vLLM + descarga de los modelos
#   ./slurm/phase0/submit.sh measure             # GPU: un trabajo por modelo (array), TP del pool
#   ./slurm/phase0/submit.sh collect             # en el login: junta los resultados en throughput.jsonl
#
# Variables: MODELS=small|large|all|"org/a org/b"  (small = los 7 modelos con tp=1; por defecto)
#            PARTITION_MEASURE=H100  (una sola partición: tok/s de GPUs distintas no son comparables)
#            GPU_USD_H=3.49  GPU_PRICE_SOURCE="..."  (precio por GPU-hora: solo escala los USD/Mtok;
#            `collect` recalcula los precios con estos valores sin volver a medir)
#            HF_TOKEN  (necesario para los modelos con acceso restringido: Llama y Gemma)
set -euo pipefail
export REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}"
source "$REPO_DIR/slurm/llmrb/config.sh"
cd "$REPO_DIR"
mkdir -p outputs/slurm outputs/phase0/throughput
export MODELS="${MODELS:-small}"
# H100 SXM 80GB bajo demanda, 1 GPU (consultado el 2026-12-07; la página no lleva fecha)
export GPU_USD_H="${GPU_USD_H:-3.49}"
export GPU_PRICE_SOURCE="${GPU_PRICE_SOURCE:-https://jarvislabs.ai/pricing (H100 SXM 80GB on-demand, consultado 2026-12-07)}"
PARTITION_MEASURE="${PARTITION_MEASURE:-H100}"

# lista de modelos y su TP, leída del pool (sin dependencias: solo python3 del sistema + yaml simple)
model_list() {
    python3 - "$MODELS" <<'EOF'
import re, sys
sel = sys.argv[1]
rows = []
for line in open("configs/pool_openweights.yaml"):
    m = re.match(r"\s+([\w./-]+):\s*\{.*\btp:\s*(\d+)", line)
    if m:
        rows.append((m.group(1), int(m.group(2))))
if sel == "small":
    rows = [r for r in rows if r[1] == 1]
elif sel == "large":
    rows = [r for r in rows if r[1] > 1]
elif sel != "all":
    want = sel.split()
    rows = [r for r in rows if r[0] in want]
for name, tp in rows:
    print(name, tp)
EOF
}

case "${1:-}" in
setup)
    sbatch --parsable --export=ALL --job-name=phase0-setup --partition="$PARTITION_CPU" \
        --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=06:00:00 \
        slurm/phase0/job.sbatch setup
    ;;
measure)
    # un sbatch por modelo: cada uno pide tantas GPUs como su TP
    model_list | while read -r name tp; do
        sbatch --parsable --export=ALL,MODEL="$name" --job-name="phase0-${name##*/}" \
            --partition="$PARTITION_MEASURE" --gpus="$tp" --nodes=1 --ntasks=1 \
            --cpus-per-task=$((8 * tp)) --mem=$((64 * tp))G --time=02:00:00 \
            ${DEPENDENCY:+--dependency=$DEPENDENCY} \
            slurm/phase0/job.sbatch measure
    done
    ;;
collect)
    # solo mediciones del método v2 (las anteriores dividían entrada y salida por el mismo tiempo)
    cat outputs/phase0/throughput/*.jsonl | grep '"method": "v2' >outputs/phase0/throughput.jsonl
    python3 - <<'EOF'
import json, os
# precios recalculados con GPU_USD_H / GPU_PRICE_SOURCE (misma fórmula que routedata/pricing.py)
usd_h, source = float(os.environ["GPU_USD_H"]), os.environ["GPU_PRICE_SOURCE"]
def prices(lv, n_gpus, util):
    usd_s = usd_h * n_gpus / 3600.0 / util
    i, o = usd_s / lv["prefill_tokens_per_second"] * 1e6, usd_s / lv["decode_tokens_per_second"] * 1e6
    return {"usd_per_million_input_tokens": i, "usd_per_million_output_tokens": o,
            "scenarios_minus_50_percent": {"input": i * 0.5, "output": o * 0.5},
            "scenarios_plus_50_percent": {"input": i * 1.5, "output": o * 1.5}}
records = []
for line in open("outputs/phase0/throughput.jsonl"):
    r = json.loads(line)
    util = r["gpu_cost"]["utilization"]
    for lv in r["benchmark"]["levels"]:
        lv["prices"] = prices(lv, r["gpu_count"], util)
    r["gpu_cost"] = {"usd_per_gpu_hour": usd_h, "source": source, "utilization": util,
                     **r["benchmark"]["levels"][-1]["prices"]}
    records.append(r)
with open("outputs/phase0/throughput.jsonl", "w") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"precio: {usd_h} USD/GPU-h ({source}); utilización {util}")
print(f"{'modelo':42} {'GPU':30} {'conc':>5} {'prefill tok/s':>14} {'decode tok/s':>13} {'USD/Mtok in':>12} {'out':>7}")
for r in records:
    gpu = f"{r['gpu_count']}x{r['hardware'][0]}"
    for lv in r["benchmark"]["levels"]:
        p = lv["prices"]
        print(f"{r['model']:42} {gpu:30} {lv['concurrency']:5d} "
              f"{lv['prefill_tokens_per_second']:14.0f} {lv['decode_tokens_per_second']:13.0f} "
              f"{p['usd_per_million_input_tokens']:12.3f} {p['usd_per_million_output_tokens']:7.3f}")
EOF
    ;;
list)
    model_list
    ;;
*)
    sed -n '2,12p' "$0"
    exit 2
    ;;
esac
