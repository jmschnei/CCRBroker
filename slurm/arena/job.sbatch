#!/bin/bash
# Envoltorio: ejecuta un paso de slurm/arena/inner.sh dentro del contenedor (pyxis/enroot).
# No lanzar directamente: usar slurm/arena/submit.sh.
#SBATCH --output=outputs/slurm/%x-%j.out
set -euo pipefail
source "$REPO_DIR/slurm/llmrb/config.sh"

srun -K \
    --container-image="$IMAGE" \
    --container-mounts="$CONTAINER_MOUNTS" \
    --container-workdir="$REPO_DIR" \
    bash "$REPO_DIR/slurm/arena/inner.sh" "$@"
