# Runbook · Fase 2 (ConfigRoute)

Todo el código se ha probado solo con datos sintéticos y un simulador. Los pasos que tocan Hugging Face, vLLM y GPU son **nuevos y sin ejecutar en datos reales**: espera tener que ajustar columnas, parámetros de vLLM o plantillas de chat.

## En el cluster (Slurm)

Preparado el 2026-12-08 sobre lo ya montado para la Fase 0 (`.venv-vllm`, pesos de los 9 modelos descargados). Antes de nada, acepta las condiciones de GPQA (https://huggingface.co/datasets/Idavidrein/gpqa) con la cuenta de Hugging Face cuyo token usa el cluster.

    git pull
    Q=$(./slurm/phase2/submit.sh queries); echo "queries=$Q"
    G=$(DEPENDENCY=afterok:$Q ./slurm/phase2/submit.sh generate | paste -sd: -); echo "generate=$G"
    DEPENDENCY=afterok:$G ./slurm/phase2/submit.sh report

- `queries` (CPU): descarga MMLU-Pro, MATH-500, GPQA-Diamond, HumanEval y Arena-Hard v0.1 (revisiones fijadas salvo GPQA), toma 1 000 consultas según `sources_quota` y escribe en `data/pilot` las consultas y la rejilla completa.
- `generate` (GPU): un trabajo por modelo con todas sus configuraciones; cada uno escribe su propio `responses_<modelo>.jsonl`. Es reanudable: relanzar un modelo continúa donde se quedó.
- `report` (CPU): `data/pilot/REPORT.md`. Las 300 consultas abiertas (Arena-Hard) quedan sin etiqueta hasta pasar por el juez, así que la puerta de etiquetado completo fallará hasta entonces.
- Rejilla del piloto (`configs/configroute_pilot.yaml`): los 9 modelos; `nothink` con presupuestos de 100, 500 y sin límite; y en los 4 modelos con razonamiento, además `think_low` (512), `think_mid` (2048) y `think_high` (8192). En total 39 configuraciones y ≈ 39 000 respuestas.
- Pendiente antes del paso 3 (juez): los jueces se cargan todos a la vez en un mismo proceso, lo que no cabe en GPU (32B + 24B + 70B), y Mistral-Small-3.2 solo publica su tokenizador en formato Mistral. Hay que repartirlos en un trabajo por juez antes de usarlos.

Cambios respecto a la versión anterior de este runbook:
- El presupuesto de longitud («use at most k tokens») va solo en el prompt; la generación ya no se corta en k tokens, para que el cumplimiento se mida y no se imponga.
- Budget forcing corregido: si el modelo termina de razonar dentro del presupuesto, se guarda su respuesta (antes se guardaba solo el razonamiento). Si se corta, se continúa el mismo turno del asistente. La respuesta guardada es lo que sigue a `</think>`.
- DeepSeek-R1-0528-Qwen3-8B y GLM-Z1-9B razonan siempre: sus plantillas ignoran `enable_thinking`. Para `nothink` se fuerza un bloque de razonamiento vacío (`always_thinks` en el pool).

## Paso 0 · Comprobaciones previas (≈ 1 h)
1. `python tests/test_synthetic.py && python tests/test_phase2.py` (deben pasar 7 + 5 pruebas).
2. En `configs/pool_openweights.yaml`: revisiones ya fijadas, `tp` y `gpu.usd_per_hour` (3,49, H100) ya ajustados; los modelos del piloto se eligen en `models` de `configs/configroute_pilot.yaml` (por defecto, los 9).
3. `python -m generate.build_queries inspect mmlu_pro` (y `math500`, `gpqa_diamond`, `humaneval`): compara columnas con `SOURCES` en `generate/build_queries.py` y corrige. GPQA requiere aceptar condiciones en HF; verifica licencias.
4. Comprueba que el chat template de tus modelos admite `enable_thinking` (familia Qwen3) o define cómo activar/desactivar el razonamiento en los demás. Los modelos sin modo thinking solo reciben `nothink`.

## Paso 1 · Consultas del piloto
    python -m generate.run_phase2 build-queries --cfg configs/configroute_pilot.yaml --out data/queries
    python -m generate.run_phase2 prepare --pool configs/pool_openweights.yaml --cfg configs/configroute_pilot.yaml --queries data/queries --out data/pilot
Las consultas abiertas vienen de Arena-Hard v0.1 (`arena_hard` en `sources_quota`). Con `--open-ended abiertas.jsonl` se pueden añadir otras; deben seguir el esquema `queries` (`routedata/schema.py`; `meta.task_type = "open"`, `answer` = referencia).

## Paso 2 · Piloto (≈ 1 000 consultas)
    python -m generate.run_phase2 pilot --pool configs/pool_openweights.yaml --cfg configs/configroute_pilot.yaml --queries data/queries --out data/pilot [--models <modelo>]
Es reanudable: si se corta, repite el mismo comando. Qué vigilar en el log: truncados masivos (sube `max_model_len` o presupuesto), respuestas sin «Final answer:» (el verificador las puntúa 0: revisa la plantilla de prompt antes de culpar al modelo).

## Paso 3 · Etiquetas del juez y auditoría humana
    python -m generate.run_phase2 judge --run-dir data/pilot --pool configs/pool_openweights.yaml
    python -m generate.run_phase2 audit-export --run-dir data/pilot --n 150
Reparte `data/pilot/audit/audit_sheet.csv` (ciega: sin modelo ni nota del juez) a **dos anotadores**; rellenan `human_score_a/b` (0–1) y:
    python -m generate.run_phase2 audit-import --run-dir data/pilot --sheet <hoja_rellenada.csv>
Guarda `audit_key_PRIVATE.csv` fuera del alcance de los anotadores. Las etiquetas humanas prevalecen sobre las del juez.
Jueces: pon en `pool.judges` modelos de familias distintas y, a ser posible, fuera del pool evaluado; en el `judge` real fija revisiones concretas (el CLI usa `main` por defecto: cámbialo).

## Paso 4 · Informe y decisión
    python -m generate.run_phase2 report --run-dir data/pilot --pool configs/pool_openweights.yaml --cfg configs/configroute_pilot.yaml --n-full 8000
Genera `REPORT.md`: acierto, tokens, truncados, cumplimiento de longitud, tok/s agregado y **GPU-horas y USD proyectados** por configuración, más las puertas de paso.

### Puertas de la Fase 2 (de `PLAN.md`)
- Juez vs humano: Pearson ≥ 0,8 y κ ≥ 0,7 (κ entre anotadores también; si es bajo, el problema son las instrucciones de anotación, no el juez).
- Cumplimiento de longitud ≥ 80 % en los modelos grandes (si no, el presupuesto no es una palanca fiable).
- Coste proyectado dentro de tu presupuesto. **Si no cabe, reduce primero configuraciones y modelos, no el rigor estadístico.**

### Decisiones que debes tomar tras el piloto
1. **Escala:** punto de partida recomendado, 8 000 consultas (no 20 000); amplía solo si el informe lo permite.
2. **Rejilla:** descarta configuraciones dominadas (mismo acierto, más tokens) antes de la escala completa.
3. **Dificultad empírica:** con las tasas de acierto del piloto usa `assign_empirical_difficulty` para estratificar la muestra completa de forma homogénea entre fuentes.
4. **Multilingüe:** traduce con `generate/multilingual.py` (traductor local fuera del pool), revisa humanamente las marcadas + muestra aleatoria, y añade consultas **nativas** para no medir solo «inglés traducido».
5. **Partición privada del 10 %** para el leaderboard: sepárala antes de generar nada y no la uses para ajustar.

## Paso 5 · Escala completa (tras superar las puertas)
Configuración: `configs/configroute_full.yaml` (decidida el 2026-12-26). Son las 30 configuraciones del piloto 2 sobre 8 000 consultas de 8 fuentes: MMLU-Pro 2 800, MATH completo 2 000, GPQA extended 546, HumanEval 164, MBPP 500, BBH 986, Arena-Hard v0.1 500 y v2.0 en inglés 504. Se aparta un 10 % de cada fuente como partición privada (`eval_only`) al construir las consultas. El juez va por parejas contra gemma-2-9b y juzga todas las tareas abiertas. La auditoría humana es de 500 comparaciones. Mantén `run_id` y revisiones fijos; cualquier cambio de revisión pertenece a DriftRoute, no a ConfigRoute.

    export PILOT_CFG=configs/configroute_full.yaml RUN_DIR=data/full QUERIES_DIR=data/queries_full
    Q=$(./slurm/phase2/submit.sh queries)                                     # consultas, partición privada y rejilla
    G=$(DEPENDENCY=afterok:$Q ./slurm/phase2/submit.sh generate | paste -sd: -)
    J=$(DEPENDENCY=afterok:$G JUDGE_TIME=12:00:00 ./slurm/phase2/submit.sh judge | paste -sd: -)
    DEPENDENCY=afterok:$J ./slurm/phase2/submit.sh judge-merge               # acuerdo entre jueces y REPORT.md
    .venv-vllm/bin/python -m generate.run_phase2 audit-export --run-dir $RUN_DIR --cfg $PILOT_CFG

`generate` y `judge` se reanudan: si un trabajo se corta por tiempo, relánzalo con el mismo comando y continúa donde lo dejó. Las consultas con `eval_only=True` se generan y se juzgan como las demás, pero no deben usarse para entrenar ni ajustar routers (`routedata.adapters.base.assert_trainable` lo impide).

## Limitaciones conocidas
- «Esfuerzo» = *budget forcing* en dos pasadas (definición operativa); distinto del esfuerzo nativo de modelos propietarios. Decláralo en el artículo.
- El simulador (`MockBackend`) no representa comportamiento real: las cifras del informe de prueba no significan nada.
- El coste en el piloto sale con precios 0 en `configs`; `report` proyecta GPU-horas y USD con tus parámetros de GPU. Para usar `to_matrices` con coste real, deriva precios por token con `routedata/pricing.py` a partir del tok/s medido y actualiza `configs`.
