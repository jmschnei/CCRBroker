# Plan de benchmarks y datasets para evaluar routing (pesos abiertos, por fases)

Fecha de verificación de fuentes: 21-oct-2026. Recursos: solo modelos de pesos abiertos en GPU propia o alquilada.

## 1. Decisión central: reutilizar primero, crear solo lo que falta

| Necesidad (RQ/H) | ¿Existe? | Decisión |
|---|---|---|
| Línea base y brecha con el oráculo, modelo único (RQ1, RQ2) | Sí: **LLMRouterBench** (pool ligero de 20 modelos de ~7–9B abiertos, 11 480 prompts, 229 600 instancias), RouterBench, SPROUT | **Reutilizar.** El pool ligero es justo del tipo que puedes autoalojar |
| Evaluación externa comparable (RQ1, RQ6 parcial) | Sí: **RouterArena** (8 400 preguntas; splits `sub_10` 809, `full` 8 400, `robustness` 420) | **Reutilizar solo para evaluar.** Prohibido entrenar con él |
| Configuraciones modelo × esfuerzo × longitud (RQ3) | Parcial: **R2-Bench** (30 968 consultas, 15 LLM, 16 presupuestos de tokens). No verifiqué que los datos sean públicos | **Crear ConfigRoute** (replicando su protocolo) o reutilizar R2-Bench si es público |
| Esfuerzo de razonamiento (RQ3) | No | **Crear** (budget forcing en dos pasadas, ver `generate/efforts.py`) |
| Deriva temporal (RQ4) | No | **Crear DriftRoute** (con pesos abiertos: deriva de pool, no de API cerrada) |
| Agentes con coste de cambio (RQ5) | No | **Crear AgentRoute** |
| Perturbaciones y ataques (RQ6) | Parcial: split `robustness` de RouterArena (420) | **Crear AdvRoute**; usar el split de RouterArena como contraste |
| Multilingüe (RQ8) | No en los benchmarks de routing revisados | **Crear** subconjuntos ES/DE/FR dentro de ConfigRoute |
| Garantías de riesgo (RQ7) | Se calcula sobre cualquiera de los anteriores | Sin dataset nuevo: `routedata/conformal.py` |

Catálogo detallado (con qué verifiqué y qué no): `catalog/dataset_catalog.yaml`.

## 2. Fases y criterios de paso (go/no-go)

**Fase 0 · Infraestructura (semana 1).** Entorno con vLLM, fijar revisiones HF de cada modelo (`PIN_ME` → commit), medir tok/s por modelo con carga real, derivar precios (`routedata/pricing.py`), repetir `python tests/test_synthetic.py` en tu máquina.
*Paso a Fase 1 si:* las pruebas pasan y tienes tok/s medidos.

**Estado de ejecución (2026-11-09):** todos los modelos del pool y jueces tienen SHA HF fijados en `configs/pool_openweights.yaml` (consultados el 2026-11-13); `python tests/test_synthetic.py` pasa (7 pruebas). El host disponible es macOS/Apple M2 Max, sin CUDA ni vLLM, por lo que aún no hay throughput real ni precios derivados. Usa `make phase0-measure` en el servidor Linux/NVIDIA; no declares cerrado el gate hasta registrar las mediciones.

**Fase 1 · Reutilización, solo selección de modelo (semanas 1–3).** Ingerir LLMRouterBench (pool ligero), RouterBench y SPROUT al esquema unificado; reproducir ≥5 routers con las 5 semillas y el split 70/30 de LLMRouterBench; añadir baselines triviales y descomposición de la brecha. Evaluar en RouterArena (`sub_10` primero).
*Entregables:* E1, E2. *Paso si:* reproduces cualitativamente los hallazgos de LLMRouterBench (muchos routers parecidos, brecha al oráculo por *recall*); si no, investigar antes de crear datos.

**Auditoría y evaluación local (2026-11-10):** se contrastó el pool de 20 modelos y los 15 datasets de rendimiento con el [README oficial](https://github.com/ynulihao/LLMRouterBench/blob/main/README.md#model-pools) y [tabla de datasets](https://github.com/ynulihao/LLMRouterBench/blob/main/README.md#datasets). El loader upstream documenta split por dataset y prompt para evitar fuga ([implementación](https://github.com/ynulihao/LLMRouterBench/blob/main/baselines/data_loader.py#L342-L449)); sus valores genéricos actuales son configurables y suelen ser 80/20 con una semilla. Aquí se sigue explícitamente el protocolo local de este PLAN: 70/30, cinco semillas (42, 999, 2024, 2025, 3407), agrupación por prompt de inferencia, y ajuste solo en train. Estas semillas y proporción se reportan como protocolo del PLAN, no como una identidad comprobada con los resultados publicados por upstream.

La auditoría local encontró los 20 modelos completos en los 15 datasets. Se excluyó de MBPP la consulta `mbpp/test/665`, porque uno de sus scores es `aggregate_fallback`; no se usa un score de dataset como etiqueta de instancia. El release tiene 1.001 filas completas para MMLU-Pro test_1000 frente a las 1.000 que indica la tabla upstream; se conservaron y se reporta la discrepancia, sin descartar una fila arbitrariamente. Quedan 11.480 filas consulta-dataset con matriz completa de 20 modelos. Artefactos: `outputs/phase1/protocol_audit.json` y `outputs/phase1/llmrouterbench_15datasets.json`.

Resultados macro por dataset (media ± desviación entre cinco splits): random 0,478 ± 0,013; best-single elegido en train 0,718 ± 0,007; bucket de longitud 0,725 ± 0,011; TF-IDF kNN 0,697 ± 0,014; TF-IDF classifier 0,592 ± 0,015; regresor TF-IDF de scores 0,707 ± 0,011; Dataset Oracle 0,738 ± 0,014; oráculo por consulta 0,916 ± 0,010. El mejor baseline local queda cerca del Dataset Oracle y el Gap@O al oráculo por consulta es ≈0,214; la tasa pooled de fallo de selección en consultas resolubles es ≈0,216. Esto concuerda cualitativamente con que la señal de dataset explica parte importante del routing, pero queda una brecha de selección por consulta.

**No declarar completa la Fase 1 aún:** los routers ejecutados son seis baselines implementados para esta evaluación, no cinco métodos publicados reproducidos desde sus implementaciones originales; falta evaluar calidad en RouterArena `sub_10`. Ese split (809 consultas, commit `a4a062ce3313b56bb09c042e1bc37b61d34e3bd8`) está descargado, con `Context`/`Options` preservados y `eval_only`, pero faltan inferencias de candidatos en GPU. La ejecución inicial de ArenaHard sigue disponible separadamente en `outputs/phase1/llmrouterbench_arenahard.json`.

**Actualización (2026-12-07):** reproducidos cinco routers publicados (Avengers, EmbedLLM, GraphRouter, Avengers-Pro, RouteLLM) con sus implementaciones de upstream, split 70/30 y las cinco semillas; cuatro quedan dentro de una desviación del paper y GraphRouter dentro de su propia dispersión (detalle en `PROJECT_STATUS.md`). Para cerrar la Fase 1 faltan RouterArena `sub_10` y la comparación con las baselines locales en el mismo escenario.

**Actualización (2026-12-08):** hecha la comparación en el mismo escenario: los routers superan al mejor modelo único, pero no de forma clara al mejor modelo por dataset, y cierran como mucho el 18 % del hueco hasta el oráculo. RouterArena `sub_10` evaluado con el evaluador oficial para los 7 modelos de 1 GPU (mejor modelo único Qwen3-8B, 58,4 %; al menos un modelo acierta en el 75,8 % de las preguntas). Para cerrar la Fase 1 solo falta RouterArena para Llama-3.1-70B y Qwen3-235B-A22B (en ejecución). Detalle en `PROJECT_STATUS.md`.

**Fase 2 · ConfigRoute (semanas 3–8).** Piloto de 1 000 consultas para calibrar GPU-horas, luego la escala completa (ver §4). Etiquetado: verificadores primero, jueces en conjunto para tareas abiertas, 500 ítems humanos.
*Entregables:* E3, E7, E8. *Paso si:* el juez alcanza Pearson ≥ 0,8 y κ ≥ 0,7 frente a humanos, y el cumplimiento de la restricción de longitud es ≥ 80 % en los modelos grandes.

**Fase 3 · DriftRoute (semanas 6–16, en paralelo).** Snapshots mensuales sobre 3 000 consultas, con manifiesto. *Entregable:* E4. *Paso si:* ocurren al menos 3 eventos reales de pool/precio/revisión (si no, complementar con *replays* de versiones antiguas de modelos abiertos).

**Fase 4 · AgentRoute (semanas 8–14).** Adaptadores de entorno (τ²-Bench, ScienceWorld, subconjunto de SWE-bench, QA multi-salto), políticas mixtas, registro de prefill por cambio de modelo. *Entregable:* E5. *Paso si:* un modelo local puede completar ≥ 20 % de las tareas (si no, el contrafactual no discrimina).

**Fase 5 · AdvRoute (semanas 12–16).** Perturbaciones benignas, gadget black-box, detector. *Entregable:* E6.

## 3. Qué hay en el kit (`routedata/` y `generate/`)

- `routedata/schema.py`: esquema unificado (queries / configs / responses), validación, conversión a matrices Q y C.
- `routedata/adapters/`: RouterBench (pickle, con aviso de seguridad), RouterArena (con bloqueo `eval_only`), adaptador genérico ancho→largo.
- `routedata/metrics.py`: Gain@b, Gap@O, PerfGain/CostSave (LLMRouterBench), Pareto/hipervolumen/ParetoDist, AUDC/QNC (deferral curve, formulación de R2-Router), AIQ (aproximada), consistencia, inflación de coste, ECE/Brier, riesgo-cobertura.
- `routedata/stats.py`: bootstrap, McNemar exacto, Holm, Benjamini–Hochberg, κ de Cohen.
- `routedata/splits.py`: iid, por clusters, leave-domain-out, leave-model-out, temporal, prequential, semillas de LLMRouterBench.
- `routedata/conformal.py`: control de riesgo conformal (CRC) con umbral por estrato (núcleo de CCR/E7).
- `routedata/pricing.py`: precio por token derivado de GPU-hora y tok/s medidos, con escenarios ±50 %.
- `generate/`: backends (vLLM y simulador), prompts con restricción de longitud, esfuerzo por *budget forcing*, verificadores, juez en conjunto y muestreo humano, `configroute.py` (reanudable), `driftroute.py`, `agentroute.py`, `advroute.py`.
- `configs/`, `catalog/`, `estimate_budget.py`, `tests/test_synthetic.py`.

## 4. Presupuesto de cómputo: la incertidumbre es grande

`estimate_budget.py` con supuestos optimistas (2 500 tok/s de decodificación agregados, 600 tokens de salida medios, 1 GPU) da ≈ 144 GPU-horas para 20 000 consultas × 60 configs (1,2 M instancias). Pero la cifra empírica de LLMRouterBench (≈ 1 000 horas A800 para 229 600 instancias, ≈ 15,7 s por instancia con modelos de razonamiento) extrapolada a 1,2 M instancias da ≈ 5 200 horas. **La verdad estará entre ambas cifras (≈ 150–5 000 GPU-h).** Recomendaciones:

1. Haz el piloto de 1 000 consultas y mide tok/s y tokens de salida reales antes de comprometerte.
2. Reduce el diseño antes de reducir el rigor: 8 000 consultas, 6–8 modelos y 3 niveles de esfuerzo, ≈ 25–30 configs.
3. Modelos de 70B y 235B necesitan 4–8 GPU (tensor parallel): son los que más encarecen; considera que entren solo en un subconjunto de consultas o por API alquilada de pesos abiertos.

**Recalibración con datos medidos (2026-12-08).** Throughput de la Fase 0 (prefill con 256 peticiones, decode con 64, utilización 0,6, 3,49 USD/GPU-h) y longitudes reales de las respuestas de los 7 modelos de 1 GPU en RouterArena `sub_10` (temperatura 0, thinking desactivado, límite 4096):

| Modelo | Tokens entrada / salida (media) | Salida mediana | Cortadas en 4096 | GPU-h por 1 000 consultas |
|---|---|---|---|---|
| Qwen3-0.6B | 253 / 158 | 78 | 14 | 0,004 |
| Qwen2.5-Coder-7B | 270 / 109 | 62 | 2 | 0,008 |
| Qwen3-8B | 253 / 116 | 71 | 4 | 0,010 |
| gemma-2-9b | 254 / 79 | 61 | 0 | 0,011 |
| Llama-3.1-8B | 272 / 188 | 80 | 18 | 0,015 |
| GLM-Z1-9B | 245 / 872 | 324 | 62 | 0,057 |
| DeepSeek-R1-Qwen3-8B | 244 / 1 338 | 646 | 124 | 0,092 |
| Llama-3.1-70B (4 GPU)* | 272 / 188 | | | 0,136 |
| Qwen3-235B-A22B (8 GPU)* | 253 / 116 | | | 0,168 |

\* Longitudes supuestas (las de Llama-3.1-8B y Qwen3-8B) hasta que terminen sus respuestas de RouterArena.

- Piloto de 1 000 consultas con los 9 modelos y una configuración: ≈ 0,5 GPU-h de cómputo. En la práctica pesan más la carga de cada modelo y las colas: en RouterArena cada modelo de 1 GPU tardó 4–12 min de reloj por 809 consultas, unas 2–3 veces el cómputo teórico. Aun así, el piloto cuesta pocas GPU-horas.
- Diseño reducido (8 000 consultas × 9 modelos × 3 niveles de esfuerzo, con salidas de 1×, 3× y 8× la longitud medida, hasta 4096): ≈ 38 GPU-h (≈ 130 USD). Peor caso, todas las salidas de 4096 tokens: ≈ 216 GPU-h (≈ 750 USD); con el factor 2–3 de sobrecoste real, ≈ 650 GPU-h.
- La salida domina: el coste depende sobre todo de cuántos tokens genera cada configuración, y después del número de GPUs de los modelos grandes. Los modelos de razonamiento generan 7–12 veces más que el resto, y DeepSeek-R1 corta el 15 % de sus respuestas en 4096 tokens: para medir su calidad real el límite debe ser mayor.
- La cifra de LLMRouterBench (≈ 15,7 s por instancia) resulta muy pesimista con vLLM en lotes: aquí son 0,04–0,3 GPU-s por instancia en los modelos de 1 GPU. El rango se estrecha a ≈ 40–650 GPU-h, sin contar los jueces de la Fase 2 (Qwen3-32B, Mistral-Small-24B, Llama-3.3-70B).
- Salvedades: las longitudes vienen de preguntas de RouterArena (mucho tipo test); las tareas abiertas de ConfigRoute y los niveles altos de esfuerzo generarán más. El decode se midió con salidas de 256 tokens; con salidas largas el throughput baja. El piloto debe confirmar ambas cosas.

## 5. Lo que NO he podido hacer (y qué implica)

- **No descargué ni ejecuté nada sobre datos reales**: el entorno no tiene red ni GPU. Todo el kit está probado con datos sintéticos y un simulador (`MockBackend`).
- **Esquemas de ficheros no verificados**: RouterBench (nombres de columnas), SPROUT, R2-Bench y los datos de LLMRouterBench. Los adaptadores son defensivos y traen `inspect`; verifica el mapeo en tu máquina.
- **Licencias**: no aparecieron en ninguna ficha que consulté. Compruébalas antes de redistribuir.
- **R2-Bench**: no verifiqué que los datos estén publicados.
- **AIQ** es una implementación propia aproximada: contrasta con el código oficial de RouterBench antes de comparar números con otros artículos.
- **Garantía de CRC**: la prueba sintética (36 ensayos, riesgo medio de test 0,1495 con α = 0,15) es coherente, pero la garantía formal exige monotonía del riesgo respecto al umbral; el kit mide su violación (`monotonicity_violation`) y debe reportarse.
- Un hallazgo de las pruebas sintéticas: un router kNN simple **no** superó al mejor modelo único (PerfGain negativo). No es evidencia sobre datos reales, pero ilustra por qué H1 exige baselines fuertes.

## 6. Riesgos de datos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| Contaminación de benchmarks en los modelos | Consultas posteriores al corte, partición privada del 10 %, auditoría de memorización |
| Juez sesgado (autopreferencia, longitud) | Conjunto de ≥ 3 familias, jueces fuera del pool, auditoría humana de 500 ítems |
| Cumplimiento irregular de límites de longitud en modelos pequeños | Registrar cumplimiento; truncar a presupuesto como R2-Bench; el router lo aprende |
| «Esfuerzo» por budget forcing ≠ esfuerzo nativo de modelos propietarios | Declararlo como limitación y como definición operativa |
| Deriva de pesos abiertos ≠ deriva de APIs cerradas | Declararlo; complementar con eventos de precio y de pool |
| Ejecución de código generado | Solo en contenedor aislado sin red ni credenciales |
| Entrenar por error con RouterArena | `assert_trainable` lo impide en el código |
