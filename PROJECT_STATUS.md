# Estado del Proyecto: Routedata

**Fecha de verificación:** 2026-12-08
**Estado:** ✅ Ingestión validada, evaluación local de Fase 1 ejecutada y 5 routers publicados de LLMRouterBench reproducidos con 5 semillas (cluster Pegasus). ✅ Fase 0 medida para los 9 modelos del pool. ✅ RouterArena `sub_10` con el evaluador oficial para los 9 modelos del pool como routers de un solo modelo. ✅ Routers comparados con puntos de referencia en su mismo escenario. ✅ Piloto de la Fase 2 ejecutado (muestra incompleta por un fallo ya corregido; pendiente: juez y anomalía de Qwen3 con thinking).

## Resumen

- Esquema de ingesta normalizado para RouterBench, SPROUT y LLMRouterBench.
- Dataset unificado regenerado; sus recuentos se contrastan con `manifest.json`.
- Paquete `routedata.agents` contiene seis agentes baseline.
- La evaluación local aporta evidencia preliminar para Fase 1, pero no completa sus entregables externos ni demuestra las puertas de las fases posteriores de `PLAN.md`.

## Fase 1 · Auditoría y evaluación multiset

- ✅ Auditoría de los 20 modelos oficiales y 15 datasets de rendimiento; 11.480 filas completas consulta-dataset en matriz compartida de 20 candidatos.
- ✅ Ejecutados seis routers/baselines locales en cinco splits prompt-level 70/30 con las semillas del PLAN; cada router se ajusta solo con train. No son implementaciones reproducidas de cinco routers publicados.
- Calidad macro por dataset, media ± desviación entre semillas: random 0,478 ± 0,013; best-single 0,718 ± 0,007; length-bucket 0,725 ± 0,011; TF-IDF kNN 0,697 ± 0,014; TF-IDF classifier 0,592 ± 0,015; regresor TF-IDF 0,707 ± 0,011; Dataset Oracle 0,738 ± 0,014; oráculo por consulta 0,916 ± 0,010.
- La brecha entre el mejor baseline y Dataset Oracle es pequeña (~0,013); el gap al oráculo por consulta permanece (~0,214). Recall-failure pooled entre consultas resolubles: ~0,216. Compatible cualitativamente con el hallazgo del PLAN, pero no es reproducción bibliográfica completa.
- Auditoría detectó un score agregado para `mbpp/test/665`, excluido del análisis completo, y 1.001 consultas MMLU-Pro test_1000 frente a las 1.000 de la tabla oficial; la diferencia se conserva y documenta.
- Artefactos: `outputs/phase1/protocol_audit.json` y `outputs/phase1/llmrouterbench_15datasets.json`. El experimento anterior de ArenaHard queda en `outputs/phase1/llmrouterbench_arenahard.json` como piloto aparte.
- Split contrastado con el loader upstream: por dataset y prompt, sin fuga entre train/test. Este trabajo usa la proporción 70/30 y cinco semillas del PLAN; el API upstream es configurable y sus defaults públicos son distintos en algunos adaptadores.
- RouterArena `sub_10` (809 preguntas; commit `a4a062ce3313b56bb09c042e1bc37b61d34e3bd8`) está descargado como holdout, preservando `Context` y `Options`, marcado `eval_only`. No hay respuestas de modelos para puntuarlo; la evaluación externa de calidad sigue pendiente de inferencia en GPU. No se ha usado RouterArena para entrenar ni ajustar.

## Fase 1 · Reproducción de routers publicados (LLMRouterBench)

- ✅ Cinco routers reproducidos desde las implementaciones de upstream (LLMRouterBench en `811df08`): Avengers, EmbedLLM, GraphRouter, Avengers-Pro y RouteLLM. Cada router en el escenario de upstream con el que se publica: Avengers y EmbedLLM en el de rendimiento (`config/baseline_config.yaml`: 20 modelos de ~7–9B, 15 datasets, Tabla 11 del paper); GraphRouter, Avengers-Pro y RouteLLM en el de rendimiento-coste (`config/baseline_config_performance_cost.yaml`: 13 modelos grandes, 10 datasets, Tabla 12). Split 70/30 de upstream, semillas 42, 999, 2024, 2025 y 3407. Embeddings `gte_Qwen2-7B-instruct` servidos en local (`scripts/embedding_server.py`), truncados a 8192 tokens del modelo.
- Resultados (precisión media por dataset, %, media ± desviación entre semillas; ejecutado el 2026-12-07):

| Router | Nuestro | Paper | Diferencia |
|---|---:|---:|---:|
| Avengers | 72,32 ± 0,93 | 71,94 | +0,38 |
| EmbedLLM | 71,77 ± 1,07 | 71,24 | +0,53 |
| GraphRouter (Performance First) | 66,36 ± 2,58 | 67,79 | −1,43 |
| Avengers-Pro (α = 1) | 68,43 ± 1,42 | 68,58 | −0,15 |
| RouteLLM | 68,32 ± 0,70 | 67,67 | +0,65 |

- Cuatro routers quedan dentro de una desviación del paper; GraphRouter queda dentro de su propia dispersión, la mayor de los cinco (sin embeddings a cero: lo comprueba el orquestador). Se reproduce el orden y que los routers quedan próximos entre sí.
- Cambios a upstream: el parche de `text_dim` en el entrenamiento MF de RouteLLM (bug de upstream) y el servidor de embeddings local en lugar de su API.
- Ejecución: `slurm/llmrb/` y `docs/slurm_llmrouterbench.md`. Los embeddings se calculan en GPU en `precompute`; los routers corren en CPU leyendo solo la caché. Los resultados están en el cluster (`outputs/llmrouterbench_repro/`, fuera de git).

### Comparación con puntos de referencia

Mismo escenario, split 70/30 y métrica que cada router; media ± desviación sobre las 5 semillas (`./slurm/llmrb/submit.sh compare`, 2026-12-08). El mejor modelo único y el mejor modelo por dataset se eligen en train; el oráculo elige por consulta el mejor modelo en test. «Hueco cerrado» = (router − mejor único) / (oráculo − mejor único).

| Rendimiento (20 modelos, 15 datasets) | Exactitud | vs mejor único | Hueco cerrado |
|---|---|---|---|
| Aleatorio | 48,23 ± 0,67 | | |
| Mejor modelo único (Qwen3-8B) | 68,01 ± 1,19 | | |
| Mejor modelo por dataset | 71,82 ± 0,65 | | |
| Avengers | 72,32 ± 0,93 | +4,31 | 18,2 % |
| EmbedLLM | 71,77 ± 1,07 | +3,76 | 15,8 % |
| Oráculo | 91,65 ± 0,94 | | |

| Rendimiento-coste (13 modelos, 10 datasets) | Exactitud | vs mejor único | Hueco cerrado |
|---|---|---|---|
| Aleatorio | 53,59 ± 0,99 | | |
| Mejor modelo único (gpt-5) | 65,95 ± 0,95 | | |
| Mejor modelo por dataset | 68,69 ± 1,37 | | |
| GraphRouter | 66,36 ± 2,58 | +0,42 | 2,0 % |
| Avengers-Pro | 68,43 ± 1,42 | +2,48 | 12,7 % |
| RouteLLM | 68,32 ± 0,70 | +2,37 | 12,1 % |
| Oráculo | 85,56 ± 1,21 | | |

- Todos los routers superan al mejor modelo único, pero cierran como mucho el 18 % del hueco hasta el oráculo.
- Ningún router supera de forma clara al mejor modelo por dataset, una tabla fija de un modelo por dataset: las diferencias están dentro de una desviación. En estos benchmarks, casi todo lo que ganan los routers se explica por reconocer el dataset de la consulta.
- GraphRouter no mejora al mejor modelo único (+0,42 con desviación 2,58).
- Las baselines locales de arriba usan los mismos 20 modelos y 15 datasets que Avengers y EmbedLLM, pero con su propio split; las cifras de esta tabla son las comparables.

## Fase 1 · RouterArena `sub_10` (evaluador oficial)

Cada modelo del pool, evaluado como router que siempre lo elige. Evaluador oficial de RouterArena (commit `18383b4`), 809 preguntas, sin llamadas a APIs externas. Generación con vLLM en el cluster: temperatura 0, hasta 4096 tokens de salida, thinking desactivado donde el modelo lo permite. Coste con la tabla de precios locales de RouterArena (parámetros activos, 16 bits), no con los precios de la Fase 0.

| Modelo | Exactitud | USD / 1000 consultas | Arena score | Opt.Sel |
|---|---|---|---|---|
| Qwen/Qwen3-235B-A22B-Instruct-2507 | 72,0 % | 0,127 | 0,717 | 0,096 |
| meta-llama/Llama-3.1-70B-Instruct | 62,8 % | 0,186 | 0,630 | 0,017 |
| Qwen/Qwen3-8B | 58,4 % | 0,081 | 0,595 | 0,169 |
| zai-org/GLM-Z1-9B-0414 | 57,4 % | 0,410 | 0,574 | 0,020 |
| google/gemma-2-9b-it | 50,0 % | 0,069 | 0,516 | 0,159 |
| Qwen/Qwen2.5-Coder-7B-Instruct | 48,3 % | 0,077 | 0,499 | 0,206 |
| deepseek-ai/DeepSeek-R1-0528-Qwen3-8B | 46,7 % | 1,181 | 0,468 | 0,002 |
| meta-llama/Llama-3.1-8B-Instruct | 41,5 % | 0,114 | 0,431 | 0,046 |
| Qwen/Qwen3-0.6B | 26,3 % | 0,043 | 0,280 | 0,287 |

- Mejor modelo único: Qwen3-235B-A22B, 13,6 puntos por encima de Qwen3-8B (el mejor de 1 GPU) y 9 por encima de Llama-3.1-70B.
- Coste: con la tabla de RouterArena, que cobra por parámetros activos, Qwen3-235B (22B activos) sale más barato que Llama-3.1-70B. Con los precios medidos en la Fase 0 es al revés: 1,58 frente a 0,75 USD por millón de tokens de salida, porque necesita 8 GPU en lugar de 4. Las dos escalas de coste no son intercambiables.
- Margen para un router: en 656 de las 809 preguntas (81,1 %) al menos un modelo del pool acierta del todo, frente al 72,0 % del mejor modelo único. Un router puede ganar hasta ~9 puntos de exactitud o, con exactitud similar, ahorrar coste enviando a los modelos pequeños las preguntas que ya aciertan. Con solo los 7 modelos de 1 GPU el techo era 613 preguntas (75,8 %).
- Los dos modelos de razonamiento (DeepSeek-R1-Qwen3-8B y GLM-Z1) son los más caros porque generan muchos más tokens. DeepSeek-R1 queda por debajo de Qwen3-8B, su modelo base, con 15 veces su coste: 124 de sus 809 respuestas se cortan en el límite de 4096 tokens (GLM-Z1: 62).
- Opt.Sel: fracción de las 656 preguntas en las que el modelo es el más barato de los que aciertan. Qwen3-0.6B tiene el valor más alto porque es el más barato cuando acierta. Al añadir los modelos grandes los valores de los pequeños bajan ligeramente porque cambia el conjunto de preguntas.
- Resultados en el cluster (`outputs/routerarena/vllm/`, fuera de git).

## Fase 2 · Piloto ConfigRoute (2026-12-09)

39 configuraciones (9 modelos; `nothink` con presupuestos de 100, 500 y sin límite en el prompt; `think_low/mid/high` con budget forcing en los 4 modelos con thinking). Temperatura 0,2. Informe en el cluster: `data/pilot/REPORT.md`; desglose por fuente con `python scripts/pilot_breakdown.py data/pilot [modelo]`. Cifras de acierto tras corregir el verificador (`rescore`, ver abajo); acierto sobre las 583 consultas con verificador, sin Arena-Hard.

- **Muestra incompleta por un fallo, ya corregido.** El piloto usó 705 consultas en lugar de 1000. `drop_duplicates_across` comparaba `cluster_id` entre fuentes, pero esos identificadores se numeran dentro de cada fuente, así que descartaba consultas distintas que compartían número. Afectó sobre todo a las fuentes pequeñas (Arena-Hard: 122 de 300; el 17,3 % sin etiquetar de cada configuración son esas). Ahora se deduplica por texto en todo el conjunto. El piloto sirve para calibrar coste; la mezcla de fuentes está sesgada hacia MMLU-Pro.
- **Acierto por configuración (tras `rescore`):**

  | Modelo | nothink 100 | nothink 500 | nothink sin límite | think_low | think_mid | think_high |
  |---|---|---|---|---|---|---|
  | Qwen3-235B-A22B | 0,796 | **0,823** | 0,765 | — | — | — |
  | Qwen3-8B | 0,657 | 0,666 | 0,698 | 0,666 | 0,698 | 0,755 |
  | DeepSeek-R1-Qwen3-8B | 0,590 | 0,568 | 0,537 | 0,592 | 0,702 | 0,755 |
  | GLM-Z1-9B | 0,604 | 0,636 | 0,630 | 0,604 | 0,727 | 0,751 |
  | Llama-3.1-70B | 0,612 | 0,617 | 0,623 | — | — | — |
  | gemma-2-9b | 0,453 | 0,449 | 0,484 | — | — | — |
  | Qwen2.5-Coder-7B | 0,427 | 0,460 | 0,456 | — | — | — |
  | Llama-3.1-8B | 0,455 | 0,456 | 0,415 | — | — | — |
  | Qwen3-0.6B | 0,238 | 0,250 | 0,250 | 0,273 | 0,388 | 0,453 |

- **El esfuerzo sube el acierto en los 4 modelos con thinking.** Con `think_high`, los tres modelos de ~8B llegan a 0,75, al nivel de Qwen3-235B sin límite (0,765) con 1,8–4,3 GPU-horas proyectadas (GLM-Z1 la más barata) frente a 15,3; Qwen3-0.6B pasa de 0,25 a 0,45. Es la clase de compromiso acierto-coste que debe aprender el router.
- **Llama-3.1-70B queda dominado:** 0,62 con ~4,6 GPU-horas por configuración, frente a 0,70 de Qwen3-8B sin thinking con 0,67. Candidato a salir del pool a escala completa (17 % del coste proyectado). Las configuraciones «nothink» de DeepSeek-R1 también quedan dominadas por sus `think_*`: el modelo razona igualmente y se corta en 4096 tokens (22–29 %).
- **La caída de Qwen3 con thinking era del verificador de MATH, no del modelo.** El desglose por fuente (`scripts/pilot_breakdown.py`) la sitúa casi entera en MATH-500 (Qwen3-8B: 0,508 con `nothink|100` frente a 0,057 con `think_high`), con pocas respuestas cortadas y ninguna vacía; MMLU-Pro y GPQA se mantienen. El verificador solo leía la misma línea de «Final answer:» y solo números: no entendía el cierre habitual de Qwen3 (`**Final Answer**` y `\boxed{...}` en otra línea), cortaba `\boxed{\frac{1}{2}}` en la primera llave y no podía dar por buenas expresiones (raíces, intervalos, fracciones LaTeX). Ahora toma la respuesta tras el último «Final answer» o el último `\boxed{}` con llaves anidadas y compara tras normalizar LaTeX, o como número. `python -m generate.run_phase2 rescore --run-dir data/pilot` reetiqueta las respuestas guardadas sin regenerar. Comprobado con `scripts/pilot_label_diff.py` en Qwen3-8B `think_high`: 31 cambios 0→1 y ninguno 1→0 en MMLU-Pro (`\boxed{C}` en otra línea), 159 0→1 y 1 1→0 en MATH-500, con las respuestas extraídas iguales a las de referencia en las muestras revisadas. Qwen2.5-Coder bajó (0,492 → 0,427 con presupuesto 100; 21 cambios 0→1 y 59 1→0 en MATH-500): parte eran falsos positivos del verificador anterior, que solo comparaba el último número (`\sqrt{2}` contra 2, `\frac{4R^2}{3}` contra `3R^2`), y parte falsos negativos del nuevo, que no quitaba los delimitadores `\( \)` ni las unidades de la referencia (`5.4 \text{ cents}`). Corregido el 2026-12-09; las cifras de la tabla son anteriores a esa segunda corrección.
- **El presupuesto en el prompt se cumple poco.** Con 100 tokens, entre 7 % (DeepSeek-R1) y 61 % (Qwen3-0.6B) de respuestas dentro de 1,1 × presupuesto; con 500, de 37 % a 94 %. La puerta de ≥ 80 % en modelos grandes falla (235B: 45 % y 70 %; 70B: 38 % y 81 %). Aun así el presupuesto cambia el acierto: Qwen3-235B sin límite baja a 0,765 porque el 11,9 % de sus respuestas se corta en 4096 tokens.
- **Proyección a 8000 consultas y las 39 configuraciones:** ≈ 80 GPU-horas, ≈ 279 USD, dentro del rango previsto en el PLAN (40–650 GPU-horas). Qwen3-235B es el 48 % (38 GPU-h) y Llama-3.1-70B el 17 %. No incluye jueces y se calculó con la mezcla sesgada de arriba.
- **Decisiones (2026-12-09):**
  - Presupuesto de longitud con corte duro: sin thinking, `max_tokens = ceil(1,1 × presupuesto)`, además de la instrucción en el prompt (`budget_hard_cap` en `configs/configroute_pilot.yaml`; `null` vuelve a solo el prompt). El cumplimiento pasa a ser del 100 % por construcción; lo informativo es la fracción cortada y su efecto en el acierto.
  - Fuera Llama-3.1-70B y las configuraciones `nothink` de DeepSeek-R1 (`efforts_by_model`). Quedan 33 configuraciones de 8 modelos.
  - Repetir el piloto en un `RUN_DIR` nuevo: las configuraciones con presupuesto cambian con el corte duro, y así se usa la muestra completa de 1000 consultas.

## Fase 2 · Piloto 2 (2026-12-11, `data/pilot2`)

33 configuraciones de 8 modelos, 1000 consultas (muestra completa; el 30 % de Arena-Hard queda para el juez), verificador corregido y presupuesto con corte duro de 1,1 ×.

- **La proyección se confirma con el tiempo real.** A 8000 consultas: ≈ 38 GPU-horas, ≈ 132 USD (sin jueces). Los 8 trabajos del piloto usaron ≈ 4,6 GPU-horas para 1000 consultas (7 modelos de 1 GPU ≈ 2,1 h y Qwen3-235B 19 min × 8 GPU ≈ 2,5 h); × 8 son ≈ 37.
- **Configuraciones sin presupuesto, estables respecto al piloto 1** (otra mezcla de fuentes): `think_high` de DeepSeek-R1 0,791, GLM-Z1 0,780 y Qwen3-8B 0,763; Qwen3-235B sin límite 0,781. Qwen3-235B queda dominado: GLM-Z1 `think_high` iguala su acierto con 1,8 GPU-horas proyectadas frente a 14,6.
- **El corte duro sin más hundía el acierto.** Con 100 tokens, Qwen3-235B baja de 0,796 (solo el prompt, piloto 1) a 0,310 y Qwen3-8B de 0,657 a 0,250, con un 44–77 % de respuestas cortadas: el corte se lleva la línea «Final answer» y la respuesta cuenta como fallo aunque el razonamiento fuera bueno. Con 500, Qwen3-235B baja de 0,823 a 0,604.
- **Decisión (2026-12-15): forzar la respuesta final tras el corte** (opción A). Sin thinking y con presupuesto, si la respuesta se corta en 1,1 × presupuesto se continúa el mismo turno con «Final answer:» y hasta 32 tokens más (`budget_force_tokens`), solo en tareas con verificador de respuesta final (opción múltiple y MATH); código y tareas abiertas se quedan cortadas. El informe añade la columna `forced` y el cumplimiento admite esos 32 tokens. Las 14 configuraciones con presupuesto se regeneraron con `run_phase2 forget --match '|nothink|100,|nothink|500'` y `generate`.
- **Forzar la respuesta recupera la mayor parte del acierto perdido.** Qwen3-235B pasa de 0,310 a 0,580 con 100 tokens (0,796 solo con el prompt) y de 0,604 a 0,754 con 500 (0,823). Qwen3-8B pasa de 0,250 a 0,429 con 100 tokens. Se fuerza entre el 2 % y el 47 % de las respuestas y el cumplimiento de longitud es del 100 % en todas las configuraciones. La columna `truncated` (15–36 % con 100 tokens) cuenta sobre todo código y tareas abiertas, que no se fuerzan. La proyección no cambia (≈ 38 GPU-horas, ≈ 132 USD), porque las configuraciones con presupuesto son baratas.
- **Puntos de equilibrio baratos.** Qwen3-8B `nothink|500` da 0,631 con 0,11 GPU-horas proyectadas y Qwen3-235B `nothink|500` da 0,754 con 2,5. GLM-Z1 `think_high` (0,780, 1,8 GPU-horas) y DeepSeek-R1 `think_high` (0,791, 4,4) siguen siendo los más acertados.
- **GLM-Z1 no tiene modo sin thinking real.** Su `nothink|500` acierta 0,329, menos que con 100 tokens (0,420). GLM-Z1 razona en el texto visible aunque se pida sin thinking («Okay, so I need to…»): sin límite gasta 1740 tokens de media. Con 500 tokens se forzaron 382 respuestas y 308 volvieron a cortarse dentro de los 32 tokens extra, en parte porque el modelo cierra el `</think>` tras «Final answer:» y esa marca se pierde al guardar solo lo que sigue al cierre. Las otras 122 cortadas son código y tareas abiertas, que no se fuerzan.
- **Decisión (2026-12-22): GLM-Z1 solo recibe niveles de thinking**, como DeepSeek-R1 (`efforts_by_model`). Sus tres configuraciones sin thinking (`def`, 100, 500) se quitan de `data/pilot2` con `forget`. El piloto queda en 30 configuraciones; el informe regenerado mantiene las cifras de las demás y la proyección baja a ≈ 37 GPU-horas, ≈ 129 USD.
- **Juez de tareas abiertas (2026-12-23).** Un trabajo de Slurm por juez sobre el 20 % de las consultas de Arena-Hard (60 consultas × 30 configuraciones = 1800 respuestas). Qwen3-32B y Mistral-Small-3.2 puntúan casi todo (0 % y 0,3 % sin puntuación) y ordenan las configuraciones con sentido: Qwen3-235B sin límite 0,96, Qwen3-0.6B 0,41–0,58. Pero con la escala libre de 0 a 1 su acuerdo falla: Pearson 0,77 y κ = 0,40 con umbral 0,5. Qwen3-32B puntúa casi binario (188 ceros y 715 unos) y Mistral comprime hacia arriba (12 ceros; una respuesta mala recibe 0,3); 236 de las 240 discrepancias son respuestas que Mistral aprueba y Qwen suspende. Con umbral 0,8, κ = 0,73: el problema es la calibración de la escala, no qué respuestas son buenas. Llama-3.3-70B quedó pendiente de la aprobación de Meta.
- **Decisión (2026-12-23): rúbrica de cinco niveles con aprobado en 0,75.** Niveles 0 (incorrecta, rechazo o vacía), 0,25 (errores graves o cortada antes de lo importante), 0,5 (parcial), 0,75 (correcta con fallos menores) y 1 (correcta y completa), los mismos para jueces y anotadores humanos (`audit/RUBRIC.md`). El umbral (`judge_pass_threshold`) se fijó antes de volver a juzgar y lo usan el acuerdo entre jueces y la puerta juez–humano. Cada puntuación guarda la versión del prompt (`rubric-v1`) y `judge-merge` omite las de versiones anteriores.
- **Con la rúbrica y los tres jueces (2026-12-23), la puerta sigue sin pasar y las puntuaciones se amontonan arriba.** κ por pares con umbral 0,75: Qwen3-32B~Llama-3.3 0,62, Qwen3-32B~Mistral 0,62, Llama-3.3~Mistral 0,74 (Pearson 0,74–0,82). Qwen3-32B es el más estricto (media 0,756 frente a 0,842 y 0,854). La rúbrica apenas mejora el acuerdo respecto a la escala libre con un umbral comparable (0,55–0,73 entre 0,7 y 0,8). Las configuraciones buenas quedan en 0,95–0,99 (Qwen3-235B 0,99, DeepSeek-R1 y Qwen3-8B `think_high` 0,98) y Qwen3-0.6B en 0,67: en Arena-Hard, la puntuación absoluta apenas distingue entre las buenas.
- **Decisión (2026-12-23): tareas abiertas por parejas contra una respuesta base**, como Arena-Hard. Base: `google/gemma-2-9b-it|nothink|def` (`judge_baseline`), cuya respuesta a la misma consulta ya está en el piloto. Cada respuesta se juzga dos veces, cambiando el orden; la puntuación es la tasa de victorias (0, 0,25, …, 1; la base vale 0,5 y queda fuera del acuerdo), y «aprobado» (≥ 0,75) equivale a «mejor que la base». `judge-merge` informa de la consistencia de cada juez entre los dos órdenes. La columna `acc` del informe deja de incluir las puntuaciones del juez, que van solo en `judge_mean`.
- **Por parejas, los jueces discriminan y casi coinciden (2026-12-24).** Medias 0,44–0,46 y consistencia entre órdenes del 86 % (Qwen3-32B), 75 % (Llama-3.3) y 76 % (Mistral). κ por pares con umbral 0,75: 0,65, 0,69 y 0,69 (Pearson 0,77–0,84); la puerta de 0,7 sigue sin pasar por poco y no se ha movido el umbral. Las configuraciones quedan repartidas: Qwen3-235B sin límite 0,95, Qwen3-8B y DeepSeek-R1 `think_high` 0,83–0,85, gemma 0,50 (base), Llama-3.1-8B 0,43, Qwen3-0.6B 0,10–0,12 y todas las de 100 tokens 0,02–0,24. Dos lecturas, sin verificar: en tareas abiertas el thinking alto no mejora al medio (Qwen3-8B 0,83 frente a 0,85; GLM-Z1 0,78 frente a 0,80), y el presupuesto de longitud penaliza mucho (Qwen3-235B con 500 tokens 0,76), en parte quizá por sesgo de los jueces hacia respuestas largas. La puerta de acuerdo entre jueces es una señal previa; la decisiva es juez–humano.
- **Auditoría humana por parejas (2026-12-25).** Con `judge_baseline` en el YAML, `audit-export` saca una hoja ciega con la pregunta y las dos respuestas (la auditada y la de gemma) en orden aleatorio, estratificada por configuración (`audit_n` = 150, la base no se audita); cada anotador escribe A, B o tie. `audit-import` convierte los veredictos a la escala del juez (gana 1, empata 0,5, pierde 0; media de los dos anotadores) y mide κ entre anotadores (tres clases y binarizado) y Pearson y κ juez–humano con umbral 0,75. Pendiente: anotar la hoja.

## Fase 2 · Escala completa (preparada el 2026-12-26, sin lanzar)

- **Decisiones del 2026-12-26.** Fuentes añadidas para no depender casi solo de MMLU-Pro. Partición privada del 10 % para el leaderboard; el multilingüe queda como extensión aparte. Las mismas 30 configuraciones del piloto 2, sin podar las dominadas en media.
- **Configuración** (`configs/configroute_full.yaml`): 8 000 consultas.

  | Fuente | Consultas | Tipo |
  |---|---:|---|
  | MMLU-Pro | 2 800 | opción múltiple |
  | MATH completo (EleutherAI/hendrycks_math, MIT) | 2 000 | matemáticas, estratificado por nivel |
  | GPQA extended | 546 | opción múltiple |
  | HumanEval + MBPP (CC-BY-4.0) | 164 + 500 | código, con tests |
  | BBH (lukaemon/bbh; el original es MIT, el mirror no declara licencia) | 986 | respuesta exacta |
  | Arena-Hard v0.1 + v2.0 en inglés (Apache-2.0) | 500 + 504 | abiertas, juez por parejas |

- **Comprobado con los datos reales:** las 5 000 respuestas de MATH salen del `\boxed{}` de la solución. La solución de referencia de MBPP pasa sus tests en 498 de 500 casos. Las 6 261 respuestas de BBH se verifican a sí mismas y ninguna de 4 527 respuestas equivocadas se acepta. BBH se queda sin `dyck_languages`, cuya respuesta son solo signos.
- **Cambios de código:** el verificador exacto compara números como números (la normalización quitaba el signo de «-80»). Las tareas de respuesta exacta piden «Final answer:». El juez guarda cada 25 consultas y se reanuda si se corta. El tiempo de los trabajos de juez es configurable (`JUDGE_TIME`).
- **Coste, sin verificar:** la proyección del piloto (≈ 37 GPU-horas, ≈ 129 USD) es con su mezcla de fuentes. Con un 13 % de tareas abiertas en vez del 30 %, y BBH con respuestas cortas, la generación debería costar algo menos. El juez sube a ≈ 58 000 comparaciones por juez (1 004 abiertas × 29 configuraciones × 2 órdenes), frente a ≈ 3 500 en el piloto.
- **Pendiente antes de lanzar:** la auditoría humana del piloto (puerta juez–humano).

## Fase 0 · Infraestructura

- ✅ SHA de commit fijados para los 9 modelos del pool y los 3 jueces; verificados contra la API de Hugging Face el 2026-11-13 (`revision_checked_at`).
- ✅ `python tests/test_synthetic.py`: 7 pruebas pasan; última suite completa (2026-11-13): 53 pasan.
- ✅ Añadido `scripts/benchmark_vllm.py` y el target `make phase0-measure` para medir throughput agregado, derivar precios y guardar resultados en JSONL.
- ✅ Throughput medido el 2026-12-07 en el cluster (1× H100 80GB HBM3, vLLM 0.18.1) para los 7 modelos de 1 GPU, y el 2026-12-08 para Llama-3.1-70B (4× H100, TP=4) y Qwen3-235B-A22B (8× H100, TP=8), con `scripts/benchmark_vllm.py` (método v2): prefill (`max_tokens=1`) y decode (256 tokens fijos, `ignore_eos`) por separado, 512 tokens de entrada, sin caché de prefijos, con 8, 64 y 256 peticiones simultáneas. Ejecución: `slurm/phase0/`.
- Precio de referencia: 3,49 USD/GPU-hora, H100 SXM 80GB bajo demanda en https://jarvislabs.ai/pricing (consultado el 2026-12-07; la página no lleva fecha), con utilización 0,6. Los precios se recalculan sin volver a medir (`./slurm/phase0/submit.sh collect`).

| Modelo (GPUs H100) | Decode tok/s (256 / 64) | USD/Mtok entrada (256) | USD/Mtok salida (256 / 64) |
|---|---:|---:|---:|
| Qwen/Qwen3-0.6B | 28 836 / 18 478 | 0,004 | 0,056 / 0,087 |
| Qwen/Qwen2.5-Coder-7B-Instruct | 22 220 / 8 691 | 0,034 | 0,073 / 0,186 |
| zai-org/GLM-Z1-9B-0414 | 19 558 / 7 441 | 0,043 | 0,083 / 0,217 |
| meta-llama/Llama-3.1-8B-Instruct | 15 347 / 7 232 | 0,037 | 0,105 / 0,223 |
| deepseek-ai/DeepSeek-R1-0528-Qwen3-8B | 14 751 / 6 939 | 0,036 | 0,110 / 0,233 |
| Qwen/Qwen3-8B | 14 688 / 6 939 | 0,037 | 0,110 / 0,233 |
| google/gemma-2-9b-it | 6 091 / 4 697 | 0,044 | 0,265 / 0,344 |
| meta-llama/Llama-3.1-70B-Instruct (4) | 8 604 / 3 380 | 0,429 | 0,751 / 1,912 |
| Qwen/Qwen3-235B-A22B-Instruct-2507 (8) | 8 196 / 3 102 | 0,408 | 1,577 / 4,167 |

- Lectura: las cifras con 256 peticiones son el mejor caso (salidas cortas); para presupuestar la Fase 2 es más prudente la columna de 64, porque los modelos de razonamiento generarán miles de tokens. Gemma-2 tiene el decode más lento de los modelos de 1 GPU; la hipótesis, sin verificar, es su mayor caché de atención por token.
- Los modelos grandes cuestan unas 7–15 veces más por token de salida que los de 8B. Qwen3-235B-A22B solo activa 22B parámetros, pero ocupa 8 GPUs por memoria, así que su salida cuesta el doble que la de Llama-3.1-70B (4 GPUs).
- Los resultados por modelo están en el cluster (`outputs/phase0/`, fuera de git).

## Dataset unificado

**Ubicación:** `data/processed/unified/`

| Fuente | Queries | Configs | Responses |
|---|---:|---:|---:|
| RouterBench | 73.008 | 11 | 803.088 |
| SPROUT | 44.241 | 13 | 575.133 |
| LLMRouterBench | 27.203 | 40 | 548.059 |
| **Total** | **144.452** | **64** | **1.926.280** |

El manifiesto y las filas Parquet coinciden. Hay cero IDs de query/config duplicados, cero claves foráneas huérfanas y cero claves de respuesta duplicadas.

### Procedencia y calidad de datos

- LLMRouterBench aporta pares consulta-modelo observados, no el producto cartesiano completo. El recuento previo de 1.088.120 incluía 540.061 filas sin observación; se retiraron.
- 4.327 respuestas de LLMRouterBench tienen `label_source="aggregate_fallback"`: su score es agregado al archivo, no una etiqueta independiente por ejemplo.
- 154 respuestas de RouterBench no traen score. Se conservan con `correct=NaN`, no se convierten en errores.
- 13 contadores negativos de salida de LLMRouterBench se normalizaron a ausentes. Para esos registros el coste publicado es 0 USD.
- Ninguna respuesta histórica tiene `latency_s`; no usar este conjunto para comparar latencias.
- R2-Bench tiene ficheros crudos presentes, pero no está incluido en el unificado. `make validate` revisa una muestra de sus CSV, no integra ni valida todas sus filas.

### Esquema almacenado

- **Queries:** `query_id`, `text`, `answer`, `domain`, `category`, `source_dataset`, además de campos opcionales.
- **Configs:** `config_id`, `model`, `revision`, `effort`, `budget`, precios y fuente/fecha de precio.
- **Responses:** `query_id`, `config_id`, `run_id`, `snapshot_id`, tokens, `latency_s`, `correct`, `cost_usd` opcional y `label_source`.

## Validación reproducible

```bash
make phase1             # regenera RouterBench, SPROUT y LLMRouterBench
make validate           # valida estructuralmente los datasets crudos
make validate-unified   # valida manifiesto, recuentos, IDs, FK y métricas
make test               # suite completa
```

## Paquete routedata

Incluye esquema y validación, pipeline de carga, estadísticas, métricas, splits, precios, adaptadores y agentes baseline.

### Ejemplo de agente

```python
from routedata.agents import Candidate, create_agent

agent = create_agent("heuristic")
candidates = [
    Candidate(name="qwen2.5-7b-instruct", cost_per_1k_tokens=0.05, quality_score=0.62, latency_ms=180),
    Candidate(name="qwen3-30b-a3b", cost_per_1k_tokens=0.30, quality_score=0.88, latency_ms=900),
]
decision = agent.decide("Explain how transformers work.", candidates)
print(decision.chosen_model, decision.reasoning)
```

Agentes disponibles: `random`, `cost`, `quality`, `latency`, `hybrid` y `heuristic`.

## Pendientes

### Próximos
- [ ] Integrar R2-Bench en un flujo separado o por lotes, preservando IDs, scores ausentes y su procedencia.
- [x] Reproducir al menos cinco métodos publicados del benchmark con sus implementaciones/configuraciones (2026-12-07).
- [x] Comparar los routers reproducidos con puntos de referencia en el mismo escenario (2026-12-08).
- [x] Medir en Fase 0 los dos modelos multi-GPU (Llama-3.1-70B, Qwen3-235B-A22B) (2026-12-08).
- [x] Generar resultados para los candidatos y evaluar calidad en RouterArena `sub_10` sin entrenar ni ajustar con su contenido (7 modelos de 1 GPU, 2026-12-08).
- [x] RouterArena `sub_10` para Llama-3.1-70B y Qwen3-235B-A22B (2026-12-09).
- [ ] Evaluar routers (no solo modelos únicos) en RouterArena `sub_10`.
- [ ] Validar agentes con datos reales y documentar métricas.
- [ ] Completar flujos de generación/evaluación de Fases 2–5 y comprobar sus criterios de paso.

### Más adelante
- Entrenar y comparar routers aprendidos, añadir features (embeddings y complejidad), ejecutar A/B testing y estudiar personalización/RL.

## Conclusión

La ingesta y la integridad estructural de los tres datasets están verificadas localmente. La aptitud para experimentos concretos depende de filtrar las etiquetas agregadas o ausentes y de completar las reproducciones y gates del plan; el dataset todavía no constituye evidencia de que dichas fases se hayan superado.
