"""Construcción de las consultas de ConfigRoute a partir de datasets públicos.

Columnas de MMLU-Pro, MATH-500, HumanEval y Arena-Hard v0.1 comprobadas contra el servidor de
datasets de Hugging Face el 2026-12-08. GPQA es de acceso restringido (requiere aceptar sus
condiciones y un token de HF; no lo redistribuyas): sus columnas no se han podido comprobar, usa
`python -m generate.build_queries inspect gpqa_diamond`. Cada fuente se fija a una revisión.

Fuentes añadidas para la escala completa (comprobadas en la API de Hugging Face el 2026-12-26):
MATH completo (EleutherAI/hendrycks_math, MIT, 5 000 de test en 7 configuraciones; la respuesta es
el último \\boxed{} de la solución), GPQA extended (546, incluye las 198 de Diamond), MBPP (CC-BY-4.0,
500 de test con sus asserts), BBH (lukaemon/bbh, 27 tareas; el mirror no declara licencia, el
original es MIT; sin dyck_languages, cuya respuesta son solo signos que la comparación exacta no
distingue) y Arena-Hard v2.0 (Apache-2.0, 750 prompts sin solape con v0.1; solo los 504 en inglés).
"""

from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import pandas as pd

from routedata.splits import dedup_groups

from .verifiers import last_boxed

SOURCES: dict[str, dict[str, Any]] = {
    "mmlu_pro": dict(
        hf="TIGER-Lab/MMLU-Pro",
        revision="b189ec765aa7ed75c8acfea42df31fdae71f97be",
        split="test",
        task="mc",
        domain="knowledge",
        map=dict(text="question", options="options", answer="answer", category="category"),
    ),
    "math500": dict(
        hf="HuggingFaceH4/MATH-500",
        revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        split="test",
        task="math",
        domain="math",
        map=dict(text="problem", answer="answer", category="subject", difficulty="level"),
    ),
    "gpqa_diamond": dict(
        hf="Idavidrein/gpqa",
        config="gpqa_diamond",
        split="train",
        task="gpqa",
        domain="science",
        map=dict(
            text="Question",
            correct="Correct Answer",
            wrong=["Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"],
        ),
    ),
    "humaneval": dict(
        hf="openai/openai_humaneval",
        revision="7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        split="test",
        task="code",
        domain="code",
        map=dict(text="prompt", tests="test", entry="entry_point"),
    ),
    "math": dict(
        hf="EleutherAI/hendrycks_math",
        revision="21a5633873b6a120296cce3e2df9d5550074f4a3",
        configs=[
            "algebra",
            "counting_and_probability",
            "geometry",
            "intermediate_algebra",
            "number_theory",
            "prealgebra",
            "precalculus",
        ],
        split="test",
        task="math",
        domain="math",
        map=dict(text="problem", solution="solution", category="type", difficulty="level"),
    ),
    "gpqa_extended": dict(
        hf="Idavidrein/gpqa",
        revision="83022cefff930aea54f654c0b282e74b9eeda5c6",
        config="gpqa_extended",
        split="train",
        task="gpqa",
        domain="science",
        map=dict(
            text="Question",
            correct="Correct Answer",
            wrong=["Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"],
        ),
    ),
    "mbpp": dict(
        hf="google-research-datasets/mbpp",
        revision="4bb6404fdc6cacfda99d4ac4205087b89d32030c",
        config="full",
        split="test",
        task="mbpp",
        domain="code",
        map=dict(text="text", tests="test_list", setup="test_setup_code"),
    ),
    "bbh": dict(
        hf="lukaemon/bbh",
        revision="982bb89fd79532a8ac676a61fc42eb1aeec63f99",
        configs=[
            "boolean_expressions",
            "causal_judgement",
            "date_understanding",
            "disambiguation_qa",
            "formal_fallacies",
            "geometric_shapes",
            "hyperbaton",
            "logical_deduction_five_objects",
            "logical_deduction_seven_objects",
            "logical_deduction_three_objects",
            "movie_recommendation",
            "multistep_arithmetic_two",
            "navigate",
            "object_counting",
            "penguins_in_a_table",
            "reasoning_about_colored_objects",
            "ruin_names",
            "salient_translation_error_detection",
            "snarks",
            "sports_understanding",
            "temporal_sequences",
            "tracking_shuffled_objects_five_objects",
            "tracking_shuffled_objects_seven_objects",
            "tracking_shuffled_objects_three_objects",
            "web_of_lies",
            "word_sorting",
        ],
        split="test",
        task="exact",
        domain="reasoning_logic",
        map=dict(text="input", answer="target", category="_config"),
    ),
    # 500 consultas abiertas, Apache-2.0, sin respuesta de referencia: las puntúa el juez
    "arena_hard": dict(
        hf="lmarena-ai/arena-hard-auto-v0.1",
        revision="2a69efe86cff85c593cfd4c2b4491c128e52c6f1",
        split="train",
        task="open",
        domain="instruction_open",
        map=dict(turns="turns", category="cluster"),
    ),
    # 750 prompts (500 hard_prompt + 250 creative_writing); se queda con los que están en inglés
    "arena_hard_v2": dict(
        hf="lmarena-ai/arena-hard-auto",
        revision="15f3746e21432264ce9b453999bde4f3c946d2e6",
        file="data/arena-hard-v2.0/question.jsonl",
        filter={"language": "English"},
        task="open",
        domain="instruction_open",
        map=dict(text="prompt", category="subcategory"),
    ),
}


def _level(v):
    d = "".join(ch for ch in str(v) if ch.isdigit())
    return {"1": "easy", "2": "easy", "3": "medium", "4": "hard", "5": "hard"}.get(d[:1], "unknown")


def normalize(df: pd.DataFrame, name: str, spec: dict, seed: int = 0) -> pd.DataFrame:
    """DataFrame crudo -> tabla `queries` del esquema unificado."""
    m, task, rng = spec["map"], spec["task"], np.random.default_rng(seed)
    rows = []
    for i, r in df.reset_index(drop=True).iterrows():
        meta, options, answer = {"task_type": task}, None, ""
        text = str(r[m["turns"]][0]["content"]) if "turns" in m else str(r[m["text"]])
        if task == "mc":
            options = list(r[m["options"]])
            answer = str(r[m["answer"]]).strip().upper()
        elif task == "math":
            answer = str(r[m["answer"]]) if "answer" in m else (last_boxed(str(r[m["solution"]])) or "")
        elif task == "gpqa":
            opts = [str(r[m["correct"]])] + [str(r[c]) for c in m["wrong"]]
            perm = rng.permutation(len(opts))
            options = [opts[j] for j in perm]
            answer = "ABCD"[int(np.where(perm == 0)[0][0])]
            meta["task_type"] = "mc"
        elif task == "exact":
            answer = str(r[m["answer"]]).strip()
        elif task == "mbpp":
            meta["task_type"] = "code"
            tests = list(r[m["tests"]])
            meta["tests"] = (
                (str(r[m["setup"]]) + "\n" if str(r[m["setup"]]).strip() else "") + "\n".join(tests) + "\n"
            )
            text = (
                "Write a Python function for the following task. Reply with the full function in a ```python "
                "code block.\n\n" + text + "\n\nYour code should pass these tests:\n" + "\n".join(tests)
            )
        elif task == "code":
            meta["tests"] = str(r[m["tests"]]) + f"\ncheck({r[m['entry']]})\n"
            text = (
                "Complete the following Python function. Reply with the full function in a ```python code block.\n\n"
                + text
            )
        rows.append(
            dict(
                query_id=f"{name}-{i}",
                text=text,
                options=json.dumps(options) if options else "",
                answer=answer,
                domain=spec["domain"],
                category=str(r[m["category"]]) if "category" in m else name,
                source_dataset=name,
                difficulty=_level(r[m["difficulty"]]) if "difficulty" in m else "unknown",
                language="en",
                cluster_id=-1,
                created_at="",
                eval_only=False,
                meta=json.dumps(meta),
            )
        )
    q = pd.DataFrame(rows)
    return q.assign(cluster_id=dedup_groups(q["text"].tolist()))


def load_source(name: str, seed: int = 0) -> pd.DataFrame:  # requiere `datasets` + red en TU máquina
    """Descarga una fuente en su revisión fijada: un archivo JSONL del repositorio (`file`), varias
    configuraciones concatenadas (`configs`, con la columna `_config`) o una sola (`config`)."""
    spec = SOURCES[name]
    if "file" in spec:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(spec["hf"], spec["file"], repo_type="dataset", revision=spec["revision"])
        df = pd.read_json(path, lines=True)
    else:
        from datasets import load_dataset

        parts = []
        for c in spec.get("configs") or [spec.get("config")]:
            ds = load_dataset(spec["hf"], c, split=spec["split"], revision=spec.get("revision"))
            parts.append(ds.to_pandas().assign(_config=c))
        df = pd.concat(parts, ignore_index=True)
    for col, val in (spec.get("filter") or {}).items():
        df = df[df[col] == val]
    return normalize(df, name, spec, seed)


def mark_private(queries: pd.DataFrame, share: float, seed: int = 0) -> pd.DataFrame:
    """Partición privada para el leaderboard: marca `eval_only=True` (y meta['private']) en una
    fracción `share` de cada fuente, elegida al azar con `seed`. Se hace al construir las consultas,
    antes de generar nada; `routedata.adapters.base.assert_trainable` impide entrenar con ellas."""
    q = queries.copy()
    rng = np.random.default_rng(seed)
    priv = np.zeros(len(q), bool)
    for _, idx in q.groupby("source_dataset").indices.items():
        k = int(round(share * len(idx)))
        priv[rng.choice(idx, size=k, replace=False)] = True
    q["eval_only"] = priv
    q["meta"] = [
        json.dumps({**json.loads(m), "private": True}) if p else m
        for m, p in zip(q["meta"], priv, strict=True)
    ]
    return q


def drop_duplicates_across(queries: pd.DataFrame) -> pd.DataFrame:
    """Elimina casi-duplicados exactos entre fuentes (mismo texto normalizado) y deja `cluster_id`
    global. Los `cluster_id` de `normalize` se numeran dentro de cada fuente: compararlos entre
    fuentes descartaría consultas distintas que solo comparten número."""
    q = queries.assign(cluster_id=dedup_groups(queries["text"].tolist()))
    return q.drop_duplicates(subset="cluster_id", keep="first").reset_index(drop=True)


def assign_empirical_difficulty(queries: pd.DataFrame, Q: np.ndarray, easy=0.8, hard=0.2) -> pd.DataFrame:
    """Dificultad empírica = tasa de acierto sobre todas las configs del pool -> easy/medium/hard.
    Úsala tras el piloto para estratificar la muestra completa de forma homogénea entre fuentes."""
    rate = np.nanmean(Q, axis=1)
    out = queries.copy()
    out["difficulty"] = np.where(rate >= easy, "easy", np.where(rate <= hard, "hard", "medium"))
    out["pass_rate"] = rate
    return out


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "inspect":
        from datasets import load_dataset

        sp = SOURCES[sys.argv[2]]
        ds = load_dataset(sp["hf"], sp.get("config"), split=sp["split"])
        print(ds.features)
        print(ds[0])
    else:
        print(__doc__)
