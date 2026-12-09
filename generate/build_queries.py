"""Construcción de las consultas de ConfigRoute a partir de datasets públicos.

Columnas de MMLU-Pro, MATH-500, HumanEval y Arena-Hard v0.1 comprobadas contra el servidor de
datasets de Hugging Face el 2026-12-08. GPQA es de acceso restringido (requiere aceptar sus
condiciones y un token de HF; no lo redistribuyas): sus columnas no se han podido comprobar, usa
`python -m generate.build_queries inspect gpqa_diamond`. Cada fuente se fija a una revisión.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from routedata.splits import dedup_groups

SOURCES = {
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
    # 500 consultas abiertas, Apache-2.0, sin respuesta de referencia: las puntúa el juez
    "arena_hard": dict(
        hf="lmarena-ai/arena-hard-auto-v0.1",
        revision="2a69efe86cff85c593cfd4c2b4491c128e52c6f1",
        split="train",
        task="open",
        domain="instruction_open",
        map=dict(turns="turns", category="cluster"),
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
        text = str(r[m["turns"]][0]["content"]) if task == "open" else str(r[m["text"]])
        if task == "mc":
            options = list(r[m["options"]])
            answer = str(r[m["answer"]]).strip().upper()
        elif task == "math":
            answer = str(r[m["answer"]])
        elif task == "gpqa":
            opts = [str(r[m["correct"]])] + [str(r[c]) for c in m["wrong"]]
            perm = rng.permutation(len(opts))
            options = [opts[j] for j in perm]
            answer = "ABCD"[int(np.where(perm == 0)[0][0])]
            meta["task_type"] = "mc"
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
    from datasets import load_dataset

    spec = SOURCES[name]
    ds = load_dataset(spec["hf"], spec.get("config"), split=spec["split"], revision=spec.get("revision"))
    return normalize(ds.to_pandas(), name, spec, seed)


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
