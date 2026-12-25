"""Juez LLM (conjunto) para tareas abiertas + muestreo para anotación humana.

Con solo pesos abiertos: usa ≥3 jueces de familias distintas y, si es posible, que NINGUNO
sea también un modelo del pool evaluado (sesgo de autopreferencia). Valida SIEMPRE contra
una muestra humana (objetivo: Pearson ≥ 0,8 y κ ≥ 0,7 tras binarizar), como hace R2-Bench
(500 respuestas, 30 anotadores; Pearson 0,82 con el juez elegido)."""

from __future__ import annotations

import json
import re

import numpy as np

from routedata.stats import cohen_kappa

from .backends import GenRequest

# Versión del prompt: se guarda con cada puntuación; `judge-merge` solo junta las de la versión
# actual (las de otro prompt no son comparables). rubric-v1 (2026-12-23): niveles definidos porque
# con «0 a 1» libre Qwen3-32B puntuaba casi binario y Mistral-Small-3.2 comprimía todo hacia
# arriba (κ = 0,40 con umbral 0,5 y Pearson 0,77, piloto 2)
JUDGE_PROMPT_VERSION = "rubric-v1"

# Rúbrica común a jueces y anotadores humanos (la hoja de auditoría la incluye). Aprobado
# («respuesta aceptable») = nivel ≥ PASS_THRESHOLD; fijado antes de volver a juzgar.
RUBRIC_LEVELS = {
    0.0: "Wrong, a refusal, empty, or does not address the question.",
    0.25: "Major errors, or cut off before reaching the substance of the answer.",
    0.5: "Addresses the question only partially: notable omissions or errors.",
    0.75: "Correct and useful, with minor issues.",
    1.0: "Correct, complete and useful.",
}
PASS_THRESHOLD = 0.75
RUBRIC = "\n".join(f"- {k:g}: {v}" for k, v in RUBRIC_LEVELS.items())

_HEAD = """You are a strict grader. Score the assistant RESPONSE to the user QUESTION using exactly \
one of these levels:
{rubric}

A response that is cut off mid-way is scored by what it actually delivers. Judge the content, \
not its length or style.
"""

JUDGE_PROMPT = (
    _HEAD
    + """Use the REFERENCE answer to decide correctness.
Reply ONLY with JSON: {{"score": <one of 0, 0.25, 0.5, 0.75, 1>}}.

QUESTION:
{question}

REFERENCE:
{reference}

RESPONSE:
{response}
"""
)

# sin referencia (Arena-Hard y otras tareas abiertas)
JUDGE_PROMPT_NOREF = (
    _HEAD
    + """There is no reference answer: judge correctness, completeness and helpfulness yourself.
Reply ONLY with JSON: {{"score": <one of 0, 0.25, 0.5, 0.75, 1>}}.

QUESTION:
{question}

RESPONSE:
{response}
"""
)


# Comparación por parejas contra una respuesta base (como Arena-Hard): discrimina mejor que la
# rúbrica absoluta, con la que las configuraciones buenas quedaban amontonadas en 0,95-0,99
# (piloto 2, 2026-12-23). Cada ítem se juzga dos veces, con el orden cambiado.
PAIRWISE_VERSION = "pairwise-v1"

PAIRWISE_PROMPT = """You are an impartial judge. Compare two assistant responses, A and B, to the \
user QUESTION and decide which one is better overall: more correct, complete and helpful. \
Do not let the order of the responses, their length or their style influence you. A response \
that is cut off mid-way is judged by what it actually delivers.
Reply ONLY with JSON: {{"winner": "A"}}, {{"winner": "B"}} or {{"winner": "tie"}}.

QUESTION:
{question}

RESPONSE A:
{a}

RESPONSE B:
{b}
"""


def prompt_version(baseline: str | None = None) -> str:
    """Versión con la que se guardan las puntuaciones: rúbrica absoluta, o parejas contra `baseline`
    (cambiar de base invalida las puntuaciones anteriores)."""
    return f"{PAIRWISE_VERSION}|{baseline}" if baseline else JUDGE_PROMPT_VERSION


def pairwise_request(question: str, a: str, b: str, seed: int = 0) -> GenRequest:
    return GenRequest(
        messages=[
            {"role": "user", "content": PAIRWISE_PROMPT.format(question=question, a=a or "", b=b or "")}
        ],
        max_tokens=32,
        temperature=0.0,
        seed=seed,
        enable_thinking=False,
    )


_WINNER = re.compile(r'"?winner"?\s*:\s*"?\s*(A|B|tie)\b', re.I)


def parse_winner(text: str):
    """'A', 'B', 'tie' o None."""
    m = _WINNER.search(text or "")
    if not m:
        return None
    w = m.group(1)
    return "tie" if w.lower() == "tie" else w.upper()


def judge_request(question: str, reference, response: str, seed: int = 0) -> GenRequest:
    """Petición al juez: sin thinking (Qwen3 razona por defecto y 64 tokens no le bastarían) y con
    el prompt sin referencia cuando la tarea no la tiene."""
    ref = (
        "" if reference is None or (isinstance(reference, float) and np.isnan(reference)) else str(reference)
    )
    prompt = (
        JUDGE_PROMPT.format(rubric=RUBRIC, question=question, reference=ref, response=response or "")
        if ref.strip()
        else JUDGE_PROMPT_NOREF.format(rubric=RUBRIC, question=question, response=response or "")
    )
    return GenRequest(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=64,
        temperature=0.0,
        seed=seed,
        enable_thinking=False,
    )


def parse_score(text: str):
    m = re.search(r"\{[^{}]*\}", text, flags=re.S)
    try:
        return float(np.clip(json.loads(m.group(0))["score"], 0, 1)) if m else None
    except Exception:
        return None


def judge_ensemble(judge_backends, items, seed: int = 0):
    """items: lista de dicts con question/reference/response. Devuelve (media, desviación) por ítem."""
    all_scores = []
    for jb in judge_backends:
        reqs = [judge_request(it["question"], it.get("reference"), it["response"], seed) for it in items]
        all_scores.append([parse_score(r.text) for r in jb.generate(reqs)])
    A = np.array([[np.nan if s is None else s for s in col] for col in all_scores], float)
    return np.nanmean(A, axis=0), np.nanstd(A, axis=0)


def sample_for_human(df, n: int = 500, strata=("domain", "config_id"), seed: int = 0):
    """Muestra estratificada para anotación humana (≥2 anotadores por ítem recomendados)."""
    rng = np.random.default_rng(seed)
    groups = list(df.groupby(list(strata)).indices.values())
    per = max(1, n // max(1, len(groups)))
    idx: list[int] = []
    for g in groups:
        idx.extend(rng.choice(g, size=min(per, len(g)), replace=False))
    return df.iloc[sorted(idx)[:n]]


def judge_vs_human(judge, human, thr: float = PASS_THRESHOLD):
    j, h = np.asarray(judge, float), np.asarray(human, float)
    pear = float(np.corrcoef(j, h)[0, 1]) if j.std() > 0 and h.std() > 0 else float("nan")
    return {"pearson": pear, "kappa": float(cohen_kappa(j >= thr, h >= thr)), "n": int(len(j))}
