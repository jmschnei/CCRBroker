"""Niveles de 'esfuerzo de razonamiento' para modelos open-weights con modo thinking
mediante *budget forcing*:
 1) generar con tope de `think_budget` tokens (sin stop: si el modelo termina de razonar y
    responde dentro del tope, esa es la respuesta);
 2) si se cortó, continuar el MISMO turno del asistente (GenRequest.prefix): si el razonamiento
    no había terminado, se cierra con CLOSE_THINK; si ya había terminado, se completa la
    respuesta. En ambos casos con hasta `answer_reserve` tokens más.
La respuesta guardada es solo lo que sigue al último `</think>`; el razonamiento cuenta en
out_tokens y (aproximado) en reasoning_tokens.

Sin thinking y con presupuesto de longitud (corte duro), lo mismo para la respuesta: si se cortó
y `force_tokens` > 0, se continúa el mismo turno con FORCE_ANSWER y hasta `force_tokens` tokens
más, para que el modelo dé siempre una respuesta final (finish_reason 'forced').
Es una aproximación operativa a 'esfuerzo' (los modelos propietarios lo exponen nativamente)."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .backends import Backend, GenRequest, GenResult


@dataclass(frozen=True)
class EffortSpec:
    name: str
    enable_thinking: bool
    think_budget: int = 0
    answer_reserve: int = 1024


EFFORTS = {
    # nothink: tope amplio sin presupuesto; con presupuesto, el llamador corta en él
    # (configroute.run: budget_cap) y puede forzar la respuesta final (force_tokens)
    "nothink": EffortSpec("nothink", False, 0, 4096),
    "think_low": EffortSpec("think_low", True, 512, 1024),
    "think_mid": EffortSpec("think_mid", True, 2048, 1024),
    "think_high": EffortSpec("think_high", True, 8192, 1024),
}
END_THINK = "</think>"
FORCE_ANSWER = "\n\nFinal answer:"
CLOSE_THINK = "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n</think>\n\n"


def split_reasoning(text: str) -> tuple[str, str]:
    """(razonamiento, respuesta): la respuesta es lo que sigue al último </think>."""
    i = text.rfind(END_THINK)
    return (text[:i], text[i + len(END_THINK) :].lstrip()) if i >= 0 else ("", text)


def _final(full: str, in_tokens: int, out_tokens: int, finish: str, latency: float) -> GenResult:
    reasoning, answer = split_reasoning(full)
    share = len(reasoning) / len(full) if full else 0.0
    return GenResult(
        text=answer,
        in_tokens=in_tokens,
        out_tokens=out_tokens,
        reasoning_tokens=int(round(out_tokens * share)),
        finish_reason=finish,
        latency_s=latency,
    )


def run_with_effort(
    backend: Backend,
    reqs: list[GenRequest],
    spec: EffortSpec,
    force_tokens: int = 0,
    force_mask: list[bool] | None = None,
) -> list[GenResult]:
    """force_tokens/force_mask: solo sin thinking; force_mask[i] indica si la petición i admite
    forzar la respuesta final (por defecto, todas)."""
    if not spec.enable_thinking:
        # max_tokens lo fija el llamador (con presupuesto, el corte duro)
        reqs = [replace(r, enable_thinking=False) for r in reqs]
        first = backend.generate(reqs)
        out = [_final(g.text, g.in_tokens, g.out_tokens, g.finish_reason, g.latency_s) for g in first]
        mask = force_mask if force_mask is not None else [True] * len(reqs)
        redo = [
            i for i, g in enumerate(first) if force_tokens > 0 and mask[i] and g.finish_reason == "length"
        ]
        if redo:
            cont = [
                replace(
                    reqs[i], prefix=reqs[i].prefix + first[i].text + FORCE_ANSWER, max_tokens=force_tokens
                )
                for i in redo
            ]
            for i, g2 in zip(redo, backend.generate(cont), strict=True):
                g1 = first[i]
                out[i] = _final(
                    g1.text + FORCE_ANSWER + g2.text,
                    g1.in_tokens,
                    g1.out_tokens + g2.out_tokens,
                    "forced" if g2.finish_reason != "length" else "length",
                    g1.latency_s + g2.latency_s,
                )
        return out
    first = backend.generate([replace(r, enable_thinking=True, max_tokens=spec.think_budget) for r in reqs])
    out = [_final(g.text, g.in_tokens, g.out_tokens, g.finish_reason, g.latency_s) for g in first]
    redo = [i for i, g in enumerate(first) if g.finish_reason == "length"]
    if redo:
        cont = []
        for i in redo:
            g = first[i]
            tail = "" if END_THINK in g.text else CLOSE_THINK
            cont.append(
                replace(
                    reqs[i],
                    enable_thinking=True,
                    prefix=reqs[i].prefix + g.text + tail,
                    max_tokens=spec.answer_reserve,
                )
            )
        for i, g2 in zip(redo, backend.generate(cont), strict=True):
            g1 = first[i]
            tail = "" if END_THINK in g1.text else CLOSE_THINK
            out[i] = _final(
                g1.text + tail + g2.text,
                g1.in_tokens,
                g1.out_tokens + g2.out_tokens,
                g2.finish_reason,
                g1.latency_s + g2.latency_s,
            )
    return out
