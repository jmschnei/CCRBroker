"""Budget forcing (generate/efforts.py) y continuación del turno en VLLMBackend, sin GPU."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from generate import efforts as EF
from generate.backends import GenRequest, GenResult, VLLMBackend


class Scripted:
    """Devuelve respuestas fijadas por pasada y guarda las peticiones recibidas."""

    def __init__(self, passes):
        self.passes, self.seen = list(passes), []

    def generate(self, reqs):
        self.seen.append(reqs)
        return self.passes.pop(0)[: len(reqs)]


def _req():
    return GenRequest([{"role": "user", "content": "q"}], max_tokens=99)


def test_finished_within_budget_keeps_answer_only():
    be = Scripted([[GenResult("<think>\nhmm\n</think>\n\nFinal answer: B", 10, 40, finish_reason="stop")]])
    (g,) = EF.run_with_effort(be, [_req()], EF.EFFORTS["think_low"])
    assert g.text == "Final answer: B" and g.out_tokens == 40 and 0 < g.reasoning_tokens < 40
    assert len(be.seen) == 1 and be.seen[0][0].max_tokens == 512 and be.seen[0][0].enable_thinking


def test_reasoning_cut_is_closed_and_answered():
    be = Scripted(
        [
            [GenResult("<think>\nlong reasoning", 10, 512, finish_reason="length")],
            [GenResult("Final answer: C", 0, 6, finish_reason="stop")],
        ]
    )
    (g,) = EF.run_with_effort(be, [_req()], EF.EFFORTS["think_low"])
    cont = be.seen[1][0]
    assert cont.prefix == "<think>\nlong reasoning" + EF.CLOSE_THINK and cont.max_tokens == 1024
    assert cont.enable_thinking  # no reinyectar el bloque vacío de Qwen3 delante del prefijo
    assert g.text == "Final answer: C" and g.out_tokens == 518 and g.finish_reason == "stop"


def test_answer_cut_after_reasoning_is_continued_without_closing_again():
    be = Scripted(
        [
            [GenResult("<think>\nok\n</think>\n\nThe answer", 10, 512, finish_reason="length")],
            [GenResult(" is 4. Final answer: 4", 0, 8, finish_reason="stop")],
        ]
    )
    (g,) = EF.run_with_effort(be, [_req()], EF.EFFORTS["think_low"])
    assert be.seen[1][0].prefix.endswith("The answer") and EF.CLOSE_THINK not in be.seen[1][0].prefix
    assert g.text == "The answer is 4. Final answer: 4"


def test_nothink_uses_caller_cap():
    be = Scripted([[GenResult("Final answer: A", 10, 5)]])
    (g,) = EF.run_with_effort(be, [_req()], EF.EFFORTS["nothink"])
    assert be.seen[0][0].max_tokens == 99 and be.seen[0][0].enable_thinking is False
    assert g.text == "Final answer: A"


def test_nothink_cut_forces_final_answer():
    """Corte duro sin thinking: se continúa con «Final answer:» y hasta force_tokens tokens."""
    be = Scripted(
        [
            [GenResult("Let me compute 2+2, which", 10, 110, finish_reason="length")] * 2,
            [GenResult(" 4", 0, 2, finish_reason="stop")],
        ]
    )
    g, h = EF.run_with_effort(
        be, [_req(), _req()], EF.EFFORTS["nothink"], force_tokens=32, force_mask=[True, False]
    )
    (cont,) = be.seen[1]  # solo la petición con máscara True
    assert (
        cont.prefix.endswith("which" + EF.FORCE_ANSWER)
        and cont.max_tokens == 32
        and cont.enable_thinking is False
    )
    assert g.text.endswith("Final answer: 4") and g.out_tokens == 112 and g.finish_reason == "forced"
    assert h.finish_reason == "length" and h.out_tokens == 110
    # sin force_tokens no hay segunda pasada
    be = Scripted([[GenResult("cut", 10, 110, finish_reason="length")]])
    (g,) = EF.run_with_effort(be, [_req()], EF.EFFORTS["nothink"])
    assert len(be.seen) == 1 and g.finish_reason == "length"


class _Tok:
    def __init__(self, gen_prompt):
        self.gen_prompt = gen_prompt

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        return "<user>" + messages[-1]["content"] + self.gen_prompt


def _backend(gen_prompt, always):
    b = object.__new__(VLLMBackend)  # sin cargar vLLM
    b.tok, b.always_thinks = _Tok(gen_prompt), always
    return b


def test_prompt_prefix_and_forced_empty_thinking():
    r = GenRequest([{"role": "user", "content": "q"}], enable_thinking=False)
    # DeepSeek-R1: la plantilla no abre <think>; GLM-Z1: la plantilla ya lo abre
    assert _backend("<A>", True)._prompt(r) == "<user>q<A><think>\n\n</think>\n\n"
    assert _backend("<A>\n<think>", True)._prompt(r) == "<user>q<A>\n<think>\n</think>\n\n"
    assert _backend("<A>", False)._prompt(r) == "<user>q<A>"
    cont = GenRequest([{"role": "user", "content": "q"}], enable_thinking=True, prefix="<think>x</think>")
    assert _backend("<A>", True)._prompt(cont) == "<user>q<A><think>x</think>"
