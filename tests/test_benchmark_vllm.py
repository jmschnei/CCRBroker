"""benchmark_vllm: prompts únicos y separación de prefill/decode, sin GPU (backend y reloj simulados)."""

import pytest

import scripts.benchmark_vllm as bench
from generate.backends import GenResult


class WhitespaceTokenizer:
    @staticmethod
    def encode(text):
        return text.split()

    @staticmethod
    def decode(tokens):
        return " ".join(tokens)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeBackend:
    """Prefill a PREFILL tok/s y decode a DECODE tok/s; avanza el reloj simulado."""

    PREFILL, DECODE = 10_000.0, 2_000.0

    def __init__(self, clock):
        self.clock = clock
        self.requests = []

    def generate(self, reqs):
        self.requests.extend(reqs)
        out = []
        for r in reqs:
            n_in = len(r.messages[0]["content"].split())
            # sin ignore_eos el modelo "se para" pronto, como los modelos reales
            n_out = r.max_tokens if r.ignore_eos else min(r.max_tokens, 7)
            out.append(GenResult(text="", in_tokens=n_in, out_tokens=n_out))
        n_in = sum(o.in_tokens for o in out)
        n_out = sum(o.out_tokens for o in out)
        self.clock.t += n_in / self.PREFILL + n_out / self.DECODE
        return out


def test_prompts_are_distinct_and_exact_length():
    prompts = bench._build_prompts(WhitespaceTokenizer(), 30, 5)
    assert len(set(prompts)) == 5
    assert all(len(p.split()) == 30 for p in prompts)


def test_measure_level_separates_prefill_and_decode(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(bench.time, "perf_counter", clock)
    backend = FakeBackend(clock)

    level, next_id = bench.measure_level(
        backend,
        WhitespaceTokenizer(),
        concurrency=4,
        rounds=2,
        input_tokens=100,
        output_tokens=50,
        thinking=None,
        seed=0,
        next_id=0,
    )

    # el token de salida de la pasada de prefill no sesga el prefill
    assert level["prefill_tokens_per_second"] == pytest.approx(FakeBackend.PREFILL)
    assert level["decode_tokens_per_second"] == pytest.approx(FakeBackend.DECODE)
    assert level["output_tokens_per_request"] == 50  # longitud fija gracias a ignore_eos
    assert next_id == 4 * 2 * 2
    prompts = [r.messages[0]["content"] for r in backend.requests]
    assert len(set(prompts)) == len(prompts)  # nada reutilizable por la caché de prefijos
    assert all(r.max_tokens == 1 for r in backend.requests if not r.ignore_eos)


def test_prices_charge_input_and_output_by_their_own_throughput():
    level = {"prefill_tokens_per_second": 10_000.0, "decode_tokens_per_second": 1_000.0}
    p = bench._prices(level, usd_h=3.6, n_gpus=1, utilization=1.0)
    # 3,6 USD/h = 0,001 USD/s → 1 M tokens: 100 s de prefill, 1 000 s de decode
    assert p["usd_per_million_input_tokens"] == pytest.approx(0.1)
    assert p["usd_per_million_output_tokens"] == pytest.approx(1.0)
