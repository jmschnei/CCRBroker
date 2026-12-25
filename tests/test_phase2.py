import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import pandas as pd

from generate import build_queries as BQ
from generate import configroute as CR
from generate import multilingual as ML
from generate import phase2 as P2
from generate.backends import GenResult, MockBackend
from routedata.schema import validate


class JudgeMock:
    name = "judge"

    def generate(self, reqs):
        return [GenResult('{"score": 0.8}', 10, 5) for _ in reqs]


def test_build_queries():
    mmlu = pd.DataFrame(
        {
            "question": ["2+2?", "Capital?"],
            "options": [["3", "4"], ["Rom", "Paris"]],
            "answer": ["B", "B"],
            "category": ["math", "geo"],
        }
    )
    q = BQ.normalize(mmlu, "mmlu_pro", BQ.SOURCES["mmlu_pro"])
    assert validate(q, "queries") == [] and q.answer.tolist() == ["B", "B"]
    gp = pd.DataFrame(
        {
            "Question": ["q"] * 20,
            "Correct Answer": ["RIGHT"] * 20,
            "Incorrect Answer 1": ["w1"] * 20,
            "Incorrect Answer 2": ["w2"] * 20,
            "Incorrect Answer 3": ["w3"] * 20,
        }
    )
    g = BQ.normalize(gp, "gpqa_diamond", BQ.SOURCES["gpqa_diamond"], seed=3)
    for _, r in g.iterrows():  # la letra dorada apunta a la opción correcta
        assert json.loads(r.options)["ABCD".index(r.answer)] == "RIGHT"
    he = pd.DataFrame(
        {
            "prompt": ["def f(x):\n    pass"],
            "test": ["def check(f):\n    assert f(1)==2"],
            "entry_point": ["f"],
        }
    )
    c = BQ.normalize(he, "humaneval", BQ.SOURCES["humaneval"])
    assert "check(f)" in json.loads(c.meta[0])["tests"]
    from generate.verifiers import verify

    ok, src = verify(
        "code", "```python\ndef f(x):\n    return x+1\n```", "", tests=json.loads(c.meta[0])["tests"]
    )
    assert ok == 1.0
    Q = np.array([[1, 1, 1], [0, 0, 0], [1, 0, 1.0]])
    d = BQ.assign_empirical_difficulty(q.assign(x=0).iloc[:1].reindex([0, 0, 0]).reset_index(drop=True), Q)
    assert d.difficulty.tolist() == ["easy", "hard", "medium"]


def test_sample_queries():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "query_id": [f"q{i}" for i in range(500)],
            "domain": rng.choice(["a", "b"], 500),
            "difficulty": rng.choice(["e", "h"], 500),
        }
    )
    out = CR.sample_queries({"s": df}, {"s": 100}, seed=1)
    assert len(out) <= 100 and {"domain", "difficulty"} <= set(out.columns) and out.query_id.is_unique
    # la mezcla de dominios se mantiene aproximadamente
    assert abs((out.domain == "a").mean() - (df.domain == "a").mean()) < 0.12


def test_grid_no_duplicate_configs():
    models = {
        "t": dict(revision="r", price_in=0, price_out=0, thinking=True),
        "n": dict(revision="r", price_in=0, price_out=0, thinking=False),
    }
    g = CR.build_config_grid(models, budgets=(100, 500, None), efforts=("nothink", "think_low", "think_mid"))
    assert g.config_id.is_unique and len(g) == (3 + 2) + 3  # t: 3 nothink + 2 think ; n: 3 nothink
    assert g[g.effort.str.startswith("think")].budget.isna().all()


def test_multilingual():
    q = BQ.normalize(
        pd.DataFrame(
            {
                "question": ["What is 12 plus 5?"],
                "options": [["16", "17"]],
                "answer": ["B"],
                "category": ["m"],
            }
        ),
        "mmlu_pro",
        BQ.SOURCES["mmlu_pro"],
    )
    good = lambda p: (
        "¿Cuánto es 12 más 5?" if "12" in p else ("16" if "16" in p else "17" if "17" in p else "x")
    )
    t, ctrl = ML.translate_queries(q, "es", good, back_fn=lambda p: "What is 12 plus 5?")
    assert t.language[0] == "es" and not ctrl.needs_review[0] and t.answer[0] == "B"
    bad = lambda p: "¿Cuánto es 13 más 5?"  # cambia un número -> a revisión humana
    _, ctrl2 = ML.translate_queries(q, "es", bad)
    assert ctrl2.needs_review[0]


def test_pilot_judge_audit():
    rng = np.random.default_rng(0)
    n = 60
    q = pd.DataFrame(
        {
            "query_id": [f"q{i}" for i in range(n)],
            "text": [f"t{i}" for i in range(n)],
            "options": [json.dumps(["a", "b", "c", "d"]) if i < 30 else "" for i in range(n)],
            "answer": ["A" if i < 30 else "ref" for i in range(n)],
            "domain": ["math" if i % 2 else "sci" for i in range(n)],
            "source_dataset": "s",
            "language": "en",
            "meta": [
                json.dumps({"task_type": "mc", "difficulty": float(rng.random())})
                if i < 30
                else json.dumps({"task_type": "open", "difficulty": float(rng.random())})
                for i in range(n)
            ],
        }
    )
    models = {
        "small": dict(revision="r", price_in=0.1, price_out=0.2, thinking=False),
        "big": dict(revision="r", price_in=1, price_out=2, thinking=True),
    }
    cfgs = CR.build_config_grid(models, budgets=(100, None), efforts=("nothink", "think_low"))
    skills = {"small": 0.4, "big": 0.85}
    with tempfile.TemporaryDirectory() as d:
        resp = CR.run(q, cfgs, lambda m, r: MockBackend(m, skills[m]), d, batch=20, log=lambda *_: None)
        assert (resp.label_source == "pending_judge").sum() == (n - 30) * len(cfgs)  # abiertas -> juez
        rep = P2.analyze_pilot(q, cfgs, resp, n_full=8000, tp_by_model={"big": 4})
        assert rep.gpu_hours_full.min() > 0 and rep.decode_tps_agg.notna().all()
        lab = P2.apply_judges(q, resp, [JudgeMock(), JudgeMock()])
        assert (lab.correct == 0.8).all()
        full = P2.overlay_labels(resp, lab)
        assert full.label_source.eq("pending_judge").sum() == 0
        sheet = P2.export_audit(full, q, lab, n=40, out_dir=os.path.join(d, "audit"))
        assert "model" not in "".join(sheet.columns) and "config_id" not in sheet.columns  # ciega
        assert "0.75: Correct and useful" in open(os.path.join(d, "audit/RUBRIC.md"), encoding="utf-8").read()
        s = pd.read_csv(os.path.join(d, "audit/audit_sheet.csv"))
        s["human_score_a"] = 1.0
        s["human_score_b"] = 1.0
        s.to_csv(os.path.join(d, "audit/done.csv"), index=False)
        met, merged = P2.import_audit(
            os.path.join(d, "audit/done.csv"), os.path.join(d, "audit/audit_key_PRIVATE.csv")
        )
        assert met["n"] > 0 and "kappa_annotators" in met and len(merged) == met["n"]
        hl = P2.human_label_layer(merged)
        assert (hl.label_source == "human").all()
        g = P2.gates(rep, {"pearson": 0.85, "kappa": 0.75}, big_models=("big",))
        assert g["juez_vs_humano"][0]
        assert "GPU-horas" in P2.render_report_md(rep, g)


def test_prepare_then_parallel_pilot_per_model():
    """`prepare` fija consultas y rejilla completa; cada `pilot --models m` solo escribe su shard."""
    import yaml

    from generate import run_phase2 as RP
    from routedata.schema import load_table, save_table

    mmlu = pd.DataFrame(
        {
            "question": [f"q{i}?" for i in range(12)],
            "options": [["a", "b"]] * 12,
            "answer": ["B"] * 12,
            "category": ["x"] * 12,
        }
    )
    arena = pd.DataFrame({"turns": [[{"content": f"write {i}"}] for i in range(4)], "cluster": ["c"] * 4})
    q = pd.concat(
        [
            BQ.normalize(mmlu, "mmlu_pro", BQ.SOURCES["mmlu_pro"]),
            BQ.normalize(arena, "arena_hard", BQ.SOURCES["arena_hard"]),
        ],
        ignore_index=True,
    )
    assert validate(q, "queries") == [] and json.loads(q.meta.iloc[-1])["task_type"] == "open"
    with tempfile.TemporaryDirectory() as d:
        pool = {
            "gpu": {"type": "H100", "usd_per_hour": 3.49, "price_date": "x"},
            "models": {
                "a": {"revision": "r", "thinking": True},
                "b": {"revision": "r", "thinking": False},
            },
        }
        cfg = {"n_pilot": 10, "efforts": ["nothink", "think_low"], "budgets_tokens": [100, None], "seed": 0}
        for name, obj in (("pool.yaml", pool), ("cfg.yaml", cfg)):
            yaml.safe_dump(obj, open(os.path.join(d, name), "w"))
        save_table(q, os.path.join(d, "src", "queries"))
        out = os.path.join(d, "run")
        common = ["--pool", f"{d}/pool.yaml", "--cfg", f"{d}/cfg.yaml", "--queries", f"{d}/src", "--out", out]
        RP.main(["prepare", *common])
        full = load_table(os.path.join(out, "configs"))
        assert sorted(full.groupby("model").size().to_dict().items()) == [("a", 3), ("b", 2)]
        for m in ("b", "a"):
            RP.main(["pilot", *common, "--backend", "mock", "--models", m])
        assert len(load_table(os.path.join(out, "configs"))) == len(full)  # no se sobrescribe
        r = CR.load_responses(out)
        assert len(r) == 10 * len(full) and r.query_id.nunique() == 10
        assert sorted(f for f in os.listdir(out) if f.startswith("responses_")) == [
            "responses_a.jsonl",
            "responses_b.jsonl",
        ]
        import subprocess
        import sys

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        bd = subprocess.run(
            [sys.executable, os.path.join(root, "scripts/pilot_breakdown.py"), out, "think_low"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert "a|think_low|def" in bd and "mmlu_pro" in bd
        before = CR.load_responses(out)
        RP.main(["rescore", "--run-dir", out])
        RP.main(["rescore", "--run-dir", out])  # idempotente: siempre parte de la copia .bak
        after = CR.load_responses(out)
        assert len(after) == len(before) and os.path.exists(os.path.join(out, "responses_a.jsonl.bak"))
        assert after.correct.fillna(-1).tolist() == before.correct.fillna(-1).tolist()
        bak = os.path.join(out, "responses_a.jsonl.bak")
        rows = [json.loads(x) for x in open(bak)]
        i = next(k for k, x in enumerate(rows) if x["label_source"] == "verifier")
        rows[i]["correct"] = 1.0 - rows[i]["correct"]  # simula una etiqueta que cambia
        open(bak, "w").writelines(json.dumps(x) + "\n" for x in rows)
        diff = subprocess.run(
            [sys.executable, os.path.join(root, "scripts/pilot_label_diff.py"), out],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert rows[i]["config_id"] in diff and "extraído:" in diff
        # forget + pilot: solo se regeneran las configuraciones olvidadas
        n_before = len(CR.load_responses(out))
        RP.main(["forget", "--run-dir", out, "--match", "|nothink|100"])
        left = CR.load_responses(out)
        assert not left.config_id.str.contains("|nothink|100", regex=False).any()
        assert os.path.exists(os.path.join(out, "responses_a.jsonl.forgotten"))
        assert not any("|nothink|100" in json.loads(x)["config_id"] for x in open(bak))
        RP.main(["pilot", *common, "--backend", "mock"])
        again = CR.load_responses(out)
        assert len(again) == n_before and again.duplicated(["query_id", "config_id"]).sum() == 0


def test_math_verifier_reads_thinking_style_answers():
    """Qwen3 con thinking cierra con «**Final Answer**» y \\boxed{...} en otra línea."""
    from generate.verifiers import extract_letter, verify_math

    ok = [
        ("razono...\n\n**Final Answer**\n\\[\n\\boxed{12}\n\\]", "12"),
        ("**Final Answer:** $\\boxed{\\frac{1}{2}}$", "\\frac{1}{2}"),
        ("Final answer: \\dfrac{1}{2}", "\\frac12"),
        ("Final answer: 0.5", "\\frac{1}{2}"),
        ("Final answer: \\left( 3, \\frac{\\pi}{2} \\right)", "\\left( 3, \\frac{\\pi}{2} \\right)"),
        ("Final answer: 10,080", "10080"),
        ("Final answer: 90^\\circ", "90"),
        ("the answer is \\boxed{-\\frac{2}{3}}", "-\\frac{2}{3}"),
    ]
    for text, gold in ok:
        assert verify_math(text, gold) == 1.0, (text, gold)
    assert verify_math("Final answer: 7", "8") == 0.0
    assert verify_math("Final answer: \\boxed{\\frac{1}{3}}", "\\frac{1}{2}") == 0.0
    assert extract_letter("**Final Answer**\n\\boxed{D}") == "D"
    assert extract_letter("**Final Answer:** (C)") == "C"
    # Qwen2.5-Coder: delimitadores \\( \\) y unidades en la referencia
    assert verify_math("Final answer: \\( 32 \\)", "32") == 1.0
    assert verify_math("Final answer: \\(\\frac{13}{18}\\)", "\\frac{13}{18}") == 1.0
    assert verify_math("Final answer: 5.4", "5.4 \\text{ cents}") == 1.0
    assert verify_math("Final answer: \\(\\sqrt{2}\\)", "2") == 0.0


def test_budget_hard_cap_and_efforts_by_model():
    """Con presupuesto y sin thinking, max_tokens = ceil(1.1 × presupuesto); `efforts` por modelo."""
    from generate.backends import GenResult

    class Rec:
        def __init__(self):
            self.max_tokens = []

        def generate(self, reqs):
            self.max_tokens += [r.max_tokens for r in reqs]
            return [GenResult(text="Final answer: A", in_tokens=3, out_tokens=5) for _ in reqs]

    grid = CR.build_config_grid(
        {
            "m": {"revision": "r", "price_in": 0, "price_out": 0, "thinking": True},
            "d": {"revision": "r", "price_in": 0, "price_out": 0, "thinking": True, "efforts": ["think_low"]},
        },
        budgets=(100, None),
        efforts=("nothink", "think_low"),
    )
    assert sorted(grid.config_id) == ["d|think_low|def", "m|nothink|100", "m|nothink|def", "m|think_low|def"]
    q = pd.DataFrame(
        {
            "query_id": ["q1"],
            "text": ["2+2?"],
            "options": [""],
            "answer": ["4"],
            "meta": ['{"task_type": "math"}'],
        }
    )
    for cap, expected in ((1.1, 110), (None, 4096)):
        rec = Rec()
        with tempfile.TemporaryDirectory() as d:
            CR.run(
                q,
                grid[grid.config_id == "m|nothink|100"],
                lambda m, r, rec=rec: rec,
                d,
                budget_cap=cap,
                log=lambda *_: None,
            )
        assert rec.max_tokens == [expected]


if __name__ == "__main__":
    for t in (
        test_build_queries,
        test_sample_queries,
        test_grid_no_duplicate_configs,
        test_multilingual,
        test_pilot_judge_audit,
    ):
        t()
        print("OK ", t.__name__)


def test_drop_duplicates_across_compares_text_not_per_source_ids():
    """cluster_id de normalize se numera por fuente: no debe descartar consultas distintas."""
    import pandas as pd

    from generate import build_queries as BQ
    from routedata.splits import dedup_groups

    parts = []
    for name, n in (("a", 50), ("b", 20), ("c", 10)):
        t = [f"{name} question {i}" for i in range(n)]
        parts.append(pd.DataFrame(dict(text=t, source_dataset=name, cluster_id=dedup_groups(t))))
    dup = pd.DataFrame(dict(text=["A   Question 3"], source_dataset="c", cluster_id=[0]))
    q = BQ.drop_duplicates_across(pd.concat(parts + [dup], ignore_index=True))
    assert len(q) == 80
    assert q.source_dataset.value_counts().to_dict() == {"a": 50, "b": 20, "c": 10}
    assert q.cluster_id.is_unique


def test_judge_request_without_reference_and_merge_agreement():
    from generate.judge import judge_request

    r = judge_request("Write a poem", "", "roses")
    assert "REFERENCE" not in r.messages[0]["content"] and r.enable_thinking is False
    assert "REFERENCE:\n42" in judge_request("6*7?", "42", "42").messages[0]["content"]
    key = {"query_id": ["q1", "q2", "q3", "q4"], "config_id": ["c"] * 4, "run_id": ["p"] * 4}
    raw = pd.concat(
        [
            pd.DataFrame({**key, "judge": "A", "score": [1.0, 0.0, 1.0, 0.0]}),
            pd.DataFrame({**key, "judge": "B", "score": [1.0, 0.0, 1.0, np.nan]}),
            pd.DataFrame({**key, "judge": "C", "score": [0.0, 1.0, 0.0, 1.0]}),
        ],
        ignore_index=True,
    )
    lab, agree = P2.merge_judge_scores(raw)
    assert lab.set_index("query_id").n_judges.to_dict() == {"q1": 3, "q2": 3, "q3": 3, "q4": 2}
    assert np.isclose(lab.set_index("query_id").correct["q4"], 0.5)
    k = {(p["a"], p["b"]): p for p in agree["pairs"]}
    assert k[("A", "B")]["n"] == 3 and np.isclose(k[("A", "B")]["kappa"], 1.0)
    assert np.isclose(agree["min_kappa"], k[("A", "C")]["kappa"]) and agree["min_kappa"] < 0
    assert np.isclose(agree["judges"]["B"]["missing"], 0.25)


def test_judge_one_job_per_judge_then_merge_and_report():
    """`judge --judge j` por juez (subsample por consulta) → `judge-merge` → puerta de acuerdo en REPORT."""
    import yaml

    from generate import run_phase2 as RP
    from routedata.schema import save_table

    mmlu = pd.DataFrame(
        {
            "question": [f"q{i}?" for i in range(6)],
            "options": [["a", "b"]] * 6,
            "answer": ["B"] * 6,
            "category": ["x"] * 6,
        }
    )
    arena = pd.DataFrame({"turns": [[{"content": f"write {i}"}] for i in range(10)], "cluster": ["c"] * 10})
    q = pd.concat(
        [
            BQ.normalize(mmlu, "mmlu_pro", BQ.SOURCES["mmlu_pro"]),
            BQ.normalize(arena, "arena_hard", BQ.SOURCES["arena_hard"]),
        ],
        ignore_index=True,
    )
    with tempfile.TemporaryDirectory() as d:
        pool = {
            "gpu": {"type": "H100", "usd_per_hour": 3.49, "price_date": "x"},
            "models": {"a": {"revision": "r", "thinking": False}},
            "judges": [{"name": "org/j1", "revision": "r", "tp": 2}, {"name": "org/j2", "revision": "r"}],
        }
        cfg = {
            "n_pilot": 16,
            "efforts": ["nothink"],
            "budgets_tokens": [100, None],
            "seed": 0,
            "judge_subsample": 0.5,
        }
        for name, obj in (("pool.yaml", pool), ("cfg.yaml", cfg)):
            yaml.safe_dump(obj, open(os.path.join(d, name), "w"))
        save_table(q, os.path.join(d, "src", "queries"))
        out = os.path.join(d, "run")
        P, C = ["--pool", f"{d}/pool.yaml"], ["--cfg", f"{d}/cfg.yaml"]
        RP.main(["prepare", *P, *C, "--queries", f"{d}/src", "--out", out])
        RP.main(["pilot", *P, *C, "--queries", f"{d}/src", "--out", out, "--backend", "mock"])
        for j in ("org/j1", "org/j2"):
            RP.main(["judge", "--run-dir", out, *P, *C, "--judge", j, "--backend", "mock"])
        s1 = pd.read_json(os.path.join(out, "judge_scores_org_j1.jsonl"), lines=True)
        assert s1.query_id.nunique() == 5 and len(s1) == 5 * 2  # mitad de las 10 abiertas × 2 configs
        old = s1.drop(columns="prompt").assign(judge="org/old")  # puntuaciones de un prompt anterior
        old.to_json(os.path.join(out, "judge_scores_org_old.jsonl"), orient="records", lines=True)
        assert (s1.prompt == "rubric-v1").all()
        lab, agree = RP._judge_merge(out)
        assert "org/old" not in agree["judges"] and agree["threshold"] == 0.75
        assert len(lab) == 10 and (lab.n_judges == 2).all() and len(agree["pairs"]) == 1
        RP.main(["report", "--run-dir", out, *P, *C])
        rep = open(os.path.join(out, "REPORT.md"), encoding="utf-8").read()
        assert "acuerdo_entre_jueces" in rep and "judge_mean" in rep
        # por parejas contra una configuración base: las puntuaciones de la rúbrica quedan omitidas
        yaml.safe_dump({**cfg, "judge_baseline": "a|nothink|def"}, open(os.path.join(d, "cfg.yaml"), "w"))
        for j in ("org/j1", "org/j2"):
            RP.main(["judge", "--run-dir", out, *P, *C, "--judge", j, "--backend", "mock"])
        lab, agree = RP._judge_merge(out, baseline="a|nothink|def")
        assert agree["prompt"] == "pairwise-v1|a|nothink|def" and len(lab) == 10
        assert agree["judges"]["org/j1"]["consistent"] == 0.0  # el mock siempre elige A
        # auditoría humana por parejas: hoja ciega con A/B al azar y la base sin auditar
        RP.main(["audit-export", "--run-dir", out, *C, "--n", "4"])
        sheet = pd.read_csv(os.path.join(out, "audit/audit_sheet.csv"))
        key = pd.read_csv(os.path.join(out, "audit/audit_key_PRIVATE.csv"))
        assert len(sheet) == 4 and {"response_a", "response_b", "human_winner_a"} <= set(sheet.columns)
        assert "config_id" not in sheet.columns and not key.config_id.eq("a|nothink|def").any()
        assert "`A`, `B` o `tie`" in open(os.path.join(out, "audit/RUBRIC.md"), encoding="utf-8").read()
        k = key.set_index("item_id").response_is
        sheet["human_winner_a"] = [k[i] for i in sheet.item_id]  # anotador 1: gana la auditada
        sheet["human_winner_b"] = ["tie", "Empate", k[sheet.item_id[2]], "x"]  # «x» no cuenta
        sheet.to_csv(os.path.join(out, "audit/done.csv"), index=False)
        RP.main(["audit-import", "--run-dir", out, *C, "--sheet", os.path.join(out, "audit/done.csv")])
        met = json.load(open(os.path.join(out, "judge_vs_human.json")))
        assert met["mode"] == "pairwise" and met["n"] == 3
        hl = pd.read_json(os.path.join(out, "labels_human.jsonl"), lines=True)
        assert sorted(hl.correct.tolist()) == [0.75, 0.75, 1.0] and (hl.label_source == "human").all()


def test_pairwise_against_baseline_both_orders():
    """Parejas contra la base: dos órdenes por ítem, la base vale 0,5 y queda fuera del acuerdo."""
    import re

    class Prefers:  # prefiere la respuesta que contiene «good»; empate si ninguna o ambas
        def __init__(self, name):
            self.name = name

        def generate(self, reqs):
            out = []
            for r in reqs:
                c = r.messages[0]["content"]
                a = re.search(r"RESPONSE A:\n(.*)\n\nRESPONSE B:", c, re.S).group(1)
                b = c.split("RESPONSE B:\n", 1)[1]
                w = (
                    "A"
                    if "good" in a and "good" not in b
                    else "B"
                    if "good" in b and "good" not in a
                    else "tie"
                )
                out.append(GenResult(f'{{"winner": "{w}"}}', 10, 3))
            return out

    class AlwaysA:  # sesgo de posición puro
        name = "biased"

        def generate(self, reqs):
            return [GenResult('{"winner": "A"}', 10, 3) for _ in reqs]

    items = pd.DataFrame(
        {
            "query_id": ["q1"] * 3 + ["q2"] * 3,
            "config_id": ["base", "x", "y"] * 2,
            "run_id": ["p"] * 6,
            "text": ["Q1"] * 3 + ["Q2"] * 3,
            "answer": [""] * 6,
            "response_text": ["meh", "good one", "bad", "good", "good too", "meh"],
        }
    )
    s = P2.score_pairwise(items, Prefers("j1"), "base", batch=2).set_index(["query_id", "config_id"])
    assert s.score.to_dict() == {
        ("q1", "base"): 0.5,
        ("q1", "x"): 1.0,
        ("q1", "y"): 0.5,
        ("q2", "base"): 0.5,
        ("q2", "x"): 0.5,
        ("q2", "y"): 0.0,
    }
    assert s.consistent.dropna().eq(1.0).all() and s.baseline.sum() == 2
    assert s.prompt.iloc[0] == "pairwise-v1|base"
    b = P2.score_pairwise(items, AlwaysA(), "base")
    assert b.loc[~b.baseline, "score"].eq(0.5).all() and b.loc[~b.baseline, "consistent"].eq(0.0).all()
    lab, agree = P2.merge_judge_scores(pd.concat([s.reset_index(), b], ignore_index=True))
    assert len(lab) == 6 and agree["pairs"][0]["n"] == 4  # la base no cuenta para el acuerdo
    assert agree["judges"]["biased"]["consistent"] == 0.0 and agree["judges"]["j1"]["consistent"] == 1.0


def test_full_scale_sources_normalize():
    """Fuentes de la escala completa: MATH (respuesta del \\boxed), MBPP (asserts como tests), BBH
    (respuesta exacta) y Arena-Hard v2 (prompt directo)."""
    from generate.prompts import build_messages
    from generate.verifiers import verify, verify_exact

    math = pd.DataFrame(
        {
            "problem": ["1+1?"],
            "solution": ["So it is $\\boxed{\\frac{1}{2}}$."],
            "type": ["Algebra"],
            "level": ["Level 5"],
        }
    )
    q = BQ.normalize(math, "math", BQ.SOURCES["math"])
    assert q.answer[0] == "\\frac{1}{2}" and q.difficulty[0] == "hard" and validate(q, "queries") == []
    mb = pd.DataFrame(
        {
            "text": ["Add two numbers."],
            "test_list": [["assert add(1, 2) == 3", "assert add(0, 0) == 0"]],
            "test_setup_code": [""],
        }
    )
    q = BQ.normalize(mb, "mbpp", BQ.SOURCES["mbpp"])
    meta = json.loads(q.meta[0])
    assert meta["task_type"] == "code" and "assert add(1, 2) == 3" in q.text[0]
    msgs, ttype = build_messages(q.iloc[0])
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    assert ttype == "code" and verify(ttype, good, "", tests=meta["tests"])[0] == 1.0
    assert verify(ttype, good.replace("a + b", "a - b"), "", tests=meta["tests"])[0] == 0.0
    bbh = pd.DataFrame(
        {"input": ["What is 2-5?", "Is it valid?"], "target": ["-3", "valid"], "_config": ["x", "y"]}
    )
    q = BQ.normalize(bbh, "bbh", BQ.SOURCES["bbh"])
    msgs, ttype = build_messages(q.iloc[0])
    assert ttype == "exact" and "Final answer" in msgs[-1]["content"] and q.category.tolist() == ["x", "y"]
    assert verify_exact("Final answer: -3", "-3") == 1.0 and verify_exact("Final answer: 3", "-3") == 0.0
    assert (
        verify_exact("Final answer: (B)", "(B)") == 1.0
        and verify_exact("Final answer: Valid.", "valid") == 1.0
    )
    v2 = pd.DataFrame(
        {"prompt": ["Write a haiku"], "subcategory": ["creative_writing"], "language": ["English"]}
    )
    q = BQ.normalize(v2, "arena_hard_v2", BQ.SOURCES["arena_hard_v2"])
    assert q.text[0] == "Write a haiku" and json.loads(q.meta[0])["task_type"] == "open"


def test_mark_private_per_source():
    from routedata.adapters.base import EvalOnlyError, assert_trainable

    q = pd.DataFrame(
        {
            "query_id": [f"q{i}" for i in range(30)],
            "source_dataset": ["a"] * 20 + ["b"] * 10,
            "meta": [json.dumps({"task_type": "mc"})] * 30,
            "eval_only": False,
        }
    )
    p = BQ.mark_private(q, 0.1, seed=0)
    assert p.groupby("source_dataset").eval_only.sum().to_dict() == {"a": 2, "b": 1}
    assert all(json.loads(m).get("private") for m in p.loc[p.eval_only, "meta"])
    assert BQ.mark_private(q, 0.1, seed=0).eval_only.tolist() == p.eval_only.tolist()  # reproducible
    try:
        assert_trainable(p)
        raise AssertionError("debía impedir entrenar con la partición privada")
    except EvalOnlyError:
        pass
    assert_trainable(p[~p.eval_only])


def test_judge_resumes_by_query_chunks():
    """El juez guarda por bloques de consultas y, si se corta, continúa sin repetir lo hecho."""
    from generate import run_phase2 as RP

    class Counting:
        name = "org/j"

        def __init__(self, fail_after=None):
            self.calls, self.fail_after = 0, fail_after

        def generate(self, reqs):
            self.calls += 1
            if self.fail_after is not None and self.calls > self.fail_after:
                raise RuntimeError("tiempo agotado")
            return [GenResult('{"winner": "A"}', 10, 3) for _ in reqs]

    n = 6
    items = pd.DataFrame(
        {
            "query_id": np.repeat([f"q{i}" for i in range(n)], 3),
            "config_id": ["base", "x", "y"] * n,
            "run_id": "p",
            "text": "Q",
            "answer": "",
            "response_text": "r",
        }
    )
    cfg = {"judge_baseline": "base", "batch": 64, "seed": 0}
    with tempfile.TemporaryDirectory() as d:
        try:
            RP._judge_resumable(d, items, Counting(fail_after=1), "org/j", cfg, chunk_queries=2)
        except RuntimeError:
            pass
        path = os.path.join(d, "judge_scores_org_j.jsonl")
        assert pd.read_json(path, lines=True).query_id.nunique() == 2  # solo el primer bloque
        jb = Counting()
        RP._judge_resumable(d, items, jb, "org/j", cfg, chunk_queries=2)
        s = pd.read_json(path, lines=True)
        assert jb.calls == 2 and len(s) == 3 * n and not s.duplicated(["query_id", "config_id"]).any()
        RP._judge_resumable(d, items, Counting(fail_after=0), "org/j", cfg, chunk_queries=2)  # nada que hacer
        RP._judge_resumable(d, items, Counting(), "org/j", {**cfg, "judge_baseline": "x"}, chunk_queries=2)
        assert os.path.exists(path + ".stale")  # otra base: se aparta y se empieza de cero
