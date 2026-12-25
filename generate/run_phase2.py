"""CLI de la Fase 2.  Uso (desde la raíz del kit):

python -m generate.run_phase2 build-queries --cfg configs/configroute_pilot.yaml --out data/queries [--open-ended abiertas.jsonl]
python -m generate.run_phase2 prepare --pool configs/pool_openweights.yaml --cfg configs/configroute_pilot.yaml --queries data/queries --out data/pilot
python -m generate.run_phase2 pilot   --pool configs/pool_openweights.yaml --cfg configs/configroute_pilot.yaml --queries data/queries --out data/pilot [--backend vllm|mock] [--models m1,m2]
  (`prepare` fija en --out las consultas y la rejilla completa; después, un `pilot --models <m>` por
   modelo puede correr en paralelo, cada uno en su propio shard)
python -m generate.run_phase2 judge   --run-dir data/pilot --pool configs/pool_openweights.yaml --cfg configs/configroute_pilot.yaml [--judge org/nombre] [--backend vllm|mock]
  (un juez por llamada, o todos seguidos sin --judge; puntuaciones crudas en judge_scores_<juez>.jsonl.
   Con `judge_subsample` en --cfg solo se juzga esa fracción de las consultas abiertas, con todas sus
   configuraciones. Con `judge_baseline` en --cfg, comparación por parejas contra esa configuración;
   sin él, rúbrica absoluta)
python -m generate.run_phase2 judge-merge --run-dir data/pilot [--cfg configs/configroute_pilot.yaml]
  (junta los judge_scores_*.jsonl en labels_judge.jsonl y mide el acuerdo entre jueces en
   judge_agreement.json: Pearson y κ por pareja, binarizando en judge_pass_threshold de --cfg;
   omite las puntuaciones de otra versión del prompt del juez)
python -m generate.run_phase2 audit-export --run-dir data/pilot --cfg configs/configroute_pilot.yaml [--n 150]
python -m generate.run_phase2 audit-import --run-dir data/pilot --cfg configs/configroute_pilot.yaml --sheet data/pilot/audit/audit_sheet_filled.csv
  (con `judge_baseline` en --cfg, la auditoría es por parejas como el juez: A, B o tie)
python -m generate.run_phase2 rescore --run-dir data/pilot
  (vuelve a verificar las respuestas guardadas con los verificadores actuales; no ejecuta código:
   las etiquetas de HumanEval se conservan. Copia de seguridad en responses_*.jsonl.bak)
python -m generate.run_phase2 report  --run-dir data/pilot --pool configs/pool_openweights.yaml --cfg configs/configroute_pilot.yaml
"""

from __future__ import annotations

import argparse
import json
import os

import pandas as pd
import yaml

from routedata.schema import load_table, save_table

from . import build_queries as BQ
from . import configroute as CR
from . import phase2 as P2
from .backends import GenResult, MockBackend
from .prompts import build_messages
from .verifiers import verify


class _JudgeMock:
    def __init__(self, name="judge-mock"):
        self.name = name

    def generate(self, reqs):
        return [GenResult('{"score": 0.7, "winner": "A"}', 10, 5) for _ in reqs]


def _judge_file(run_dir, name):
    return os.path.join(run_dir, f"judge_scores_{name.replace('/', '_')}.jsonl")


def _judge_resumable(run_dir, items, jb, name, cfg, chunk_queries: int | None = None):
    """Puntúa con un juez por bloques de consultas y añade cada bloque a judge_scores_<juez>.jsonl,
    así un trabajo cortado por tiempo continúa donde lo dejó. Las puntuaciones de otra versión del
    prompt se apartan a .stale y se empieza de cero."""
    from .judge import prompt_version

    version = prompt_version(cfg.get("judge_baseline"))
    path = _judge_file(run_dir, name)
    done: set = set()
    if os.path.exists(path):
        old = pd.read_json(path, lines=True)
        if len(old) and old.get("prompt", pd.Series(["?"])).iloc[0] == version:
            done = set(zip(old["query_id"], old["config_id"], strict=True))
        else:
            os.replace(path, path + ".stale")
            print(f"  {os.path.basename(path)}: otra versión del prompt, apartado a .stale")
    todo_q = [
        qid
        for qid, g in items.groupby("query_id", sort=True)
        if any((qid, c) not in done for c in g["config_id"])
    ]
    n = int(chunk_queries or cfg.get("judge_chunk_queries") or 25)
    bs, sd = int(cfg.get("batch", 64)), cfg.get("seed", 0)
    print(f"{name}: {len(todo_q)} consultas por juzgar ({len(done)} respuestas ya puntuadas)")
    for i in range(0, len(todo_q), n):
        ch = items[items["query_id"].isin(set(todo_q[i : i + n]))].reset_index(drop=True)
        if cfg.get("judge_baseline"):
            sc = P2.score_pairwise(ch, jb, cfg["judge_baseline"], batch=bs, seed=sd)
        else:
            sc = P2.score_with_judge(ch, jb, batch=bs, seed=sd)
        sc = sc[[k not in done for k in zip(sc["query_id"], sc["config_id"], strict=True)]]
        with open(path, "a", encoding="utf-8") as fh:
            txt = sc.to_json(orient="records", lines=True, force_ascii=False) if len(sc) else ""
            fh.write(txt if not txt or txt.endswith("\n") else txt + "\n")
        print(
            f"  {min(i + n, len(todo_q))}/{len(todo_q)} consultas · {sc.score.isna().mean():.1%} sin puntuación",
            flush=True,
        )


def _judge_merge(run_dir, thr=None, baseline=None):
    """Junta solo las puntuaciones hechas con el prompt actual: rúbrica, o parejas contra `baseline`."""
    from .judge import PASS_THRESHOLD, prompt_version

    version = prompt_version(baseline)

    files = []
    for f in sorted(os.listdir(run_dir)):
        if not (f.startswith("judge_scores_") and f.endswith(".jsonl")):
            continue
        df = pd.read_json(os.path.join(run_dir, f), lines=True)
        ver = df["prompt"].iloc[0] if "prompt" in df and len(df) else "sin versión"
        if ver != version:
            print(f"  omitido {f}: prompt {ver}, no {version} (vuelve a lanzar ese juez)")
            continue
        files.append(df)
    if not files:
        raise SystemExit(f"no hay judge_scores_*.jsonl con el prompt {version} en {run_dir}")
    raw = pd.concat(files, ignore_index=True)
    lab, agree = P2.merge_judge_scores(raw, thr=PASS_THRESHOLD if thr is None else thr)
    agree["prompt"] = version
    lab.to_json(os.path.join(run_dir, "labels_judge.jsonl"), orient="records", lines=True)
    json.dump(agree, open(os.path.join(run_dir, "judge_agreement.json"), "w"), indent=2)
    print(f"{len(lab)} respuestas con etiqueta de juez ({len(files)} jueces, umbral {agree['threshold']:g})")
    for j, d in agree["judges"].items():
        cons = f", consistencia entre órdenes {d['consistent']:.1%}" if "consistent" in d else ""
        print(f"  {j}: sin puntuación {d['missing']:.1%}, media {d['mean_score']:.3f}{cons}")
    for p in agree["pairs"]:
        print(f"  {p['a']} ~ {p['b']}: n={p['n']} pearson={p['pearson']:.3f} kappa={p['kappa']:.3f}")
    return lab, agree


def _pool(path):
    return yaml.safe_load(open(path))


def _factory(kind, pool):
    if kind == "mock":
        sk = {m: 0.3 + 0.6 * i / max(1, len(pool["models"]) - 1) for i, m in enumerate(pool["models"])}
        return lambda m, rev: MockBackend(m, skill=sk[m])
    from .backends import VLLMBackend

    return lambda m, rev: VLLMBackend(
        m,
        rev,
        tensor_parallel_size=pool["models"][m].get("tp", 1),
        always_thinks=bool(pool["models"][m].get("always_thinks", False)),
    )


def _pilot_tables(a, cfg, pool):
    """(queries, configs) del piloto: muestra de n_pilot consultas y la rejilla de cfg['models']
    (por defecto, todo el pool)."""
    q = load_table(a.queries + "/queries" if os.path.isdir(a.queries) else a.queries)
    q = q.sample(n=min(cfg["n_pilot"], len(q)), random_state=cfg.get("seed", 0))
    names = cfg.get("models") or list(pool["models"])
    unknown = [m for m in names if m not in pool["models"]]
    if unknown:
        raise SystemExit(f"modelos fuera del pool: {unknown}")
    models = {
        m: dict(
            revision=pool["models"][m]["revision"],
            price_in=0.0,
            price_out=0.0,
            thinking=pool["models"][m]["thinking"],
            efforts=(cfg.get("efforts_by_model") or {}).get(m),
        )
        for m in names
    }
    cfgs = CR.build_config_grid(
        models,
        budgets=tuple(cfg["budgets_tokens"]),
        efforts=tuple(cfg["efforts"]),
        hardware=pool["gpu"]["type"],
        price_date=pool["gpu"]["price_date"],
    )
    return q, cfgs


def _rescore(run_dir):
    """Recalcula `correct` de las respuestas con verificador sin ejecutar código (mc, math, exact)."""
    q = load_table(os.path.join(run_dir, "queries")).set_index("query_id")
    tasks = {qid: build_messages(row)[1] for qid, row in q.iterrows()}
    for f in sorted(os.listdir(run_dir)):
        if not (f.startswith("responses_") and f.endswith(".jsonl")):
            continue
        path = os.path.join(run_dir, f)
        if not os.path.exists(path + ".bak"):
            os.replace(path, path + ".bak")
        rows = [json.loads(x) for x in open(path + ".bak", encoding="utf-8") if x.strip()]
        changed = 0
        for r in rows:
            ttype = tasks.get(r["query_id"])
            if r.get("label_source") != "verifier" or ttype not in ("mc", "math", "exact"):
                continue
            new, _ = verify(ttype, r.get("response_text") or "", q.at[r["query_id"], "answer"])
            changed += new != r.get("correct")
            r["correct"] = new
        with open(path + ".tmp", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        os.replace(path + ".tmp", path)
        print(f"{f}: {len(rows)} respuestas, {changed} etiquetas cambiadas")


def _forget(run_dir, patterns):
    """Quita de los shards (y de sus copias .bak de `rescore`) las respuestas de las configuraciones
    cuyo config_id contiene alguno de `patterns`, para que `pilot` las regenere. Lo quitado se
    guarda en responses_*.jsonl.forgotten."""
    for f in sorted(os.listdir(run_dir)):
        if not (f.startswith("responses_") and (f.endswith(".jsonl") or f.endswith(".jsonl.bak"))):
            continue
        path = os.path.join(run_dir, f)
        lines = [x for x in open(path, encoding="utf-8") if x.strip()]
        hit = [any(p in json.loads(x)["config_id"] for p in patterns) for x in lines]
        if not any(hit):
            continue
        if f.endswith(".jsonl"):
            with open(path + ".forgotten", "a", encoding="utf-8") as fh:
                fh.writelines(x for x, h in zip(lines, hit, strict=True) if h)
        keep = [x for x, h in zip(lines, hit, strict=True) if not h]
        with open(path + ".tmp", "w", encoding="utf-8") as fh:
            fh.writelines(keep)
        os.replace(path + ".tmp", path)
        print(f"{f}: {sum(hit)} respuestas quitadas, {len(keep)} se conservan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in (
        "build-queries",
        "prepare",
        "pilot",
        "judge",
        "judge-merge",
        "audit-export",
        "audit-import",
        "rescore",
        "forget",
        "report",
    ):
        p = sub.add_parser(name)
        for a in (
            "--cfg",
            "--pool",
            "--queries",
            "--out",
            "--run-dir",
            "--sheet",
            "--open-ended",
            "--models",
            "--backend",
            "--match",
            "--judge",
        ):
            p.add_argument(a)
        p.add_argument("--n", type=int)
        p.add_argument("--n-full", type=int)
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(a.cfg)) if a.cfg else {}

    if a.cmd == "build-queries":
        src = {n: BQ.load_source(n, cfg.get("seed", 0)) for n in cfg["sources_quota"] if n in BQ.SOURCES}
        if a.open_ended:
            src["open_ended"] = pd.read_json(a.open_ended, lines=True)  # debe cumplir el esquema `queries`
        q = BQ.drop_duplicates_across(CR.sample_queries(src, cfg["sources_quota"], seed=cfg.get("seed", 0)))
        if cfg.get("holdout_private_share"):  # antes de generar nada: partición privada (eval_only)
            q = BQ.mark_private(q, float(cfg["holdout_private_share"]), seed=cfg.get("seed", 0))
            print(f"partición privada: {int(q.eval_only.sum())} consultas (eval_only)")
        print(save_table(q, os.path.join(a.out, "queries")), len(q))
        print(q.groupby("source_dataset").size().to_string())

    elif a.cmd == "prepare":
        pool = _pool(a.pool)
        q, cfgs = _pilot_tables(a, cfg, pool)
        print(save_table(q, os.path.join(a.out, "queries")), len(q), "consultas")
        print(save_table(cfgs, os.path.join(a.out, "configs")), len(cfgs), "configuraciones")
        print(cfgs.groupby("model").size().to_string())

    elif a.cmd == "pilot":
        pool = _pool(a.pool)
        prepared = all(
            any(os.path.exists(os.path.join(a.out, t + ext)) for ext in (".parquet", ".jsonl"))
            for t in ("queries", "configs")
        )
        if prepared:
            q, cfgs = load_table(os.path.join(a.out, "queries")), load_table(os.path.join(a.out, "configs"))
        else:
            q, cfgs = _pilot_tables(a, cfg, pool)
        if a.models:
            wanted = a.models.split(",")
            missing = [m for m in wanted if m not in set(cfgs["model"])]
            if missing:
                raise SystemExit(f"sin configuraciones para {missing} en {a.out}")
            cfgs = cfgs[cfgs["model"].isin(wanted)]
        CR.run(
            q,
            cfgs,
            _factory(a.backend or "vllm", pool),
            a.out,
            run_id="pilot",
            batch=int(cfg.get("batch", 64)),
            seed=cfg.get("seed", 0),
            write_tables=not prepared,
            budget_cap=cfg.get("budget_hard_cap", 1.1),
            force_tokens=int(cfg.get("budget_force_tokens") or 0),
        )
        print("piloto completado en", a.out, "(precios en 0: derívalos con `report` tras medir tok/s)")

    elif a.cmd == "judge":
        pool = _pool(a.pool)
        q = load_table(os.path.join(a.run_dir, "queries"))
        r = CR.load_responses(a.run_dir)
        specs = [j for j in pool["judges"] if not a.judge or j["name"] == a.judge]
        if not specs:
            raise SystemExit(f"juez fuera del pool: {a.judge}")
        frac = float(cfg.get("judge_subsample") or 1.0)
        items = P2.judge_items(q, r, frac=frac, seed=cfg.get("seed", 0))
        print(f"{len(items)} respuestas a juzgar ({items.query_id.nunique()} consultas, fracción {frac})")
        for j in specs:
            if (a.backend or "vllm") == "mock":
                jb = _JudgeMock(j["name"])
            else:
                from .backends import VLLMBackend

                jb = VLLMBackend(  # revisión fijada
                    j["name"],
                    j["revision"],
                    tensor_parallel_size=j.get("tp", 1),
                    use_chat=True,
                    **(j.get("vllm") or {}),
                )
                jb.name = j["name"]
            _judge_resumable(a.run_dir, items, jb, j["name"], cfg)

    elif a.cmd == "judge-merge":
        _judge_merge(a.run_dir, cfg.get("judge_pass_threshold"), cfg.get("judge_baseline"))

    elif a.cmd == "audit-export":
        q = load_table(os.path.join(a.run_dir, "queries"))
        r = CR.load_responses(a.run_dir)
        lab = pd.read_json(os.path.join(a.run_dir, "labels_judge.jsonl"), lines=True)
        out_dir = os.path.join(a.run_dir, "audit")
        n = a.n or int(cfg.get("audit_n") or 150)
        if cfg.get("judge_baseline"):  # por parejas, como el juez
            P2.export_audit_pairwise(
                r, q, lab, cfg["judge_baseline"], n=n, seed=cfg.get("seed", 0), out_dir=out_dir
            )
        else:
            P2.export_audit(P2.overlay_labels(r, lab), q, lab, n=n, out_dir=out_dir)
        print(
            "hoja ciega:",
            os.path.join(out_dir, "audit_sheet.csv"),
            "· instrucciones:",
            os.path.join(out_dir, "RUBRIC.md"),
        )

    elif a.cmd == "audit-import":
        thr = cfg.get("judge_pass_threshold")
        kw = {"thr": thr} if thr else {}
        key = os.path.join(a.run_dir, "audit/audit_key_PRIVATE.csv")
        pairwise = "human_winner_a" in pd.read_csv(a.sheet, nrows=0).columns
        met, merged = (P2.import_audit_pairwise if pairwise else P2.import_audit)(a.sheet, key, **kw)
        P2.human_label_layer(merged).to_json(
            os.path.join(a.run_dir, "labels_human.jsonl"), orient="records", lines=True
        )
        json.dump(met, open(os.path.join(a.run_dir, "judge_vs_human.json"), "w"), indent=2)
        print(met)

    elif a.cmd == "rescore":
        _rescore(a.run_dir)

    elif a.cmd == "forget":
        if not a.match:
            raise SystemExit(
                "--match: subcadenas de config_id separadas por comas, p. ej. '|nothink|100,|nothink|500'"
            )
        _forget(a.run_dir, [m for m in a.match.split(",") if m])

    elif a.cmd == "report":
        pool = _pool(a.pool)
        q = load_table(os.path.join(a.run_dir, "queries"))
        c = load_table(os.path.join(a.run_dir, "configs"))
        r = CR.load_responses(a.run_dir)
        for f in ("labels_judge.jsonl", "labels_human.jsonl"):  # humano prevalece sobre juez
            p = os.path.join(a.run_dir, f)
            if os.path.exists(p):
                r = P2.overlay_labels(r, pd.read_json(p, lines=True))
        tp = {m: s.get("tp", 1) for m, s in pool["models"].items()}
        rep = P2.analyze_pilot(
            q,
            c,
            r,
            n_full=a.n_full or cfg.get("n_full_target", 8000),
            tp_by_model=tp,
            gpu_usd_hr=pool["gpu"]["usd_per_hour"],
            budget_cap=cfg.get("budget_hard_cap", 1.1),
            force_tokens=int(cfg.get("budget_force_tokens") or 0),
        )
        jm = (
            json.load(open(os.path.join(a.run_dir, "judge_vs_human.json")))
            if os.path.exists(os.path.join(a.run_dir, "judge_vs_human.json"))
            else None
        )
        ja_path = os.path.join(a.run_dir, "judge_agreement.json")
        ja = json.load(open(ja_path)) if os.path.exists(ja_path) else None
        big = [m for m, s in pool["models"].items() if s.get("size_b", 0) >= 30]
        g = P2.gates(rep, jm, big_models=big, judge_agreement=ja, **cfg.get("gates", {}))
        md = P2.render_report_md(rep, g)
        open(os.path.join(a.run_dir, "REPORT.md"), "w", encoding="utf-8").write(md)
        print(md)


if __name__ == "__main__":
    main()
