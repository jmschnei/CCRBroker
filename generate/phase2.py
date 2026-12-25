"""Fase 2: piloto, análisis de coste real, etiquetado con juez, auditoría humana y puertas de paso.

Medición clave: `latency_s` que guarda VLLMBackend es el tiempo de pared del lote dividido por el
nº de peticiones; por tanto suma(out_tokens)/suma(latency_s) = throughput AGREGADO de decodificación
del servidor (el que necesita pricing.derive_selfhost_prices y estimate_budget).
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

from routedata.stats import cohen_kappa

from .judge import (
    JUDGE_PROMPT_VERSION,
    PASS_THRESHOLD,
    RUBRIC,
    judge_request,
    judge_vs_human,
    pairwise_request,
    parse_score,
    parse_winner,
    prompt_version,
)


# ------------------------------------------------------------------ análisis del piloto
def analyze_pilot(
    queries,
    configs,
    responses,
    n_full: int,
    tp_by_model: dict | None = None,
    gpu_usd_hr: float = 1.8,
    util: float = 0.6,
    budget_cap: float | None = 1.1,
    force_tokens: int = 0,
):
    """Por configuración: acierto, tokens, truncados, cumplimiento de longitud, tok/s agregado y
    proyección de GPU-horas/USD a `n_full` consultas. `tp_by_model`: nº de GPUs por modelo.
    `forced`: fracción con respuesta final forzada tras el corte. `judge_mean`/`judged`: media y
    fracción de las respuestas etiquetadas por el juez; `acc` no las incluye (por parejas, el juez
    da la tasa de victorias contra la base, no un acierto). El cumplimiento admite
    1,1 × presupuesto (o el corte duro) más los `force_tokens` de la respuesta forzada."""
    r = responses.merge(configs[["config_id", "model", "effort", "budget"]], on="config_id")
    tp_by_model = tp_by_model or {}
    jud = r["label_source"].eq("judge") if "label_source" in r else pd.Series(False, index=r.index)
    rows = []
    for cid, g in r.groupby("config_id", sort=False):
        b = g["budget"].iloc[0]
        lat = g["latency_s"].sum()
        gpus = tp_by_model.get(g["model"].iloc[0], 1)
        sec_per_q = g["latency_s"].mean()
        lim = np.ceil(round((budget_cap or 1.1) * b, 6)) + force_tokens if pd.notna(b) else np.nan
        rows.append(
            dict(
                config_id=cid,
                model=g["model"].iloc[0],
                effort=g["effort"].iloc[0],
                budget=b,
                n=len(g),
                acc=float(g.loc[~jud.loc[g.index], "correct"].mean()),
                labeled=float(g["correct"].notna().mean()),
                # tareas abiertas puntuadas por el juez (media de jueces, 0-1) y su fracción
                judge_mean=float(g.loc[jud.loc[g.index], "correct"].mean())
                if jud.loc[g.index].any()
                else np.nan,
                judged=float(jud.loc[g.index].mean()),
                out_tokens_mean=float(g["out_tokens"].mean()),
                out_tokens_p95=float(g["out_tokens"].quantile(0.95)),
                truncated=float((g["finish_reason"] == "length").mean()),
                forced=float((g["finish_reason"] == "forced").mean()),
                compliance=float((g["out_tokens"] <= lim).mean()) if pd.notna(b) else np.nan,
                decode_tps_agg=float(g["out_tokens"].sum() / lat) if lat > 0 else np.nan,
                gpu_hours_full=float(sec_per_q * n_full * gpus / util / 3600),
            )
        )
    df = pd.DataFrame(rows)
    df["usd_full"] = df["gpu_hours_full"] * gpu_usd_hr
    return df


def gates(
    report: pd.DataFrame,
    judge_metrics: dict | None = None,
    big_models=(),
    min_compliance=0.8,
    min_pearson=0.8,
    min_kappa=0.7,
    max_unlabeled=0.0,
    judge_agreement: dict | None = None,
):
    """Puertas de paso de la Fase 2 (ver PLAN). Devuelve {criterio: (ok, detalle)}."""
    out = {}
    bm = report[report.model.isin(big_models) & report.compliance.notna()]
    if len(bm):
        out["cumplimiento_longitud>=80%_modelos_grandes"] = (
            bool((bm.compliance >= min_compliance).all()),
            bm[["config_id", "compliance"]].round(2).to_dict("records"),
        )
    out["etiquetado_completo(verificador)"] = (
        bool((1 - report.labeled).max() <= max_unlabeled + 1e-9),
        "los no etiquetados pasan por juez" if (1 - report.labeled).max() > 0 else "ok",
    )
    if judge_agreement and judge_agreement.get("min_kappa") is not None:
        out["acuerdo_entre_jueces(κ_min_por_pares)"] = (
            judge_agreement["min_kappa"] >= min_kappa,
            {
                f"{p['a'].split('/')[-1]}~{p['b'].split('/')[-1]}": round(p["kappa"], 2)
                for p in judge_agreement["pairs"]
            },
        )
    if judge_metrics:
        out["juez_vs_humano"] = (
            judge_metrics["pearson"] >= min_pearson and judge_metrics["kappa"] >= min_kappa,
            judge_metrics,
        )
    return out


# ------------------------------------------------------------------ juez (capa de etiquetas superpuesta)
def judge_items(queries, responses, frac: float = 1.0, seed: int = 0):
    """Respuestas pendientes de juez (label_source=='pending_judge') con su pregunta y referencia.
    Con frac < 1 se muestrea por CONSULTA (todas las configuraciones de cada consulta elegida),
    para que las configuraciones se comparen sobre las mismas preguntas."""
    pend = responses[responses["label_source"] == "pending_judge"]
    qids = np.array(sorted(pend["query_id"].unique()))
    if frac < 1 and len(qids):
        k = max(1, int(round(frac * len(qids))))
        qids = np.random.default_rng(seed).choice(qids, size=k, replace=False)
    pend = pend[pend["query_id"].isin(set(qids))]
    return pend.merge(queries[["query_id", "text", "answer"]], on="query_id", how="left").reset_index(
        drop=True
    )


def score_with_judge(items, backend, batch: int = 64, seed: int = 0) -> pd.DataFrame:
    """Puntuación cruda de UN juez: query_id, config_id, run_id, judge, score (NaN si no la dio) y
    prompt (versión del prompt del juez)."""
    sc: list = []
    for i in range(0, len(items), batch):
        ch = items.iloc[i : i + batch]
        res = backend.generate(
            [
                judge_request(t, a, x, seed)
                for t, a, x in zip(ch["text"], ch["answer"], ch["response_text"], strict=True)
            ]
        )
        sc += [parse_score(r.text) for r in res]
    out = items[["query_id", "config_id", "run_id"]].copy()
    out["judge"] = getattr(backend, "name", "judge")
    out["score"] = [np.nan if s is None else s for s in sc]
    out["prompt"] = JUDGE_PROMPT_VERSION
    return out


_WIN = {"A": 1.0, "B": 0.0, "tie": 0.5}


def score_pairwise(items, backend, baseline: str, batch: int = 64, seed: int = 0) -> pd.DataFrame:
    """Puntuación por parejas de UN juez contra la respuesta de la configuración `baseline` a la
    misma consulta. Dos peticiones por ítem (la respuesta como A y como B); score = media de
    victoria (1), empate (0,5) o derrota (0) en los dos órdenes, así que vale 0, 0,25, ..., 1 y
    > 0,5 significa «mejor que la base». consistent: los dos órdenes dan el mismo veredicto.
    Las filas de la propia base valen 0,5 sin juzgar (baseline=True; fuera del acuerdo)."""
    if baseline not in set(items["config_id"]):
        raise SystemExit(f"la configuración base {baseline!r} no tiene respuestas entre las juzgadas")
    base = items[items["config_id"] == baseline].set_index("query_id")["response_text"]
    out = items[["query_id", "config_id", "run_id"]].copy()
    out["judge"] = getattr(backend, "name", "judge")
    out["score"], out["consistent"] = np.nan, np.nan
    out["baseline"] = items["config_id"].eq(baseline).values
    out.loc[out["baseline"], "score"] = 0.5
    todo = [
        i for i in range(len(items)) if not out["baseline"].iat[i] and items["query_id"].iat[i] in base.index
    ]
    for k in range(0, len(todo), batch):
        idx = todo[k : k + batch]
        reqs = []
        for i in idx:
            q, x, y = items["text"].iat[i], items["response_text"].iat[i], base[items["query_id"].iat[i]]
            reqs += [pairwise_request(q, x, y, seed), pairwise_request(q, y, x, seed)]
        res = backend.generate(reqs)
        for j, i in enumerate(idx):
            w1, w2 = parse_winner(res[2 * j].text), parse_winner(res[2 * j + 1].text)
            if w1 is None or w2 is None:
                continue
            s1, s2 = _WIN[w1], 1.0 - _WIN[w2]  # en el 2.º orden la respuesta es B
            out.iat[i, out.columns.get_loc("score")] = (s1 + s2) / 2
            out.iat[i, out.columns.get_loc("consistent")] = float(s1 == s2)
    out["prompt"] = prompt_version(baseline)
    return out


def merge_judge_scores(raw: pd.DataFrame, thr: float = PASS_THRESHOLD):
    """Junta las puntuaciones crudas de varios jueces. Devuelve (capa de etiquetas, acuerdo).
    Capa: correct = media de los jueces que puntuaron, judge_std, n_judges, label_source='judge'.
    Acuerdo: por juez, fracción sin puntuación y media; por pareja, Pearson y κ de Cohen tras
    binarizar en `thr`, sobre los ítems que ambos puntuaron; min_kappa es el peor par.
    Por parejas, las filas de la base (baseline=True, 0,5 por definición) van a la capa pero no al
    acuerdo, y cada juez informa además de su consistencia entre los dos órdenes."""
    key = ["query_id", "config_id", "run_id"]
    wide = raw.pivot_table(index=key, columns="judge", values="score", aggfunc="first", dropna=False)
    lab_wide = wide
    if "baseline" in raw:
        bk = raw.loc[raw["baseline"].fillna(False).astype(bool), key]
        if len(bk):
            wide = wide[~wide.index.isin(pd.MultiIndex.from_frame(bk))]
    judges = list(wide.columns)
    lab = lab_wide.reset_index()[key].copy()
    lab["correct"] = lab_wide.mean(axis=1, skipna=True).values
    lab["judge_std"] = lab_wide.std(axis=1, ddof=0, skipna=True).values
    lab["n_judges"] = lab_wide.notna().sum(axis=1).values
    lab["label_source"] = "judge"
    lab = lab[lab["n_judges"] > 0].reset_index(drop=True)
    per = {
        j: {
            "n": int(len(wide)),
            "missing": float(wide[j].isna().mean()),
            "mean_score": float(wide[j].mean()),
        }
        for j in judges
    }
    if "consistent" in raw:
        nb = ~raw["baseline"].fillna(False).astype(bool) if "baseline" in raw else slice(None)
        for j, c in raw[nb].groupby("judge")["consistent"]:
            per[j]["consistent"] = float(c.mean())
    pairs = []
    for i, a in enumerate(judges):
        for b in judges[i + 1 :]:
            m = wide[[a, b]].dropna()
            x, y = m[a].values, m[b].values
            pear = float(np.corrcoef(x, y)[0, 1]) if len(m) > 1 and x.std() > 0 and y.std() > 0 else np.nan
            kap = float(cohen_kappa(x >= thr, y >= thr)) if len(m) else np.nan
            pairs.append({"a": a, "b": b, "n": int(len(m)), "pearson": pear, "kappa": kap})
    ks = [p["kappa"] for p in pairs if not np.isnan(p["kappa"])]
    agree = {
        "judges": per,
        "pairs": pairs,
        "min_kappa": float(min(ks)) if ks else None,
        "threshold": thr,
    }
    return lab, agree


def apply_judges(queries, responses, judge_backends, batch=64, seed=0, frac: float = 1.0):
    """Puntúa con un conjunto de jueces las respuestas con label_source=='pending_judge'.
    Devuelve una *capa de etiquetas* (no modifica los shards): columnas query_id, config_id, run_id,
    correct (media de jueces), judge_std, n_judges, label_source='judge'."""
    items = judge_items(queries, responses, frac=frac, seed=seed)
    if items.empty:
        return pd.DataFrame(
            columns=["query_id", "config_id", "run_id", "correct", "judge_std", "n_judges", "label_source"]
        )
    raw = pd.concat(
        [
            score_with_judge(items, jb, batch=batch, seed=seed).assign(
                judge=f"{k}:{getattr(jb, 'name', 'judge')}"
            )
            for k, jb in enumerate(judge_backends)
        ],
        ignore_index=True,
    )
    return merge_judge_scores(raw)[0]


def overlay_labels(responses: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Aplica una capa de etiquetas (juez o humana) sobre `responses` sin tocar los shards."""
    if labels is None or labels.empty:
        return responses
    key = ["query_id", "config_id", "run_id"]
    m = responses.merge(labels[key + ["correct", "label_source"]], on=key, how="left", suffixes=("", "_new"))
    use = m["correct_new"].notna()
    m.loc[use, "correct"] = m.loc[use, "correct_new"]
    m.loc[use, "label_source"] = m.loc[use, "label_source_new"]
    return m.drop(columns=["correct_new", "label_source_new"])


# ------------------------------------------------------------------ auditoría humana (ciega)
def export_audit(responses, queries, labels_judge, n=500, seed=0, out_dir="audit"):
    """Hoja CSV CIEGA (sin modelo/config/etiqueta del juez) + mapa privado item_id -> (query, config)."""
    os.makedirs(out_dir, exist_ok=True)
    j = responses.merge(
        labels_judge[["query_id", "config_id", "run_id", "correct"]].rename(
            columns={"correct": "judge_score"}
        ),
        on=["query_id", "config_id", "run_id"],
    ).merge(queries[["query_id", "text", "answer", "domain", "language"]], on="query_id")
    if j.empty:
        raise ValueError("No hay respuestas juzgadas para auditar")
    per = max(1, n // max(1, j.groupby(["domain", "language"]).ngroups))
    j = pd.concat(
        [g.sample(n=min(per, len(g)), random_state=seed) for _, g in j.groupby(["domain", "language"])]
    ).head(n)
    j["item_id"] = [
        hashlib.md5(f"{q}|{c}|{r}".encode()).hexdigest()[:10]
        for q, c, r in zip(j.query_id, j.config_id, j.run_id, strict=False)
    ]
    sheet = j[["item_id", "domain", "language", "text", "answer", "response_text"]].rename(
        columns={"text": "question", "answer": "reference", "response_text": "response"}
    )
    sheet["human_score_a"] = ""
    sheet["human_score_b"] = ""  # niveles de la rúbrica (0, 0.25, 0.5, 0.75, 1), dos anotadores
    sheet.to_csv(os.path.join(out_dir, "audit_sheet.csv"), index=False)
    with open(os.path.join(out_dir, "RUBRIC.md"), "w", encoding="utf-8") as fh:
        fh.write(
            "# Rúbrica de anotación (la misma que usan los jueces)\n\n"
            "Puntúa cada respuesta en human_score_a / human_score_b con uno de estos niveles:\n\n"
            f"{RUBRIC}\n\nUna respuesta cortada se puntúa por lo que llega a dar. "
            f"Aprobado = nivel ≥ {PASS_THRESHOLD:g}.\n"
        )
    j[["item_id", "query_id", "config_id", "run_id", "judge_score"]].to_csv(
        os.path.join(out_dir, "audit_key_PRIVATE.csv"), index=False
    )
    return sheet


def import_audit(sheet_path, key_path, thr=PASS_THRESHOLD):
    """Lee la hoja anotada: κ entre anotadores, y acuerdo juez–humano (media de humanos)."""
    s, k = pd.read_csv(sheet_path), pd.read_csv(key_path)
    m = s.merge(k, on="item_id").dropna(subset=["human_score_a", "human_score_b"])
    a, b = m["human_score_a"].astype(float).values, m["human_score_b"].astype(float).values
    h = (a + b) / 2
    res = {
        "kappa_annotators": float(cohen_kappa(a >= thr, b >= thr)),
        **judge_vs_human(m["judge_score"].values, h, thr),
    }
    return res, m


_HUMAN_WIN = {"a": "A", "b": "B", "tie": "tie", "empate": "tie", "=": "tie"}


def export_audit_pairwise(responses, queries, labels_judge, baseline, n=150, seed=0, out_dir="audit"):
    """Auditoría humana por parejas, CIEGA: cada fila es una pregunta con dos respuestas (la de una
    configuración y la de la base `baseline`) en orden aleatorio; el anotador elige A, B o empate.
    Muestra estratificada por configuración (todas salvo la base) y filas barajadas. El mapa
    privado guarda qué letra es la respuesta auditada (response_is) y la puntuación del juez."""
    os.makedirs(out_dir, exist_ok=True)
    key = ["query_id", "config_id", "run_id"]
    j = responses.merge(
        labels_judge[key + ["correct"]].rename(columns={"correct": "judge_score"}), on=key
    ).merge(queries[["query_id", "text"]], on="query_id")
    base = responses[responses["config_id"] == baseline].set_index("query_id")["response_text"]
    j = j[(j["config_id"] != baseline) & j["query_id"].isin(base.index)]
    if j.empty:
        raise ValueError(f"No hay respuestas juzgadas por parejas contra {baseline!r} para auditar")
    per = int(np.ceil(n / j["config_id"].nunique()))
    j = pd.concat([g.sample(n=min(per, len(g)), random_state=seed) for _, g in j.groupby("config_id")])
    j = j.sample(frac=1.0, random_state=seed).head(n).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    j["response_is"] = np.where(rng.random(len(j)) < 0.5, "A", "B")
    j["item_id"] = [
        hashlib.md5(f"{q}|{c}|{r}|pair".encode()).hexdigest()[:10]
        for q, c, r in zip(j.query_id, j.config_id, j.run_id, strict=True)
    ]
    b = j["query_id"].map(base)
    a_is_resp = j["response_is"].eq("A")
    sheet = pd.DataFrame(
        {
            "item_id": j["item_id"],
            "question": j["text"],
            "response_a": np.where(a_is_resp, j["response_text"], b),
            "response_b": np.where(a_is_resp, b, j["response_text"]),
            "human_winner_a": "",
            "human_winner_b": "",  # A, B o tie, dos anotadores
        }
    )
    sheet.to_csv(os.path.join(out_dir, "audit_sheet.csv"), index=False)
    with open(os.path.join(out_dir, "RUBRIC.md"), "w", encoding="utf-8") as fh:
        fh.write(
            "# Instrucciones de anotación por parejas (el mismo criterio que usan los jueces)\n\n"
            "Cada fila tiene una pregunta y dos respuestas, A y B. Escribe en human_winner_a (anotador 1)"
            " y human_winner_b (anotador 2) cuál es mejor en conjunto: `A`, `B` o `tie` si son"
            " equivalentes.\n\n"
            "- Mejor = más correcta, completa y útil.\n"
            "- No te dejes llevar por el orden, la longitud ni el estilo.\n"
            "- Una respuesta cortada a mitad se juzga por lo que llega a dar.\n"
            "- Cada anotador trabaja sin ver las respuestas del otro.\n"
        )
    j[key + ["item_id", "response_is", "judge_score"]].to_csv(
        os.path.join(out_dir, "audit_key_PRIVATE.csv"), index=False
    )
    return sheet


def _human_pair_score(winner, response_is):
    """Veredicto de un anotador → puntuación de la respuesta auditada (1, 0,5, 0) o NaN."""
    w = _HUMAN_WIN.get(str(winner).strip().lower()) if pd.notna(winner) else None
    if w is None:
        return np.nan
    return 0.5 if w == "tie" else float(w == response_is)


def import_audit_pairwise(sheet_path, key_path, thr=PASS_THRESHOLD):
    """Lee la hoja por parejas anotada. Cada anotador da 1, 0,5 o 0 a la respuesta auditada; la
    puntuación humana es la media (misma escala que el juez). κ entre anotadores sobre los tres
    veredictos y, como en la rúbrica, acuerdo juez–humano binarizando en `thr`. Devuelve
    (métricas, filas con human_score_a/b numéricos para human_label_layer)."""
    s, k = pd.read_csv(sheet_path), pd.read_csv(key_path)
    m = s.merge(k, on="item_id")
    m["human_score_a"] = [
        _human_pair_score(w, r) for w, r in zip(m["human_winner_a"], m["response_is"], strict=True)
    ]
    m["human_score_b"] = [
        _human_pair_score(w, r) for w, r in zip(m["human_winner_b"], m["response_is"], strict=True)
    ]
    m = m.dropna(subset=["human_score_a", "human_score_b"]).reset_index(drop=True)
    a, b = m["human_score_a"].values, m["human_score_b"].values
    res = {
        "kappa_annotators": float(cohen_kappa(a, b)),  # tres clases: gana, empata, pierde
        "kappa_annotators_bin": float(cohen_kappa(a >= thr, b >= thr)),
        **judge_vs_human(m["judge_score"].values, (a + b) / 2, thr),
        "mode": "pairwise",
    }
    return res, m


def human_label_layer(merged):
    """Capa de etiquetas humanas (prevalece sobre juez) para los ítems auditados."""
    return pd.DataFrame(
        {
            "query_id": merged["query_id"],
            "config_id": merged["config_id"],
            "run_id": merged["run_id"],
            "correct": ((merged["human_score_a"] + merged["human_score_b"]) / 2).astype(float),
            "label_source": "human",
        }
    )


def _table_md(df: pd.DataFrame) -> str:
    try:
        return str(df.to_markdown(index=False))  # requiere `tabulate`
    except ImportError:
        return "```\n" + str(df.to_string(index=False)) + "\n```"


def render_report_md(report: pd.DataFrame, gate_res: dict) -> str:
    lines = [
        "# Informe del piloto ConfigRoute\n",
        _table_md(report.round(3)),
        "\n## Puertas\n",
    ]
    for k, (ok, det) in gate_res.items():
        lines.append(f"- {'✅' if ok else '❌'} {k}: {det}")
    tot = report[["gpu_hours_full", "usd_full"]].sum()
    lines.append(
        f"\n**Proyección a escala completa:** ≈ {tot.gpu_hours_full:,.0f} GPU-horas, ≈ {tot.usd_full:,.0f} USD (con los supuestos indicados)."
    )
    return "\n".join(lines)
