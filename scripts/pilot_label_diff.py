"""Respuestas cuya etiqueta cambió con `run_phase2 rescore` (responses_*.jsonl frente a .bak).

    python scripts/pilot_label_diff.py [RUN_DIR] [patrón de config] [fuente] [n]
    python scripts/pilot_label_diff.py data/pilot "Qwen3-8B|think_high" mmlu_pro 20

Primero, recuento de cambios 0→1 y 1→0 por config y fuente; después, una muestra con la
respuesta de referencia, lo que extrae el verificador y el final de la respuesta guardada.
"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from generate.verifiers import extract_final  # noqa: E402
from routedata.schema import load_table  # noqa: E402

run_dir = sys.argv[1] if len(sys.argv) > 1 else "data/pilot"
pat = sys.argv[2] if len(sys.argv) > 2 else ""
src = sys.argv[3] if len(sys.argv) > 3 else ""
n = int(sys.argv[4]) if len(sys.argv) > 4 else 20


def read(path):
    return pd.DataFrame([json.loads(x) for x in open(path, encoding="utf-8") if x.strip()])


rows = []
for f in sorted(os.listdir(run_dir)):
    if (
        f.startswith("responses_")
        and f.endswith(".jsonl")
        and os.path.exists(os.path.join(run_dir, f + ".bak"))
    ):
        new = read(os.path.join(run_dir, f))
        old = read(os.path.join(run_dir, f + ".bak"))[["query_id", "config_id", "correct"]]
        rows.append(new.merge(old, on=["query_id", "config_id"], suffixes=("", "_old")))
if not rows:
    raise SystemExit(f"sin copias .bak en {run_dir}: ejecuta antes `run_phase2 rescore`")
r = pd.concat(rows, ignore_index=True)
q = load_table(os.path.join(run_dir, "queries"))[["query_id", "source_dataset", "answer"]]
r = r.merge(q, on="query_id", how="left")
r = r[r.correct.notna() & r.correct_old.notna() & (r.correct != r.correct_old)]
if pat:
    r = r[r.config_id.str.contains(pat, regex=False)]
if src:
    r = r[r.source_dataset == src]

r["cambio"] = r.correct_old.astype(int).astype(str) + "→" + r.correct.astype(int).astype(str)
pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_colwidth", 200)
print(r.groupby(["config_id", "source_dataset", "cambio"]).size().unstack(fill_value=0).to_string(), "\n")

for _, x in r.sample(n=min(n, len(r)), random_state=0).iterrows():
    text = x.response_text or ""
    print("=" * 100)
    print(f"{x.config_id} | {x.source_dataset} | {x.query_id} | {x.cambio}")
    print(f"referencia: {x.answer!r}")
    print(f"extraído:   {extract_final(text)!r}")
    print("final de la respuesta:\n" + text[-400:])
