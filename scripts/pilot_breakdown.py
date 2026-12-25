"""Desglose del piloto de la Fase 2 por fuente y configuración (diagnóstico de REPORT.md).

    python scripts/pilot_breakdown.py [RUN_DIR] [patrón de modelo]
    python scripts/pilot_breakdown.py data/pilot Qwen3-8B

Por configuración y fuente: n, acierto (solo etiquetadas), tokens medios, fracción cortada
(finish_reason == length) y fracción con respuesta vacía o sin señal de respuesta final.
"""

from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from generate.configroute import load_responses  # noqa: E402
from routedata.schema import load_table  # noqa: E402

run_dir = sys.argv[1] if len(sys.argv) > 1 else "data/pilot"
pat = sys.argv[2] if len(sys.argv) > 2 else ""

q = load_table(os.path.join(run_dir, "queries"))[["query_id", "source_dataset"]]
r = load_responses(run_dir).merge(q, on="query_id", how="left")
if pat:
    r = r[r.config_id.str.contains(pat, regex=False)]
r["empty"] = r.response_text.fillna("").str.strip().eq("")
r["cut"] = r.finish_reason.eq("length")

print("consultas por fuente:", q.source_dataset.value_counts().to_dict(), "\n")
g = r.groupby(["config_id", "source_dataset"], sort=True)
t = pd.DataFrame(
    dict(
        n=g.size(),
        acc=g.correct.mean(),
        out_tok=g.out_tokens.mean(),
        cut=g.cut.mean(),
        empty=g.empty.mean(),
    )
).round(3)
pd.set_option("display.width", 200, "display.max_rows", 500)
print(t.to_string())
