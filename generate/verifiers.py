"""Verificadores programáticos (etiqueta 'correct' ∈ {0,1}). Para tareas abiertas usa judge.py."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

_FINAL = re.compile(r"final\s+answer", re.I)


def last_boxed(text: str) -> str | None:
    """Contenido del último \\boxed{...} o \\fbox{...}, con llaves anidadas; None si no hay."""
    i = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1 : k]
    return None


def extract_final(text: str) -> str:
    """Respuesta final: lo que sigue al último «Final answer» (con o sin «:», negritas o salto
    de línea; si ahí hay un \\boxed, su contenido); si no hay marcador, el último \\boxed; si
    tampoco, la última línea no vacía."""
    t = text.replace("**", "").replace("__", "")
    m = list(_FINAL.finditer(t))
    if m:
        rest = t[m[-1].end() :]
        rest = re.sub(r"^\s*(?:is\b)?\s*[:：]?", "", rest, flags=re.I)
        b = last_boxed(rest)
        if b is not None:
            return b.strip()
        for line in rest.splitlines():
            line = line.strip().strip("$").strip()
            if line and line not in ("\\[", "\\]", "\\(", "\\)"):
                return line
    b = last_boxed(t)
    if b is not None:
        return b.strip()
    lines = [x.strip() for x in t.strip().splitlines() if x.strip()]
    return lines[-1] if lines else ""


def extract_letter(text: str) -> str | None:
    s = extract_final(text)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    for pat in (r"^\(?([A-J])\)?(?:[.):\s]|$)", r"\(([A-J])\)", r"\b([A-J])\b"):
        m = re.search(pat, s.strip())
        if m:
            return m.group(1)
    return None


def _strip_math(s: str) -> str:
    """Normalización de respuestas LaTeX (en la línea de `strip_string` del benchmark MATH)."""
    s = str(s).strip()
    b = last_boxed(s)
    s = b if b is not None else s
    s = re.sub(r"\\[()\[\]]", "", s)  # delimitadores \( \) \[ \]
    s = re.sub(r"\^\{\\text\{(?:st|nd|rd|th)\}\}", "", s)  # 12^{\text{th}}
    s = re.sub(r"\\(?:text|mbox)\{\s[^}]*\}\s*$", "", s)  # unidades: 5.4 \text{ cents}
    s = s.replace("\n", "").replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = re.sub(r"\\(?:left|right)\b", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\(?:text|textbf|mathrm|mbox)\{([^}]*)\}", r"\1", s)
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    s = s.replace("\\%", "").replace("%", "").replace("\\$", "").replace("$", "")
    s = s.replace("\\displaystyle", "")
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    s = re.sub(r"^[a-zA-Z]\w*=", "", s) if len(s.split("=")) == 2 else s
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac(\d)\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)
    s = re.sub(r"(^|[^\d])\.(\d)", r"\g<1>0.\2", s)
    return s


def _as_number(s: str):
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if m:
        d = float(m.group(3))
        return (-1 if m.group(1) else 1) * float(m.group(2)) / d if d else None
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s)
    if m:
        d = float(m.group(2))
        return float(m.group(1)) / d if d else None
    m = re.fullmatch(r"-?\d+(?:\.\d+)?", s)
    return float(s) if m else None


def math_equal(pred: str, gold, rel_tol: float = 1e-6) -> bool:
    p, g = _strip_math(pred), _strip_math(str(gold))
    if not p or not g:
        return False
    if p == g:
        return True
    a, b = _as_number(p), _as_number(g)
    return a is not None and b is not None and abs(a - b) <= rel_tol * max(1.0, abs(b))


def verify_math(text, gold, rel_tol: float = 1e-6):
    """MATH: respuesta final (ver `extract_final`) contra la de referencia, tras normalizar LaTeX
    (igualdad de cadenas) o como número (enteros, decimales, a/b, \\frac{a}{b})."""
    return float(math_equal(extract_final(text), gold, rel_tol))


verify_numeric = verify_math  # nombre anterior


def verify_mc(text, gold_letter):
    return float(extract_letter(text) == str(gold_letter).strip().upper())


def verify_exact(text, gold):
    """Respuesta corta (BBH): sin mayúsculas ni signos; si la referencia es un número, se compara
    como número (la normalización quitaría el signo de «-80»)."""
    pred = extract_final(text)
    g = _as_number(str(gold).strip())
    if g is not None:
        p = _as_number(_strip_math(pred).rstrip("."))
        return float(p is not None and abs(p - g) <= 1e-9 * max(1.0, abs(g)))
    n = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    return float(n(pred) == n(str(gold)))


def run_code_tests(code: str, tests: str, timeout: float = 10.0) -> float:
    """Ejecuta código generado + tests en un subproceso. ATENCIÓN: no es un sandbox
    completo; ejecútalo SOLO en contenedor/VM aislados, sin red y sin credenciales."""
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "t.py")
        open(f, "w").write(code + "\n\n" + tests)
        try:
            r = subprocess.run([sys.executable, f], capture_output=True, timeout=timeout, cwd=d)
            return float(r.returncode == 0)
        except subprocess.TimeoutExpired:
            return 0.0


def verify(ttype: str, text: str, gold, tests: str | None = None):
    """Devuelve (correct, label_source) o (None, None) si requiere juez."""
    if ttype == "mc":
        return verify_mc(text, gold), "verifier"
    if ttype == "math":
        return verify_math(text, gold), "verifier"
    if ttype == "exact":
        return verify_exact(text, gold), "verifier"
    if ttype == "code" and tests:
        m = re.findall(r"```(?:python)?\n(.*?)```", text, flags=re.S)
        return run_code_tests(m[-1] if m else text, tests), "verifier"
    return None, None
