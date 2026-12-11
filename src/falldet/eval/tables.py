"""A tiny table type for the report: one object, written as Markdown, CSV and LaTeX.

Every step 9 table (``scripts/eval_tables.py``) is a :class:`Table`. A table
built from sample (made-up) inputs carries ``sample=True`` and every format it
is written in then says so in its title, so a sample number can never be
mistaken for a result.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SAMPLE_BANNER = "SAMPLE DATA - made-up numbers to show the layout, NOT results"


@dataclass
class Table:
    name: str  # file stem, e.g. "t1_models"
    title: str
    columns: list[str]
    rows: list[dict[str, Any]]
    notes: list[str] = field(default_factory=list)
    sample: bool = False

    @property
    def full_title(self) -> str:
        return f"{self.title} [{SAMPLE_BANNER}]" if self.sample else self.title


def fmt(v: Any, digits: int = 3) -> str:
    """One cell as text: None/NaN -> '-', small floats with ``digits`` decimals, (lo, hi) pairs as a CI."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, tuple) and len(v) == 3:  # (value, lo, hi)
        x, lo, hi = v
        if x is None:
            return "-"
        if lo is None or hi is None:
            return fmt(x, digits)
        return f"{fmt(x, digits)} [{fmt(lo, digits)}, {fmt(hi, digits)}]"
    if isinstance(v, float):
        if abs(v) >= 100:
            return f"{v:.0f}"
        if abs(v) >= 10:
            return f"{v:.1f}"
        return f"{v:.{digits}f}"
    return str(v)


def _texty(t: Table, col: str) -> bool:
    """Left-align a column that holds words (names, bands, reasons); right-align numbers."""
    vals = [r.get(col) for r in t.rows if r.get(col) is not None]
    return any(isinstance(v, str) and not v.replace("/", "").replace(".", "").replace(" ", "").isdigit() for v in vals)


def to_markdown(t: Table) -> str:
    lines = [f"### {t.full_title}", ""]
    if t.sample:
        lines += [f"> **{SAMPLE_BANNER}.** Re-run `scripts/eval_tables.py` on real run outputs before using any number.", ""]
    if t.rows:
        lines.append("| " + " | ".join(t.columns) + " |")
        lines.append("|" + "|".join("---" if _texty(t, c) else "---:" for c in t.columns) + "|")
        lines += ["| " + " | ".join(fmt(r.get(c)) for c in t.columns) + " |" for r in t.rows]
    else:
        lines.append("_No rows: the inputs for this table were not found (see notes)._")
    if t.notes:
        lines += [""] + [f"* {n}" for n in t.notes]
    return "\n".join(lines) + "\n"


def _csv_cell(v: Any) -> Any:
    if isinstance(v, tuple) and len(v) == 3:
        return v[0]
    if isinstance(v, float) and math.isnan(v):
        return ""
    return v


def write_csv(t: Table, path: Path) -> None:
    """CSV with plain numbers; a value with a CI gets two extra columns ``<col> lo`` / ``<col> hi``."""
    ci_cols = {c for c in t.columns if any(isinstance(r.get(c), tuple) for r in t.rows)}
    header: list[str] = []
    for c in t.columns:
        header += [c, f"{c} lo", f"{c} hi"] if c in ci_cols else [c]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if t.sample:
            w.writerow([f"# {SAMPLE_BANNER}"])
        w.writerow(header)
        for r in t.rows:
            row = []
            for c in t.columns:
                v = r.get(c)
                if c in ci_cols:
                    x, lo, hi = v if isinstance(v, tuple) else (v, None, None)
                    row += [_csv_cell(x), _csv_cell(lo), _csv_cell(hi)]
                else:
                    row.append(_csv_cell(v))
            w.writerow(row)


_TEX = {"&": r"\&", "%": r"\%", "_": r"\_", "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}", "~": r"\~{}", "^": r"\^{}"}


def _tex(s: str) -> str:
    return "".join(_TEX.get(ch, ch) for ch in s)


def to_latex(t: Table) -> str:
    """``booktabs`` table (add ``\\usepackage{booktabs}`` to the report preamble)."""
    spec = "l" + "r" * (len(t.columns) - 1)
    out = [r"\begin{table}[ht]", r"\centering", r"\small", rf"\caption{{{_tex(t.full_title)}}}", rf"\label{{tab:{t.name}}}",
           rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(_tex(c) for c in t.columns) + r" \\", r"\midrule"]
    out += [" & ".join(_tex(fmt(r.get(c))) for c in t.columns) + r" \\" for r in t.rows]
    out += [r"\bottomrule", r"\end{tabular}"]
    if t.notes:
        out.append(r"\par\smallskip\footnotesize " + " ".join(_tex(n) for n in t.notes))
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def write_all(tables: list[Table], out_dir: Path, latex: bool = False, header: str = "") -> Path:
    """``<out>/<name>.md|.csv[|.tex]`` per table and ``<out>/ALL_TABLES.md`` with every table in order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = [header] if header else []
    for t in tables:
        md = to_markdown(t)
        (out_dir / f"{t.name}.md").write_text(md, encoding="utf-8")
        write_csv(t, out_dir / f"{t.name}.csv")
        if latex:
            (out_dir / f"{t.name}.tex").write_text(to_latex(t), encoding="utf-8")
        parts.append(md)
    path = out_dir / "ALL_TABLES.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
