"""Terminal özeti ve HTML rapor."""

import math
from collections import Counter
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from rich.console import Console

from .checks import leakage
from .clean import removed_train_ids
from .models import RunResult

CHECK_ORDER = ["format", "length", "duplicate", "near_duplicate", "leakage", "conflict"]


def counts(result: RunResult) -> dict[str, Counter]:
    """Kontrol -> {"error": n, "warning": n}. Atlanma uyarıları sayılmaz."""
    c: dict[str, Counter] = {name: Counter() for name in CHECK_ORDER}
    for f in result.findings:
        if f.example_ids:
            c.setdefault(f.check, Counter())[f.severity] += 1
    return c


def print_summary(result: RunResult, paths: dict, console: Console | None = None) -> None:
    console = console or Console()
    n_eval = len(result.eval) if result.eval is not None else 0
    header = f"[bold]tunelint[/] {result.train_path} ({result.train_lines} satır)"
    if result.eval_path:
        header += f"  eval: {result.eval_path} ({n_eval} örnek)"
    console.print(header)

    for name, c in counts(result).items():
        secs = ""
        if name in result.skipped:
            status, color, note = "atlandı", "yellow", result.skipped[name]
        else:
            parts = [f"{c['error']} error" if c["error"] else "",
                     f"{c['warning']} warning" if c["warning"] else ""]
            status = " ".join(p for p in parts if p) or "temiz"
            color = "red" if c["error"] else "yellow" if c["warning"] else "green"
            note = ""
            if name == leakage.CHECK and result.eval is not None:
                note = leakage.summary(result.findings, n_eval)
            if name in result.seconds:
                secs = f"{result.seconds[name]:.1f} sn"
        line = f"  {name:<16}[{color}]{status:<20}[/][dim]{secs:>8}[/]  {note}"
        console.print(line.rstrip(), soft_wrap=True, highlight=False)

    removed = len(removed_train_ids(result.findings))
    kept = result.train_lines - removed
    console.print(f"Çıkarılan [bold]{removed}[/] · Kalan [bold]{kept}[/] → {paths['train']}",
                  soft_wrap=True)
    if "eval" in paths:
        n_leaked = len(leakage.leaked_eval_ids(result.findings))
        console.print(f"Eval'den çıkarılan [bold]{n_leaked}[/] → {paths['eval']}",
                      soft_wrap=True)
    for key in ("html", "findings"):
        if key in paths:
            console.print(f"[dim]{paths[key]}[/]", soft_wrap=True)


# ---------------------------------------------------------------- HTML rapor

DESCRIPTIONS = {
    "format": "Eksik alan, boş cevap, bozuk rol sırası, bozuk JSON",
    "length": "Tokenizer ile token sayısı: sınırı aşan (error) ve çok kısa (warning) örnekler",
    "duplicate": "Normalize edilmiş metni birebir aynı olan örnekler",
    "near_duplicate": "MinHash LSH ile bulunan yakın tekrarlar",
    "leakage": "Eval örneklerinin train'de birebir veya yakın karşılığı (id'ler eval satırı)",
    "conflict": "Aynı veya benzer soruya belirgin farklı cevaplar (silinmez, yalnızca uyarı)",
}
MAX_ITEMS = 20
MAX_PER_FINDING = 5  # conflict gruplarında gösterilen örnek sayısı
SNIPPET = 200
N_BINS = 20
SVG_W, SVG_H, SVG_PAD = 640, 160, 22


def _snippet(text: str) -> str:
    return text if len(text) <= SNIPPET else text[:SNIPPET] + "…"


def _sections(result: RunResult) -> list[dict]:
    train_by_id = {ex.id: ex for ex in result.train}
    eval_by_id = {ex.id: ex for ex in result.eval or []}
    c = counts(result)
    sections = []
    for name in CHECK_ORDER:
        lookup = eval_by_id if name == leakage.CHECK else train_by_id
        findings = [f for f in result.findings if f.check == name]
        items = []
        for f in [f for f in findings if f.example_ids][:MAX_ITEMS]:
            shown = [lookup[i] for i in f.example_ids[:MAX_PER_FINDING] if i in lookup]
            items.append({
                "severity": f.severity,
                "ids": ", ".join(str(i) for i in f.example_ids),
                "message": f.message,
                "examples": [{"id": ex.id, "prompt": _snippet(ex.prompt),
                              "response": _snippet(ex.response)} for ex in shown],
            })
        sections.append({
            "name": name,
            "description": DESCRIPTIONS[name],
            "errors": c[name]["error"],
            "warnings": c[name]["warning"],
            "total": c[name]["error"] + c[name]["warning"],
            "skipped": result.skipped.get(name),
            "notes": [] if name in result.skipped
                     else [f.message for f in findings if not f.example_ids],
            "rows": items,
            "leak_summary": (leakage.summary(result.findings, len(result.eval))
                             if name == leakage.CHECK and result.eval is not None else None),
        })
    return sections


def _bin_step(values: list[int]) -> int:
    """Kuyruk grafiği ezmesin diye üst sınır %99'luk değer; son kutu açık uçlu."""
    s = sorted(values)
    hi = s[int(0.99 * (len(s) - 1))] if s else 1
    return max(1, math.ceil((hi + 1) / N_BINS))


def _hist(values: list[int], step: int) -> list[int]:
    bins = [0] * N_BINS
    for v in values:
        bins[min(v // step, N_BINS - 1)] += 1
    return bins


def _stats(values: list[int]) -> dict | None:
    if not values:
        return None
    s = sorted(values)
    return {"n": len(s), "min": s[0], "median": s[len(s) // 2],
            "mean": round(sum(s) / len(s), 1), "p95": s[int(0.95 * (len(s) - 1))], "max": s[-1]}


def _labels(step: int) -> list[dict]:
    w = SVG_W / N_BINS
    labels = [{"x": i * w + w / 2, "text": str(i * step)} for i in range(0, N_BINS - 1, 4)]
    return labels + [{"x": SVG_W - w / 2, "text": f"{(N_BINS - 1) * step}+"}]


def _bars(series: list[list[float]]) -> list[dict]:
    """Bir veya iki seriyi yan yana çubuklara çevirir (yükseklik en büyük değere göre)."""
    top = max((v for s in series for v in s), default=0) or 1
    slot = SVG_W / N_BINS
    width = (slot - 2) / len(series)
    plot_h = SVG_H - SVG_PAD
    bars = []
    for k, s in enumerate(series):
        for i, v in enumerate(s):
            h = plot_h * v / top
            bars.append({"x": round(i * slot + 1 + k * width, 1), "y": round(plot_h - h, 1),
                         "w": round(width, 1), "h": round(h, 1), "series": k,
                         "title": f"{v:.1f}" if isinstance(v, float) else str(v)})
    return bars


def _length_charts(result: RunResult) -> dict | None:
    train = result.train_lengths or []
    if not train:
        return None
    evals = result.eval_lengths or []
    step = _bin_step(train + evals)
    charts = {
        "unit": result.length_unit,
        "width": SVG_W, "height": SVG_H, "plot_h": SVG_H - SVG_PAD,
        "labels": _labels(step),
        "train_bars": _bars([_hist(train, step)]),
        "train_stats": _stats(train),
        "eval_stats": _stats(evals),
        "compare_bars": None,
    }
    if evals:
        pct = [[100 * c / len(v) for c in _hist(v, step)] for v in (train, evals)]
        charts["compare_bars"] = _bars(pct)
    return charts


def render_html(result: RunResult) -> str:
    env = Environment(
        loader=FileSystemLoader(Path(__file__).parent / "templates"),
        autoescape=True, trim_blocks=True, lstrip_blocks=True,
    )
    removed = len(removed_train_ids(result.findings))
    return env.get_template("report.html").render(
        r=result,
        cards={
            "total": result.train_lines,
            "removed": removed,
            "kept": result.train_lines - removed,
            "eval_total": len(result.eval) if result.eval is not None else None,
            "eval_leaked": len(leakage.leaked_eval_ids(result.findings)),
        },
        sections=_sections(result),
        charts=_length_charts(result),
    )


def write_html(result: RunResult, out_dir: str | Path) -> Path:
    path = Path(out_dir) / "index.html"
    path.write_text(render_html(result), encoding="utf-8")
    return path
