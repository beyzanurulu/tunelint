"""Terminal özeti ve HTML rapor."""

from collections import Counter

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
