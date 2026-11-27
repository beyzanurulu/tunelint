"""Temiz veri dosyalarını ve findings.json'u yazma.

Kural: error seviyesindeki bulgulardaki train örnekleri çıkarılır. leakage
bulgularındaki id'ler eval satırlarıdır; onlar train'den değil eval'den çıkarılır.
Girdi dosyalarına asla yazılmaz.
"""

import json
from dataclasses import asdict
from pathlib import Path

from .checks import leakage
from .models import Example, Finding, RunResult


def removed_train_ids(findings: list[Finding]) -> dict[int, list[str]]:
    """Çıkarılacak train id'si -> sebepler."""
    reasons: dict[int, list[str]] = {}
    for f in findings:
        if f.severity == "error" and f.check != leakage.CHECK:
            for i in f.example_ids:
                reasons.setdefault(i, []).append(f"{f.check}: {f.message}")
    return dict(sorted(reasons.items()))


def _write_jsonl(path: Path, examples: list[Example]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for ex in examples:
            f.write(json.dumps(ex.raw, ensure_ascii=False) + "\n")


def _check_not_input(path: Path, inputs: list[str | None]) -> None:
    for inp in inputs:
        if inp and path.resolve() == Path(inp).resolve():
            raise ValueError(f"Çıktı dosyası girdi dosyasının üstüne yazılamaz: {path}")


def write_outputs(result: RunResult, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"train": out / "train.clean.jsonl", "findings": out / "findings.json"}
    if result.eval is not None:
        paths["eval"] = out / "eval.clean.jsonl"
    for p in paths.values():
        _check_not_input(p, [result.train_path, result.eval_path])

    removed = removed_train_ids(result.findings)
    _write_jsonl(paths["train"], [ex for ex in result.train if ex.id not in removed])

    leaked = leakage.leaked_eval_ids(result.findings)
    if result.eval is not None:
        _write_jsonl(paths["eval"], [ex for ex in result.eval if ex.id not in leaked])

    data = {
        "train": result.train_path,
        "eval": result.eval_path,
        "train_lines": result.train_lines,
        "removed_train": [{"id": i, "reasons": r} for i, r in removed.items()],
        "removed_eval": sorted(leaked),
        "skipped_checks": result.skipped,
        "findings": [asdict(f) for f in result.findings],
    }
    paths["findings"].write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return paths
