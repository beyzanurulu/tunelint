"""Alpaca ve Dolly üzerinde tunelint'i çalıştırır.

Her veri seti JSONL'e çevrilir, %5'i sabit seed ile eval olarak ayrılır, tunelint
çalıştırılır. Çıktılar results/<veri_seti>/ altına, tek satırlık özet tabloları
results/<veri_seti>/summary.md ve results/summary.md dosyalarına yazılır.

Kullanım: python scripts/run_public.py [--model Qwen/Qwen2.5-0.5B]
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

from datasets import load_dataset

from tunelint import clean, report
from tunelint.checks import leakage
from tunelint.cli import run_checks
from tunelint.models import Config

SEED = 42
EVAL_FRACTION = 0.05
ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path("results")  # raporlarda yerel tam yol görünmesin diye göreli

DATASETS = {
    "alpaca": ("tatsu-lab/alpaca", lambda r: {
        "instruction": r["instruction"], "input": r["input"], "output": r["output"]}),
    "dolly": ("databricks/databricks-dolly-15k", lambda r: {
        "instruction": r["instruction"], "input": r["context"], "output": r["response"]}),
}

HEADER = ("| Veri seti | Train | Eval | format | length | duplicate | near_duplicate "
          "| leakage | conflict | Çıkarılan | Süre |\n"
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(name: str, out: Path) -> tuple[Path, Path]:
    hf_name, convert = DATASETS[name]
    rows = [convert(r) for r in load_dataset(hf_name, split="train")]
    indices = list(range(len(rows)))
    random.Random(SEED).shuffle(indices)
    n_eval = round(len(rows) * EVAL_FRACTION)
    eval_idx = set(indices[:n_eval])
    train_path, eval_path = out / "train.jsonl", out / "eval.jsonl"
    write_jsonl(train_path, [r for i, r in enumerate(rows) if i not in eval_idx])
    write_jsonl(eval_path, [r for i, r in enumerate(rows) if i in eval_idx])
    return train_path, eval_path


def summary_row(name: str, result, seconds: float) -> str:
    c = report.counts(result)

    def cell(check: str) -> str:
        if check in result.skipped:
            return "atlandı"
        return str(c[check]["error"] + c[check]["warning"])

    n_eval = len(result.eval)
    leak = len(leakage.leaked_eval_ids(result.findings))
    removed = len(clean.removed_train_ids(result.findings))
    return (f"| {name} | {result.train_lines} | {n_eval} | {cell('format')} | {cell('length')} "
            f"| {cell('duplicate')} | {cell('near_duplicate')} "
            f"| {leak} (%{100 * leak / n_eval:.1f}) | {cell('conflict')} "
            f"| {removed} (%{100 * removed / result.train_lines:.1f}) | {seconds:.0f} sn |")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    args = parser.parse_args()
    os.chdir(ROOT)

    rows = []
    for name in args.datasets:
        out = RESULTS / name
        out.mkdir(parents=True, exist_ok=True)
        train_path, eval_path = prepare(name, out)

        start = time.perf_counter()
        result = run_checks(train_path, eval_path, Config(model=args.model))
        clean.write_outputs(result, out)
        report.write_html(result, out)
        seconds = time.perf_counter() - start

        row = summary_row(name, result, seconds)
        (out / "summary.md").write_text(f"{HEADER}\n{row}\n", encoding="utf-8")
        rows.append(row)
        print(row, flush=True)

    (RESULTS / "summary.md").write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
