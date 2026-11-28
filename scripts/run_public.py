"""Popüler fine-tune veri setlerinde tunelint'i çalıştırır.

Her veri seti JSONL'e çevrilir, %5'i sabit seed ile eval olarak ayrılır, tunelint
çalıştırılır. Çıktılar results/<veri_seti>/ altına, tek satırlık özet tabloları
results/<veri_seti>/summary.md ve results/summary.md dosyalarına yazılır.

Kullanım: python scripts/run_public.py [--datasets alpaca dolly ...] [--model ...]
"""

import argparse
import json
import os
import random
import re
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

ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
         "system": "system"}


def alpaca(instruction="instruction", input="input", output="output"):
    """instruction/input/output sütunlarını tunelint'in talimat formatına çevirir.

    Değerler olduğu gibi aktarılır ("None" metni de dahil); temizlik tunelint'in işi.
    """
    def convert(r):
        r = {k.strip(): v for k, v in r.items()}  # bazı CSV'lerde sütun adları boşlukla başlıyor
        return {"instruction": r[instruction], "input": r.get(input) or "", "output": r[output]}
    return convert


def sharegpt(r):
    """{"conversations": [{"from", "value"}]} -> {"messages": [{"role", "content"}]}"""
    turns = [json.loads(t) if isinstance(t, str) else t for t in r["conversations"]]
    return {"messages": [{"role": ROLES.get(t.get("from"), t.get("from")),
                          "content": t.get("value")} for t in turns]}


def guanaco(r):
    """"### Human: ... ### Assistant: ..." metnini mesajlara böler."""
    parts = re.split(r"### (Human|Assistant):", r["text"])
    return {"messages": [{"role": "user" if who == "Human" else "assistant",
                          "content": text.strip()}
                         for who, text in zip(parts[1::2], parts[2::2], strict=True)]}


# ad: (Hugging Face adı, load_dataset ek argümanları, çevirici, en fazla örnek)
DATASETS = {
    "alpaca": ("tatsu-lab/alpaca", {}, alpaca(), None),
    "alpaca-cleaned": ("yahma/alpaca-cleaned", {}, alpaca(), None),
    "alpaca-gpt4": ("vicgalle/alpaca-gpt4", {}, alpaca(), None),
    "dolly": ("databricks/databricks-dolly-15k", {},
              alpaca(input="context", output="response"), None),
    "open-platypus": ("garage-bAInd/Open-Platypus", {}, alpaca(), None),
    "wizardlm-evol-70k": ("WizardLMTeam/WizardLM_evol_instruct_70k", {}, alpaca(), None),
    "no-robots": ("HuggingFaceH4/no_robots", {}, lambda r: {"messages": r["messages"]}, None),
    "oasst-guanaco": ("timdettmers/openassistant-guanaco", {}, guanaco, None),
    "finetome-100k": ("mlabonne/FineTome-100k", {}, sharegpt, None),
    "slimorca": ("Open-Orca/SlimOrca", {}, sharegpt, 50_000),
    "sharegpt-vicuna": ("anon8231489123/ShareGPT_Vicuna_unfiltered",
                        {"data_files": "ShareGPT_V3_unfiltered_cleaned_split.json"},
                        sharegpt, 50_000),
    "tr-alpaca-tflai": ("TFLai/Turkish-Alpaca", {}, alpaca(), None),
    "tr-instructions-merve": ("merve/turkish_instructions", {},
                              alpaca(instruction="talimat", input="giriş", output="çıktı"), None),
    "tr-dolly-atasoglu": ("atasoglu/databricks-dolly-15k-tr", {},
                          alpaca(input="context", output="response"), None),
    "tr-alpaca-gpt4-malhajar": ("malhajar/alpaca-gpt4-tr", {},
                                alpaca("instruction-turkish", "input-turkish", "output-turkish"),
                                None),
    "tr-alpaca-brew": ("BrewInteractive/alpaca-tr", {}, alpaca(), None),
}

HEADER = ("| Veri seti | Train | Eval | format | length | duplicate | near_duplicate "
          "| leakage | conflict | Çıkarılan | Süre |\n"
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(name: str, out: Path) -> tuple[Path, Path]:
    hf_name, kwargs, convert, max_rows = DATASETS[name]
    ds = load_dataset(hf_name, split="train", **kwargs)
    if max_rows and len(ds) > max_rows:  # çok büyük setlerde sabit seed'li rastgele alt küme
        ds = ds.shuffle(seed=SEED).select(range(max_rows))
    rows = [convert(r) for r in ds]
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
        print(row, flush=True)

    # genel tablo: daha önce çalıştırılmış veri setleri dahil, DATASETS sırasıyla
    rows = [(RESULTS / n / "summary.md").read_text(encoding="utf-8").splitlines()[-1]
            for n in DATASETS if (RESULTS / n / "summary.md").exists()]
    (RESULTS / "summary.md").write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
