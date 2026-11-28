"""Orijinal Alpaca ile topluluğun temizlediği sürümü (yahma/alpaca-cleaned) karşılaştırır.

Not: alpaca-cleaned'daki cevapların büyük kısmı GPT-4 cevaplarıyla (vicgalle/alpaca-gpt4)
değiştirilmiştir. Bu yüzden satır satır "ne değişti" karşılaştırması temizlik emeğini
ölçmez. Onun yerine her sorun deseninin iki sürümde kaç kez geçtiği sayılır: bir desen
temizlenmiş sürümde neredeyse sıfıra iniyorsa temizleyenler onu hedeflemiştir. Son sütun
tunelint'in orijinal veride o desene uyan örneklerden kaçını işaretlediğini gösterir.

Kullanım: python scripts/compare_cleaned.py
"""

import json
import os
import re
from pathlib import Path

from datasets import load_dataset

from tunelint.checks import conflict, duplicate, near_duplicate
from tunelint.checks import format as format_check
from tunelint.loader import to_example
from tunelint.models import Config

ROOT = Path(__file__).resolve().parent.parent
OUT = Path("results") / "alpaca-vs-cleaned"
PLACEHOLDER = r"\s*(<\s*no\s*(in|out)put\s*>|n/?a|none|no (in|out)put\.?)\s*"

PATTERNS = {
    "boş cevap": lambda r: not r["output"].strip(),
    "cevap yer tutucu (<nooutput>, N/A, None)":
        lambda r: re.fullmatch(PLACEHOLDER, r["output"], re.I) is not None,
    "girdi yer tutucu (<noinput>, N/A, None)":
        lambda r: re.fullmatch(PLACEHOLDER, r["input"], re.I) is not None,
    "görsel veya bağlantı ister (image, photo, url, http)":
        lambda r: re.search(r"\b(image|photo|picture|https?://|url)\b",
                            r["instruction"] + " " + r["input"], re.I) is not None,
    "cevap çok kısa (3 kelimeden az)": lambda r: len(r["output"].split()) < 3,
    "cevap yarıda kesilmiş gibi (uzun ve noktalamasız bitiyor)":
        lambda r: len(r["output"]) > 200 and r["output"].rstrip()[-1:].isalnum(),
}


def main() -> None:
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    original = list(load_dataset("tatsu-lab/alpaca", split="train"))
    cleaned = list(load_dataset("yahma/alpaca-cleaned", split="train"))
    gpt4 = {duplicate.normalize(r["output"]) for r in load_dataset("vicgalle/alpaca-gpt4",
                                                                    split="train")}
    from_gpt4 = sum(duplicate.normalize(r["output"]) in gpt4 for r in cleaned)

    examples = [to_example(i, {k: r[k] for k in ("instruction", "input", "output")})
                for i, r in enumerate(original, start=1)]
    flagged: set[int] = set()
    for check in (format_check, duplicate, near_duplicate, conflict):
        for f in check.run(examples, None, Config()):
            flagged.update(f.example_ids)

    lines = [
        "# Alpaca ve alpaca-cleaned karşılaştırması",
        "",
        f"Orijinal (tatsu-lab/alpaca): {len(original)} örnek. "
        f"Temizlenmiş (yahma/alpaca-cleaned): {len(cleaned)} örnek. "
        f"Temizlenmiş sürümdeki cevapların {from_gpt4} tanesi "
        f"(%{100 * from_gpt4 / len(cleaned):.0f}) vicgalle/alpaca-gpt4 ile birebir aynı.",
        "",
        "| Desen | Orijinal | Temizlenmiş | tunelint orijinalde işaretledi |",
        "|---|---:|---:|---:|",
    ]
    samples = {}
    for name, match in PATTERNS.items():
        ids = [i for i, r in enumerate(original, start=1) if match(r)]
        n_clean = sum(1 for r in cleaned if match(r))
        hit = sum(1 for i in ids if i in flagged)
        lines.append(f"| {name} | {len(ids)} | {n_clean} | {hit} |")
        samples[name] = [original[i - 1] for i in ids[:10]]

    report = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(report, encoding="utf-8")
    (OUT / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
