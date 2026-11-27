"""Yakın tekrar kontrolünün süresini Alpaca'nın ilk N satırında ölçer.

Kullanım: python scripts/bench_near_dup.py [N]   (varsayılan 5000)
"""

import sys
import time

from datasets import load_dataset

from tunelint.checks import near_duplicate
from tunelint.loader import to_example
from tunelint.models import Config


def main(n: int) -> None:
    rows = load_dataset("tatsu-lab/alpaca", split=f"train[:{n}]")
    examples = [
        to_example(i, {"instruction": r["instruction"], "input": r["input"], "output": r["output"]})
        for i, r in enumerate(rows, start=1)
    ]
    start = time.perf_counter()
    findings = near_duplicate.run(examples, None, Config())
    elapsed = time.perf_counter() - start
    print(f"{len(examples)} örnek, {len(findings)} yakın tekrar, {elapsed:.1f} sn")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5000)
