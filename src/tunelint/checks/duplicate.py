"""duplicate kontrolü: normalize edilmiş prompt+cevap metninin hash'i.

Her gruptaki ilk örnek kalır, diğerleri error olarak raporlanır (temiz çıktıdan
çıkarılır). Finding'in example_ids alanında yalnızca çıkarılacak örnek bulunur.
"""

import hashlib
import re
from collections import defaultdict

from ..models import Config, Example, Finding

CHECK = "duplicate"
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _SPACES.sub(" ", text.lower()).strip()


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def example_hash(ex: Example) -> str:
    # \x00 ayırıcı, prompt/cevap sınırının kaymasıyla oluşacak sahte eşleşmeleri önler
    return _hash(normalize(ex.prompt) + "\x00" + normalize(ex.response))


def prompt_hash(ex: Example) -> str:
    return _hash(normalize(ex.prompt))


def group_by(examples: list[Example], key) -> list[list[Example]]:
    """Aynı anahtara sahip, en az iki örnekten oluşan gruplar (dosya sırasıyla)."""
    groups: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        groups[key(ex)].append(ex)
    return [g for g in groups.values() if len(g) > 1]


def count_same_prompt(examples: list[Example]) -> int:
    """Prompt'u başka bir örnekle aynı olan örnek sayısı (conflict kontrolü için)."""
    return sum(len(g) for g in group_by(examples, prompt_hash))


def run(train: list[Example], eval: list[Example] | None, config: Config) -> list[Finding]:
    findings = []
    for group in group_by(train, example_hash):
        kept = group[0]
        for ex in group[1:]:
            findings.append(Finding(CHECK, "error", [ex.id],
                                    f"Satır {kept.id} ile birebir aynı"))
    return findings
