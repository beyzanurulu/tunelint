"""conflict kontrolü: aynı veya çok benzer soruya belirgin farklı cevaplar.

Prompt'u birebir aynı (normalize hash) veya yakın tekrar (MinHash LSH) olan
örnekler union-find ile gruplanır. Grupta cevap benzerliği conflict_threshold'un
altında kalan bir çift varsa grup warning olarak raporlanır. Bu kontrol örnek
silmez: bazı soruların gerçekten birden fazla doğru cevabı olabilir.
"""

from itertools import combinations

from ..models import Config, Example, Finding
from .duplicate import group_by, prompt_hash
from .near_duplicate import group_pairs, minhashes, similar_pairs

CHECK = "conflict"


def prompt_groups(examples: list[Example], threshold: float) -> list[list[int]]:
    pairs = [(g[0].id, ex.id) for g in group_by(examples, prompt_hash) for ex in g[1:]]
    keys = [ex.id for ex in examples]
    hashes = minhashes([ex.prompt for ex in examples])
    pairs += [(a, b) for a, b, _ in similar_pairs(keys, hashes, threshold)]
    return group_pairs(pairs)


def run(train: list[Example], eval: list[Example] | None, config: Config) -> list[Finding]:
    # boş cevaplar format kontrolünün işi; çelişki sayılmaz
    examples = [ex for ex in train if ex.response.strip()]
    if len(examples) < 2:
        return []
    by_id = {ex.id: ex for ex in examples}

    findings = []
    for group in prompt_groups(examples, config.near_dup_threshold):
        hashes = minhashes([by_id[i].response for i in group])
        lowest = min(a.jaccard(b) for a, b in combinations(hashes, 2))
        if lowest < config.conflict_threshold:
            ids = ", ".join(str(i) for i in group)
            findings.append(Finding(
                CHECK, "warning", group,
                f"Aynı veya benzer soruya farklı cevaplar: satır {ids} "
                f"(en düşük cevap benzerliği ~{lowest:.2f})",
            ))
    return sorted(findings, key=lambda f: f.example_ids)
