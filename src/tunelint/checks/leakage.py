"""leakage kontrolü: eval örneklerinin train'de birebir veya yakın karşılığı.

Birebir: aynı normalize hash. Yakın: train örnekleri MinHash LSH'e eklenir, eval
örnekleri sorgu olarak kullanılır; yakın tekrar tanımı near_duplicate ile aynıdır.
Bu kontrolün bulgularında example_ids EVAL satır numaralarıdır; train eşleri
mesajda yazar. Temiz çıktıda sızan örnekler
train'den değil eval.clean.jsonl'den çıkarılır.
"""

from collections import defaultdict
from functools import cache

from ..models import Config, Example, Finding
from .duplicate import example_hash
from .near_duplicate import (
    Signatures,
    build_index,
    example_text,
    jaccard,
    query_hashes,
    shingles,
)

CHECK = "leakage"


def run(train: list[Example], eval: list[Example] | None, config: Config) -> list[Finding]:
    if not eval or not train:
        return []

    train_by_hash: dict[str, list[int]] = defaultdict(list)
    for ex in train:
        train_by_hash[example_hash(ex)].append(ex.id)

    findings = []
    near_candidates = []
    for ex in eval:
        exact = train_by_hash.get(example_hash(ex))
        if exact:
            message = f"Eval satır {ex.id}, train satır {_ids(exact)} ile birebir aynı"
            findings.append(Finding(CHECK, "error", [ex.id], message))
        else:
            near_candidates.append(ex)

    if near_candidates:
        threshold = config.near_dup_threshold
        full = {ex.id: shingles(example_text(ex)) for ex in train}
        by_id = {ex.id: ex for ex in train}
        response = cache(lambda i: shingles(by_id[i].response))  # yalnızca adaylar için
        lsh, hashes = build_index(full, threshold)
        sig = Signatures(full, hashes)
        queries = [shingles(example_text(ex)) for ex in near_candidates]
        for ex, q, mh in zip(near_candidates, queries, query_hashes(queries), strict=True):
            r = shingles(ex.response)
            matches = sorted(
                t for t in sig.likely(lsh.query(mh), mh, threshold)
                if jaccard(q, full[t]) >= threshold
                and jaccard(r, response(t)) >= config.conflict_threshold
            )
            if matches:
                findings.append(Finding(CHECK, "error", [ex.id],
                                        f"Eval satır {ex.id}, train satır {_ids(matches)} "
                                        "ile yakın tekrar"))

    return sorted(findings, key=lambda f: f.example_ids)


def _ids(ids: list[int]) -> str:
    return ", ".join(str(i) for i in sorted(ids))


def leaked_eval_ids(findings: list[Finding]) -> set[int]:
    return {i for f in findings if f.check == CHECK for i in f.example_ids}


def summary(findings: list[Finding], n_eval: int) -> str:
    pct = 100 * len(leaked_eval_ids(findings)) / n_eval if n_eval else 0.0
    return f"Değerlendirme setinin %{pct:.1f}'i eğitimde de var"
