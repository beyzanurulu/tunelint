"""leakage kontrolü: eval örneklerinin train'de birebir veya yakın karşılığı.

Birebir: aynı normalize hash. Yakın: train örnekleri MinHash LSH'e eklenir, eval
örnekleri sorgu olarak kullanılır. Bu kontrolün bulgularında example_ids EVAL
satır numaralarıdır; train eşleri mesajda yazar. Temiz çıktıda sızan örnekler
train'den değil eval.clean.jsonl'den çıkarılır.
"""

from collections import defaultdict

from ..models import Config, Example, Finding
from .duplicate import example_hash
from .near_duplicate import build_lsh, example_text, minhashes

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
        train_hashes = minhashes([example_text(ex) for ex in train])
        lsh = build_lsh([ex.id for ex in train], train_hashes, config.near_dup_threshold)
        by_id = dict(zip([ex.id for ex in train], train_hashes, strict=True))
        eval_hashes = minhashes([example_text(ex) for ex in near_candidates])
        for ex, mh in zip(near_candidates, eval_hashes, strict=True):
            matches = sorted(
                t for t in lsh.query(mh) if mh.jaccard(by_id[t]) >= config.near_dup_threshold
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
