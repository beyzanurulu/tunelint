"""near_duplicate kontrolü: datasketch MinHash + LSH ile yakın tekrar.

Metin normalize edilip kelime 5-gram'larına bölünür. LSH aday çiftleri bulur,
MinHash tahmini benzerlik eşiğin üstündeyse çift aynı gruba alınır (union-find).
Her grupta ilk örnek kalır, diğerleri error olarak raporlanır. Birebir tekrar
olarak işaretlenmiş örnekler bu kontrole hiç girmez.

Buradaki yardımcılar leakage ve conflict kontrollerinde de kullanılır.
"""

from datasketch import MinHash, MinHashLSH

from ..models import Config, Example, Finding
from .duplicate import duplicate_ids, normalize

CHECK = "near_duplicate"
NUM_PERM = 128
SHINGLE_SIZE = 5


def shingles(text: str, n: int = SHINGLE_SIZE) -> set[bytes]:
    """Kelime n-gram'ları. n'den kısa metinler tek bir shingle olur."""
    words = normalize(text).split()
    if len(words) <= n:
        return {" ".join(words).encode("utf-8")}
    return {" ".join(words[i : i + n]).encode("utf-8") for i in range(len(words) - n + 1)}


def minhashes(texts: list[str]) -> list[MinHash]:
    return MinHash.bulk([shingles(t) for t in texts], num_perm=NUM_PERM)


def build_lsh(keys: list, hashes: list[MinHash], threshold: float) -> MinHashLSH:
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    with lsh.insertion_session() as session:
        for key, mh in zip(keys, hashes, strict=True):
            session.insert(key, mh)
    return lsh


def similar_pairs(keys: list, hashes: list[MinHash], threshold: float):
    """Benzerliği eşiğin üstünde olan (key_a, key_b, benzerlik) çiftleri, a < b."""
    lsh = build_lsh(keys, hashes, threshold)
    by_key = dict(zip(keys, hashes, strict=True))
    for key, mh in by_key.items():
        for other in lsh.query(mh):
            if other > key:
                sim = mh.jaccard(by_key[other])
                if sim >= threshold:
                    yield key, other, sim


def group_pairs(pairs) -> list[list]:
    """Union-find: çiftlerden bağlantılı grupları çıkarır, her grup sıralı."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    groups: dict = {}
    for x in parent:
        groups.setdefault(find(x), []).append(x)
    return [sorted(g) for g in groups.values()]


def example_text(ex: Example) -> str:
    return f"{ex.prompt}\n{ex.response}"


def run(train: list[Example], eval: list[Example] | None, config: Config) -> list[Finding]:
    skip = duplicate_ids(train)
    candidates = [ex for ex in train if ex.id not in skip]
    if len(candidates) < 2:
        return []
    keys = [ex.id for ex in candidates]
    hashes = minhashes([example_text(ex) for ex in candidates])

    best: dict[int, float] = {}
    pairs = []
    for a, b, sim in similar_pairs(keys, hashes, config.near_dup_threshold):
        pairs.append((a, b))
        for k in (a, b):  # her örneğin gruptaki en yüksek benzerliği
            best[k] = max(best.get(k, 0.0), sim)

    findings = []
    for group in group_pairs(pairs):
        kept = group[0]
        for ex_id in group[1:]:
            findings.append(Finding(
                CHECK, "error", [ex_id],
                f"Satır {kept} ile yakın tekrar grubunda (benzerlik ~{best[ex_id]:.2f})",
            ))
    return sorted(findings, key=lambda f: f.example_ids)
