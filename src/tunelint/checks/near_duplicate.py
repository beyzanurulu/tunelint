"""near_duplicate kontrolü: datasketch MinHash + LSH ile yakın tekrar.

Metin normalize edilip kelime 5-gram'larına (shingle) bölünür. LSH yalnızca aday
çiftleri bulur; karar shingle kümelerinin gerçek Jaccard benzerliğiyle verilir
(MinHash tahmini ±0.03 oynayabildiği için). İki örnek yakın tekrar sayılırsa:
  - prompt+cevap benzerliği >= near_dup_threshold, ve
  - cevaplar belirgin farklı değil (cevap benzerliği >= conflict_threshold).
İkinci koşul, aynı uzun paragraf üzerine farklı sorular soran örneklerin tekrar
sayılıp silinmesini önler. Gruplar union-find ile birleştirilir; her grupta ilk
örnek kalır, diğerleri error olur. Birebir tekrarlar bu kontrole girmez.

Buradaki yardımcılar leakage ve conflict kontrollerinde de kullanılır.
"""

from datasketch import MinHash, MinHashLSH

from ..models import Config, Example, Finding
from .duplicate import duplicate_ids, normalize

CHECK = "near_duplicate"
NUM_PERM = 128
SHINGLE_SIZE = 5
LSH_MARGIN = 0.1  # LSH eşiği biraz düşük tutulur ki eşik civarındaki çiftler kaçmasın


def shingles(text: str, n: int = SHINGLE_SIZE) -> frozenset[bytes]:
    """Kelime n-gram'ları. n'den kısa metinler tek bir shingle olur."""
    words = normalize(text).split()
    if len(words) <= n:
        return frozenset({" ".join(words).encode("utf-8")})
    return frozenset(" ".join(words[i : i + n]).encode("utf-8")
                     for i in range(len(words) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def build_index(sets: dict, threshold: float) -> MinHashLSH:
    """Anahtar -> shingle kümesi sözlüğünden LSH indeksi."""
    lsh = MinHashLSH(threshold=max(0.1, threshold - LSH_MARGIN), num_perm=NUM_PERM)
    hashes = MinHash.bulk(list(sets.values()), num_perm=NUM_PERM)
    with lsh.insertion_session() as session:
        for key, mh in zip(sets, hashes, strict=True):
            session.insert(key, mh)
    return lsh


def query_index(lsh: MinHashLSH, queries: list[frozenset]) -> list[list]:
    """Her sorgu kümesi için LSH aday anahtarları."""
    return [lsh.query(mh) for mh in MinHash.bulk(queries, num_perm=NUM_PERM)]


def similar_pairs(sets: dict, threshold: float):
    """Gerçek Jaccard'ı eşiğin üstünde olan (a, b, benzerlik) çiftleri, a < b."""
    keys = list(sets)
    lsh = build_index(sets, threshold)
    for key, candidates in zip(keys, query_index(lsh, list(sets.values())), strict=True):
        for other in candidates:
            if other > key:
                sim = jaccard(sets[key], sets[other])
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
    full = {ex.id: shingles(example_text(ex)) for ex in candidates}
    responses = {ex.id: shingles(ex.response) for ex in candidates}

    best: dict[int, float] = {}
    pairs = []
    for a, b, sim in similar_pairs(full, config.near_dup_threshold):
        if jaccard(responses[a], responses[b]) < config.conflict_threshold:
            continue  # ortak metin, farklı cevap: tekrar değil
        pairs.append((a, b))
        for k in (a, b):  # her örneğin gruptaki en yüksek benzerliği
            best[k] = max(best.get(k, 0.0), sim)

    findings = []
    for group in group_pairs(pairs):
        kept = group[0]
        for ex_id in group[1:]:
            findings.append(Finding(
                CHECK, "error", [ex_id],
                f"Satır {kept} ile yakın tekrar grubunda (benzerlik {best[ex_id]:.2f})",
            ))
    return sorted(findings, key=lambda f: f.example_ids)
