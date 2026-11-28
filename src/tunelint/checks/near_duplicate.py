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

from functools import cache
from zlib import crc32

import numpy as np
from datasketch import MinHash, MinHashLSH

from ..models import Config, Example, Finding
from .duplicate import duplicate_ids, normalize

CHECK = "near_duplicate"
NUM_PERM = 128
SHINGLE_SIZE = 5
LSH_MARGIN = 0.2  # LSH eşiği biraz düşük tutulur ki eşik civarındaki çiftler kaçmasın
ESTIMATE_MARGIN = 0.1  # MinHash tahminiyle ön elemede bırakılan pay


_MULT = np.uint64(1_099_511_628_211)  # kayan hash çarpanı (FNV asal sayısı)
_MASK = np.uint64(0xFFFFFFFF)


def shingles(text: str, n: int = SHINGLE_SIZE) -> frozenset[int]:
    """Kelime n-gram'larının 32 bit hash değerleri. n'den kısa metinler tek shingle olur.

    Her kelimenin crc32'si bir kez alınır, n'li pencereler numpy ile tek seferde
    birleştirilir. Bu, datasketch'in her shingle'ı Python'da SHA-1 ile hash'lemesinden
    çok daha hızlıdır ve çalışmadan çalışmaya aynı sonucu verir. 32 bitte çakışma
    olasılığı bir metnin birkaç bin shingle'ı için ihmal edilebilir.
    """
    words = normalize(text).split()
    w = np.fromiter((crc32(x.encode("utf-8")) for x in words), dtype=np.uint64,
                    count=len(words))
    width = min(n, len(words))  # n'den kısa metinde tek pencere
    count = max(1, len(words) - n + 1)
    h = np.zeros(count, dtype=np.uint64)
    for k in range(width):
        h = h * _MULT + w[k : k + count]
    return frozenset((h & _MASK).tolist())


def _identity(x: int) -> int:
    return x


def _minhashes(sets: list[frozenset[int]]) -> list[MinHash]:
    return MinHash.bulk(sets, num_perm=NUM_PERM, hashfunc=_identity)


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)  # birleşim kümesi kurmadan: |A∪B| = |A| + |B| - |A∩B|
    return inter / (len(a) + len(b) - inter)


def size_allows(a: frozenset, b: frozenset, threshold: float) -> bool:
    """Jaccard en fazla küçük/büyük boyut oranı olabilir; bu kesin eleme hiç çift kaçırmaz."""
    small, large = sorted((len(a), len(b)))
    return small >= threshold * large


def build_index(sets: dict, threshold: float) -> tuple[MinHashLSH, list[MinHash]]:
    """Anahtar -> shingle kümesi sözlüğünden LSH indeksi ve sırasıyla MinHash'ler."""
    lsh = MinHashLSH(threshold=max(0.1, threshold - LSH_MARGIN), num_perm=NUM_PERM)
    hashes = _minhashes(list(sets.values()))
    with lsh.insertion_session() as session:
        for key, mh in zip(sets, hashes, strict=True):
            session.insert(key, mh)
    return lsh, hashes


def query_hashes(queries: list[frozenset]) -> list[MinHash]:
    return _minhashes(queries)


class Signatures:
    """İndeksteki MinHash'lerin matrisi: adayları gerçek Jaccard'dan önce ucuzca eler.

    Ortak uzun bir metni paylaşan binlerce örnek (ör. aynı görevin farklı dillerdeki
    çözüm istekleri) LSH'ten milyonlarca aday çift döndürebilir. Her biri için büyük
    kümelerde Jaccard hesaplamak yerine önce MinHash tahmini numpy ile toplu bakılır.
    Tahminin sapması ~0.03 olduğu için ESTIMATE_MARGIN payı gerçek çiftleri elemez.
    """

    def __init__(self, keys, hashes: list[MinHash]):
        self.pos = {k: i for i, k in enumerate(keys)}
        self.matrix = np.vstack([mh.hashvalues for mh in hashes])

    def likely(self, candidates: list, mh: MinHash, threshold: float) -> list:
        if not candidates:
            return []
        rows = self.matrix[[self.pos[c] for c in candidates]]
        estimate = (rows == mh.hashvalues).mean(axis=1)
        keep = estimate >= threshold - ESTIMATE_MARGIN
        return [c for c, k in zip(candidates, keep, strict=True) if k]


def similar_pairs(sets: dict, threshold: float):
    """Gerçek Jaccard'ı eşiğin üstünde olan (a, b, benzerlik) çiftleri, a < b."""
    lsh, hashes = build_index(sets, threshold)
    sig = Signatures(sets, hashes)
    for key, mh in zip(sets, hashes, strict=True):  # MinHash'ler yeniden hesaplanmaz
        candidates = [other for other in lsh.query(mh) if other > key]
        for other in sig.likely(candidates, mh, threshold):
            if not size_allows(sets[key], sets[other], threshold):
                continue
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
    by_id = {ex.id: ex for ex in candidates}
    # cevap shingle'ları yalnızca aday çiftler için, gerektikçe hesaplanır
    response = cache(lambda i: shingles(by_id[i].response))

    best: dict[int, float] = {}
    pairs = []
    for a, b, sim in similar_pairs(full, config.near_dup_threshold):
        if jaccard(response(a), response(b)) < config.conflict_threshold:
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
