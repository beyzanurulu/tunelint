"""conflict kontrolü: aynı veya çok benzer soruya belirgin farklı cevaplar.

Prompt'u birebir aynı (normalize hash) veya yakın tekrar (MinHash LSH) olan
örnekler union-find ile gruplanır. Grupta cevap benzerliği conflict_threshold'un
altında kalan bir çift varsa grup warning olarak raporlanır. Bu kontrol örnek
silmez: bazı soruların gerçekten birden fazla doğru cevabı olabilir.
"""

from itertools import combinations

from ..models import Config, Example, Finding
from .duplicate import group_by, prompt_hash
from .near_duplicate import group_pairs, jaccard, shingles, similar_pairs

CHECK = "conflict"


def question(ex: Example) -> str:
    """Asıl soru: talimat formatında instruction, sohbette son user mesajı."""
    raw = ex.raw if isinstance(ex.raw, dict) else {}
    if ex.is_chat:
        users = [m for m in raw.get("messages") or []
                 if isinstance(m, dict) and m.get("role") == "user"]
        return str(users[-1].get("content") or "") if users else ex.prompt
    return str(raw.get("instruction") or "")


def prompt_groups(examples: list[Example], threshold: float) -> list[list[int]]:
    """Prompt'u birebir aynı ya da yakın tekrar olan örnek grupları.

    Yakın tekrar için sorunun kendisinin de benzer olması gerekir; yoksa aynı uzun
    metin üzerine farklı talimat veren örnekler ("özetle" / "tonunu belirle") aynı
    soru sayılır.
    """
    pairs = [(g[0].id, ex.id) for g in group_by(examples, prompt_hash) for ex in g[1:]]
    prompts = {ex.id: shingles(ex.prompt) for ex in examples}
    questions = {ex.id: shingles(question(ex)) for ex in examples}
    pairs += [(a, b) for a, b, _ in similar_pairs(prompts, threshold)
              if jaccard(questions[a], questions[b]) >= threshold]
    return group_pairs(pairs)


def run(train: list[Example], eval: list[Example] | None, config: Config) -> list[Finding]:
    # boş cevaplar format kontrolünün işi; çelişki sayılmaz
    examples = [ex for ex in train if ex.response.strip()]
    if len(examples) < 2:
        return []
    by_id = {ex.id: ex for ex in examples}

    findings = []
    for group in prompt_groups(examples, config.near_dup_threshold):
        responses = [shingles(by_id[i].response) for i in group]
        lowest = min(jaccard(a, b) for a, b in combinations(responses, 2))
        if lowest < config.conflict_threshold:
            ids = ", ".join(str(i) for i in group)
            findings.append(Finding(
                CHECK, "warning", group,
                f"Aynı veya benzer soruya farklı cevaplar: satır {ids} "
                f"(en düşük cevap benzerliği {lowest:.2f})",
            ))
    return sorted(findings, key=lambda f: f.example_ids)
