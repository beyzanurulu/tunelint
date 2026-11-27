"""length kontrolü: modelin tokenizer'ıyla token sayısı.

--max-tokens üstü error, --min-tokens altı warning. Tokenizer yüklenemezse kontrol
atlanır ve tek bir warning döner; program durmaz.
"""

from ..models import Config, Example, Finding

CHECK = "length"
BATCH_SIZE = 1000


def load_tokenizer(model: str):
    from transformers import AutoTokenizer  # ağır import, yalnızca gerektiğinde

    return AutoTokenizer.from_pretrained(model)


def example_text(ex: Example) -> str:
    return f"{ex.prompt}\n{ex.response}"


def count_tokens(examples: list[Example], tokenizer) -> list[int]:
    """Her örneğin toplam (prompt + cevap) token sayısı, toplu tokenizasyonla."""
    counts: list[int] = []
    for start in range(0, len(examples), BATCH_SIZE):
        texts = [example_text(ex) for ex in examples[start : start + BATCH_SIZE]]
        ids = tokenizer(texts, add_special_tokens=False)["input_ids"]
        counts.extend(len(x) for x in ids)
    return counts


def run(
    train: list[Example], eval: list[Example] | None, config: Config, tokenizer=None
) -> list[Finding]:
    if tokenizer is None:
        if not config.model:
            return [Finding(CHECK, "warning", [], "--model verilmedi, uzunluk kontrolü atlandı")]
        try:
            tokenizer = load_tokenizer(config.model)
        except Exception as e:  # ağ hatası, yanlış model adı vb.
            return [Finding(CHECK, "warning", [],
                            f"Tokenizer yüklenemedi ({config.model}): {e}. Kontrol atlandı")]

    findings = []
    for ex, n in zip(train, count_tokens(train, tokenizer), strict=True):
        if n > config.max_tokens:
            findings.append(Finding(CHECK, "error", [ex.id],
                                    f"{n} token, sınır {config.max_tokens}"))
        elif n < config.min_tokens:
            findings.append(Finding(CHECK, "warning", [ex.id],
                                    f"{n} token, çok kısa (en az {config.min_tokens})"))
    return findings
