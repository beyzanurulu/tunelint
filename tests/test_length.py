import pytest

from tunelint.checks import length
from tunelint.loader import load_jsonl, to_example
from tunelint.models import Config


class WordTokenizer:
    """Testler için ağ gerektirmeyen sahte tokenizer: her kelime bir token."""

    def __init__(self):
        self.calls = 0

    def __call__(self, texts, add_special_tokens=False):
        self.calls += 1
        return {"input_ids": [t.split() for t in texts]}


def _ex(i, prompt, response):
    return to_example(i, {"instruction": prompt, "output": response})


def test_uzun_error_kisa_warning():
    examples = [
        _ex(1, "kısa", "x"),                    # 2 token
        _ex(2, "bir iki üç", "dört beş altı"),  # 6 token
        _ex(3, "a " * 10, "b " * 10),           # 20 token
    ]
    config = Config(max_tokens=10, min_tokens=5)
    findings = length.run(examples, None, config, tokenizer=WordTokenizer())
    assert [(f.example_ids, f.severity) for f in findings] == [([1], "warning"), ([3], "error")]
    assert "20 token" in findings[1].message


def test_toplu_tokenizasyon(monkeypatch):
    monkeypatch.setattr(length, "BATCH_SIZE", 2)
    tok = WordTokenizer()
    counts = length.count_tokens([_ex(i, "a b", "c") for i in range(5)], tok)
    assert counts == [3] * 5
    assert tok.calls == 3  # 5 örnek, 2'şerli parti


def test_ornek_dosya(train_path):
    examples, _ = load_jsonl(train_path)
    findings = length.run(examples, None, Config(min_tokens=5), tokenizer=WordTokenizer())
    # boş cevaplı 4 ve 5 ile cevabı eksik 10 numaralı satır kısa kalır
    assert {f.example_ids[0] for f in findings} == {4, 5, 10}
    assert all(f.severity == "warning" for f in findings)


def test_model_verilmezse_atlanir():
    findings = length.run([_ex(1, "a", "b")], None, Config(model=None))
    assert len(findings) == 1
    assert findings[0].severity == "warning" and findings[0].example_ids == []


def test_tokenizer_yuklenemezse_atlanir(monkeypatch):
    def fail(model):
        raise OSError("bulunamadı")

    monkeypatch.setattr(length, "load_tokenizer", fail)
    findings = length.run([_ex(1, "a", "b")], None, Config(model="yok/boyle-model"))
    assert len(findings) == 1
    assert findings[0].severity == "warning"
    assert "Kontrol atlandı" in findings[0].message


def test_gercek_tokenizer():
    pytest.importorskip("transformers")
    try:
        tok = length.load_tokenizer("Qwen/Qwen2.5-0.5B")
    except Exception:
        pytest.skip("Tokenizer indirilemedi (ağ yok?)")
    counts = length.count_tokens([_ex(1, "Merhaba dünya", "Selam")], tok)
    assert counts[0] > 0
