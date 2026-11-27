from tunelint.checks import duplicate
from tunelint.loader import load_jsonl, to_example
from tunelint.models import Config


def _ex(i, prompt, response):
    return to_example(i, {"instruction": prompt, "output": response})


def test_normalize():
    assert duplicate.normalize("  Merhaba\n\tDÜNYA   nasılsın ") == "merhaba dünya nasılsın"


def test_normalize_turkce_buyuk_i():
    assert duplicate.normalize("İSPANYA İzmir") == duplicate.normalize("ispanya izmir")


def test_ornek_dosya(train_path):
    examples, _ = load_jsonl(train_path)
    findings = duplicate.run(examples, None, Config())
    assert [(f.example_ids, f.severity) for f in findings] == [([3], "error")]
    assert "Satır 2" in findings[0].message


def test_ilk_ornek_kalir_digerleri_raporlanir():
    examples = [_ex(1, "Soru", "Cevap"), _ex(2, "başka", "x"),
                _ex(3, "soru ", "cevap"), _ex(4, "SORU", "  Cevap")]
    findings = duplicate.run(examples, None, Config())
    assert [f.example_ids for f in findings] == [[3], [4]]
    assert all("Satır 1" in f.message for f in findings)


def test_prompt_cevap_siniri_kaymasi_tekrar_sayilmaz():
    # "a b" + "c" ile "a" + "b c" birleşince aynı metin olur ama aynı örnek değildir
    assert duplicate.run([_ex(1, "a b", "c"), _ex(2, "a", "b c")], None, Config()) == []


def test_ayni_prompt_farkli_cevap_tekrar_degil_ama_sayilir():
    examples = [_ex(1, "Soru", "A"), _ex(2, "soru", "B"), _ex(3, "Soru", "A"), _ex(4, "x", "y")]
    assert [f.example_ids for f in duplicate.run(examples, None, Config())] == [[3]]
    assert duplicate.count_same_prompt(examples) == 3


def test_ornek_dosyada_ayni_prompt_sayisi(train_path):
    examples, _ = load_jsonl(train_path)
    # 1-9 (Fransa), 2-3 (liste), 6-7 (egzersiz)
    assert duplicate.count_same_prompt(examples) == 6
