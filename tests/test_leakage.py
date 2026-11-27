from tunelint.checks import leakage
from tunelint.loader import load_jsonl, to_example
from tunelint.models import Config

from .test_near_duplicate import LONG


def _ex(i, prompt, response):
    return to_example(i, {"instruction": prompt, "output": response})


def test_ornek_dosya(train_path, eval_path):
    train, _ = load_jsonl(train_path)
    eval_, _ = load_jsonl(eval_path)
    findings = leakage.run(train, eval_, Config())
    assert [(f.example_ids, f.severity) for f in findings] == [([1], "error"), ([2], "error")]
    assert "train satır 8 ile birebir" in findings[0].message
    assert "train satır 14 ile yakın" in findings[1].message
    assert leakage.summary(findings, len(eval_)) == "Değerlendirme setinin %10.0'i eğitimde de var"


def test_eval_yoksa_bos():
    assert leakage.run([_ex(1, "a", "b")], None, Config()) == []


def test_birebir_tum_train_esleri_yazilir():
    train = [_ex(1, "Soru", "Cevap"), _ex(2, "x", "y"), _ex(3, "soru", "cevap ")]
    findings = leakage.run(train, [_ex(1, "SORU", "Cevap")], Config())
    assert [f.example_ids for f in findings] == [[1]]
    assert "train satır 1, 3" in findings[0].message


def test_yakin_sizinti_ve_temiz_eval():
    train = [_ex(1, "uyku", LONG)]
    eval_ = [_ex(1, "uyku", LONG + " bence"), _ex(2, "başka", "alakasız bir cevap metni burada")]
    findings = leakage.run(train, eval_, Config())
    assert leakage.leaked_eval_ids(findings) == {1}
    assert leakage.summary(findings, 2) == "Değerlendirme setinin %50.0'i eğitimde de var"


def test_ayni_paragraf_farkli_soru_sizinti_sayilmaz():
    train = [_ex(1, LONG + " kaç saat önerilir?", "Yedi ile dokuz saat.")]
    eval_ = [_ex(1, LONG + " ne güçlenir?", "Bağışıklık sistemi.")]
    assert leakage.run(train, eval_, Config()) == []
