from tunelint.checks import conflict
from tunelint.loader import load_jsonl, to_example
from tunelint.models import Config

from .test_near_duplicate import LONG


def _ex(i, prompt, response):
    return to_example(i, {"instruction": prompt, "output": response})


def test_ornek_dosya(train_path):
    examples, _ = load_jsonl(train_path)
    findings = conflict.run(examples, None, Config())
    # 1 ve 9 aynı soru, farklı cevap. 2-3 ve 6-7 aynı soru ama cevaplar benzer.
    assert [(f.example_ids, f.severity) for f in findings] == [([1, 9], "warning")]


def test_ayni_soru_ayni_cevap_celiski_degil():
    assert conflict.run([_ex(1, "Soru?", "Cevap"), _ex(2, "soru?", "cevap")], None, Config()) == []


def test_yakin_tekrar_soru_farkli_cevap():
    examples = [_ex(1, LONG, "Evet"), _ex(2, LONG + " lütfen", "Hayır"), _ex(3, "başka", "Evet")]
    findings = conflict.run(examples, None, Config())
    assert [f.example_ids for f in findings] == [[1, 2]]


def test_bos_cevap_celiski_sayilmaz():
    assert conflict.run([_ex(1, "Soru?", "Cevap"), _ex(2, "Soru?", " ")], None, Config()) == []


def test_esik_degistirilebilir():
    a = _ex(1, "Soru?", LONG)
    b = _ex(2, "Soru?", LONG.replace("enerjiyi", "verimi"))  # cevap benzerliği ~0.7
    assert conflict.run([a, b], None, Config()) == []
    assert len(conflict.run([a, b], None, Config(conflict_threshold=0.9))) == 1


def test_ayni_metin_farkli_talimat_celiski_degil():
    a = to_example(1, {"instruction": "Paragrafı özetle.", "input": LONG,
                       "output": "Uyku önemlidir."})
    b = to_example(2, {"instruction": "Paragrafın tonunu belirle.", "input": LONG,
                       "output": "Bilgilendirici bir ton."})
    assert conflict.run([a, b], None, Config()) == []


def test_sohbette_soru_son_user_mesaji():
    ex = to_example(1, {"messages": [{"role": "system", "content": "Kısa cevap ver."},
                                     {"role": "user", "content": "Selam"},
                                     {"role": "assistant", "content": "Merhaba"},
                                     {"role": "user", "content": "Saat kaç?"},
                                     {"role": "assistant", "content": "On iki."}]})
    assert conflict.question(ex) == "Saat kaç?"
