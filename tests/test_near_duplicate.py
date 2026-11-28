from tunelint.checks import near_duplicate as nd
from tunelint.loader import load_jsonl, to_example
from tunelint.models import Config

LONG = ("Düzenli uyku bağışıklık sistemini güçlendirir dikkat ve hafızayı iyileştirir "
        "ruh halini dengeler ve gün içindeki enerjiyi artırır yetişkinler için yedi ile "
        "dokuz saat arası uyku genellikle önerilir")


def _ex(i, prompt, response):
    return to_example(i, {"instruction": prompt, "output": response})


def test_shingles():
    assert len(nd.shingles("a b c d e f g")) == 3
    assert nd.shingles("Kısa  METİN") == nd.shingles("kısa metin")
    assert len(nd.shingles("Kısa  METİN")) == 1


def test_ornek_dosya(train_path):
    examples, _ = load_jsonl(train_path)
    findings = nd.run(examples, None, Config())
    # 6 ve 7 yalnızca son kelimede farklı; 2-3 birebir tekrar olduğu için sayılmaz
    assert [(f.example_ids, f.severity) for f in findings] == [([7], "error")]
    assert "Satır 6" in findings[0].message


def test_birebir_tekrar_tekrar_sayilmaz():
    examples = [_ex(1, "soru", LONG), _ex(2, "soru", LONG), _ex(3, "soru", LONG + " kesinlikle")]
    findings = nd.run(examples, None, Config())
    # 2 birebir tekrar (duplicate kontrolünün işi), yalnızca 3 yakın tekrar
    assert [f.example_ids for f in findings] == [[3]]


def test_esik_degistirilebilir():
    a = _ex(1, "soru", LONG)
    b = _ex(2, "soru", LONG.replace("enerjiyi", "verimi"))  # ortada bir kelime farklı
    assert nd.run([a, b], None, Config(near_dup_threshold=0.95)) == []
    assert [f.example_ids for f in nd.run([a, b], None, Config(near_dup_threshold=0.5))] == [[2]]


def test_farkli_metinler_eslesmez():
    examples = [_ex(1, "soru bir", LONG), _ex(2, "tamamen başka bir konu", "kedi " * 30 + "köpek")]
    assert nd.run(examples, None, Config()) == []


def test_union_find_zincir():
    groups = nd.group_pairs([(3, 4), (1, 4), (7, 8)])
    assert sorted(groups) == [[1, 3, 4], [7, 8]]


def test_zincirde_ortadaki_eleman_raporlanir():
    # 3 yalnızca küçük taraf olarak eşleşse de raporlanmalı (KeyError olmamalı)
    base = LONG.split()
    v = [" ".join(base[:i] + ["x"] + base[i + 1:]) for i in (0, 1)]
    examples = [_ex(1, "soru", LONG), _ex(2, "soru", v[0]), _ex(3, "soru", v[1])]
    findings = nd.run(examples, None, Config(near_dup_threshold=0.7))
    assert [f.example_ids for f in findings] == [[2], [3]]


def test_ayni_paragraf_farkli_soru_cevap_tekrar_sayilmaz():
    # Dolly'deki gibi: uzun ortak bağlam, farklı soru ve kısa farklı cevap
    examples = [_ex(1, LONG + " kaç saat önerilir?", "Yedi ile dokuz saat."),
                _ex(2, LONG + " ne güçlenir?", "Bağışıklık sistemi.")]
    assert nd.run(examples, None, Config()) == []


def test_jaccard():
    assert nd.jaccard(frozenset({1, 2}), frozenset({2, 3})) == 1 / 3


def test_boyut_elemesi_jaccard_ust_sinirina_uyar():
    a, b = frozenset(range(10)), frozenset(range(20))
    assert nd.jaccard(a, b) == 0.5
    assert nd.size_allows(a, b, 0.5) and not nd.size_allows(a, b, 0.51)
