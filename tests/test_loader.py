from tunelint.loader import load_jsonl, to_example


def test_ornek_dosya_yuklenir_bozuk_satir_raporlanir(train_path):
    examples, findings = load_jsonl(train_path)
    assert len(examples) == 19  # 20 satırdan biri bozuk JSON
    assert [f.example_ids for f in findings] == [[13]]
    assert findings[0].check == "format" and findings[0].severity == "error"
    assert 13 not in [ex.id for ex in examples]


def test_id_satir_numarasidir(train_path):
    examples, _ = load_jsonl(train_path)
    assert examples[0].id == 1
    assert examples[-1].id == 20


def test_talimat_formati():
    ex = to_example(1, {"instruction": "Çevir.", "input": "Merhaba", "output": "Hello"})
    assert ex.prompt == "Çevir.\nMerhaba"
    assert ex.response == "Hello"
    assert not ex.is_chat


def test_talimat_bos_input_prompta_eklenmez():
    ex = to_example(1, {"instruction": "Soru?", "input": "", "output": "Cevap"})
    assert ex.prompt == "Soru?"


def test_sohbet_formati():
    record = {"messages": [
        {"role": "system", "content": "Kısa cevap ver."},
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2"},
    ]}
    ex = to_example(5, record)
    assert ex.is_chat
    assert ex.prompt == "Kısa cevap ver.\n1+1?"
    assert ex.response == "2"
    assert ex.raw is record


def test_sohbet_assistant_ile_bitmiyorsa_cevap_bos():
    ex = to_example(1, {"messages": [{"role": "user", "content": "Selam"}]})
    assert ex.response == ""
    assert ex.prompt == "Selam"


def test_bos_satirlar_atlanir(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"instruction": "a", "output": "b"}\n\n   \n', encoding="utf-8")
    examples, findings = load_jsonl(p)
    assert len(examples) == 1 and findings == []
