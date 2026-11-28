from tunelint.checks import format as format_check
from tunelint.loader import load_jsonl, to_example
from tunelint.models import Config


def _messages(ex):
    return [f.message for f in format_check.run([ex], None, Config())]


def _chat(*roles, last_content="cevap"):
    msgs = [{"role": r, "content": "metin"} for r in roles]
    msgs[-1]["content"] = last_content
    return to_example(1, {"messages": msgs})


def test_ornek_dosyadaki_sorunlar(train_path):
    examples, _ = load_jsonl(train_path)
    findings = format_check.run(examples, None, Config())
    by_id = {}
    for f in findings:
        assert f.severity == "error"
        by_id.setdefault(f.example_ids[0], []).append(f.message)
    assert by_id[4] == ["Boş cevap"]
    assert by_id[5] == ["Boş cevap"]
    assert by_id[10] == ["Eksik alan: output"]
    assert by_id[12] == [
        "Rol sırası: sohbet assistant ile başlıyor",
        "Rol sırası: sohbet assistant ile bitmiyor",
    ]
    assert set(by_id) == {4, 5, 10, 12}


def test_gecerli_ornekler_temiz():
    assert _messages(to_example(1, {"instruction": "a", "input": "", "output": "b"})) == []
    assert _messages(to_example(1, {"instruction": "a", "output": "b"})) == []
    assert _messages(_chat("system", "user", "assistant", "user", "assistant")) == []


def test_eksik_alan():
    assert _messages(to_example(1, {"output": "b"})) == ["Eksik alan: instruction"]
    assert _messages(to_example(1, {"instruction": "a", "output": None})) == ["Eksik alan: output"]
    assert _messages(to_example(1, {"foo": 1})) == ["Eksik alan: instruction, output"]


def test_sadece_bosluk_cevap():
    assert _messages(to_example(1, {"instruction": "a", "output": " \n\t"})) == ["Boş cevap"]


def test_json_nesnesi_olmayan_kayit():
    assert _messages(to_example(1, [1, 2])) == ["Kayıt bir JSON nesnesi değil"]


def test_sohbet_assistant_ile_basliyor():
    assert _messages(_chat("assistant", "user", "assistant")) == [
        "Rol sırası: sohbet assistant ile başlıyor"
    ]


def test_sohbet_system_sonrasi_assistant_ile_basliyor():
    assert "Rol sırası: sohbet assistant ile başlıyor" in _messages(
        _chat("system", "assistant", "user", "assistant")
    )


def test_sohbet_art_arda_ayni_rol():
    assert _messages(_chat("user", "user", "assistant")) == [
        "Rol sırası: art arda iki 'user' mesajı"
    ]


def test_sohbet_assistant_ile_bitmiyor():
    assert _messages(_chat("user", "assistant", "user")) == [
        "Rol sırası: sohbet assistant ile bitmiyor"
    ]


def test_sohbet_bos_cevap():
    assert _messages(_chat("user", "assistant", last_content="  ")) == ["Boş cevap"]


def test_sohbet_bozuk_mesajlar():
    assert _messages(to_example(1, {"messages": []})) == ["'messages' boş veya liste değil"]
    assert _messages(to_example(1, {"messages": [{"role": "user"}]})) == [
        "Eksik alan: her mesajda metin 'content' olmalı"
    ]
    assert _messages(to_example(1, {"messages": [{"role": "bot", "content": "x"}]})) == [
        "Bilinmeyen rol: ['bot']"
    ]


def test_cevap_yer_tutucu_error():
    for value in ["<nooutput>", " <no output> ", "N/A", "No output."]:
        assert _messages(to_example(1, {"instruction": "a", "output": value})) == [
            f"Cevap yer tutucu: {value.strip()!r}"
        ]
    # "None" cevapta geçerli olabilir ("Hangileri asal?" -> "None")
    assert _messages(to_example(1, {"instruction": "a", "output": "None"})) == []


def test_girdi_yer_tutucu_warning():
    for value in ["<noinput>", "None", " none ", "N/A", "null"]:
        findings = format_check.run(
            [to_example(1, {"instruction": "a", "input": value, "output": "b"})], None, Config()
        )
        assert [(f.severity, f.message) for f in findings] == [
            ("warning", f"Girdi yer tutucu: {value.strip()!r} (boş olmalı)")
        ]
    ex = to_example(1, {"instruction": "a", "input": "Nonetheless", "output": "b"})
    assert _messages(ex) == []
