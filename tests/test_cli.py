import hashlib
import json

from typer.testing import CliRunner

from tunelint.cli import app


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_help_calisir():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "check" in result.output


def test_uctan_uca_ornek_dosyalar(train_path, eval_path, tmp_path):
    before = (_sha(train_path), _sha(eval_path))
    out = tmp_path / "rapor"
    result = CliRunner().invoke(
        app, ["check", str(train_path), "--eval", str(eval_path), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output

    # girdi dosyaları değişmemeli
    assert (_sha(train_path), _sha(eval_path)) == before

    data = json.loads((out / "findings.json").read_text(encoding="utf-8"))
    by_check = {}
    for f in data["findings"]:
        if f["example_ids"]:
            by_check[f["check"]] = by_check.get(f["check"], 0) + 1
    assert by_check == {
        "format": 6,          # bozuk JSON, 2 boş cevap, eksik alan, 2 rol sırası hatası
        "duplicate": 1,
        "near_duplicate": 1,
        "leakage": 2,
        "conflict": 1,
    }
    assert data["skipped_checks"] == {"length": "--model verilmedi"}

    # 20 satırdan 7'si çıkar: 3 (tekrar), 4, 5 (boş), 7 (yakın tekrar), 10, 12, 13
    assert [r["id"] for r in data["removed_train"]] == [3, 4, 5, 7, 10, 12, 13]
    train_clean = (out / "train.clean.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(train_clean) == 13
    # conflict silmez: 1 ve 9 temiz veride kalır
    assert "Marsilya" in "".join(train_clean)

    assert data["removed_eval"] == [1, 2]
    eval_clean = (out / "eval.clean.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(eval_clean) == 18

    assert "Değerlendirme setinin %10.0'i eğitimde de var" in result.output
    assert "Kalan 13" in result.output


def test_eval_olmadan(train_path, tmp_path):
    result = CliRunner().invoke(app, ["check", str(train_path), "--out", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "eval.clean.jsonl").exists()
    data = json.loads((tmp_path / "findings.json").read_text(encoding="utf-8"))
    assert data["skipped_checks"]["leakage"] == "--eval verilmedi"


def test_cikti_girdinin_ustune_yazmaz(tmp_path):
    src = tmp_path / "train.clean.jsonl"
    src.write_text('{"instruction": "a", "output": "b"}\n', encoding="utf-8")
    before = _sha(src)
    result = CliRunner().invoke(app, ["check", str(src), "--out", str(tmp_path)])
    assert result.exit_code == 1
    assert _sha(src) == before
