import re

from tunelint import report
from tunelint.cli import run_checks
from tunelint.loader import to_example
from tunelint.models import Config, Finding, RunResult


def _result(train, findings, eval_=None, lengths=None, eval_lengths=None):
    return RunResult("train.jsonl", "eval.jsonl" if eval_ else None, train, eval_, findings,
                     len(train), {}, {}, lengths, eval_lengths, "kelime")


def test_ornek_dosyalarla_html(train_path, eval_path, tmp_path):
    result = run_checks(train_path, eval_path, Config())
    path = report.write_html(result, tmp_path)
    html = path.read_text(encoding="utf-8")
    assert path.name == "index.html"
    for name in report.CHECK_ORDER:
        assert f"<h3>{name}</h3>" in html
    assert "Değerlendirme setinin %10.0" in html
    assert html.count("<svg") == 2  # histogram + train/eval karşılaştırması
    assert "Marsilya" in html  # conflict örneği gösterilir
    # dış bağlantı yok: script/link/img src ya da href yok
    assert not re.search(r"<(script|link|img)\b|\bsrc=|\bhref=", html)


def test_en_fazla_20_ornek_ve_200_karakter():
    train = [to_example(i, {"instruction": "x" * 500, "output": "y"}) for i in range(1, 31)]
    findings = [Finding("duplicate", "error", [i], "tekrar") for i in range(1, 31)]
    html = report.render_html(_result(train, findings))
    assert html.count('class="item"') == 20
    assert "İlk 20 / 30 bulgu" in html
    assert "x" * 200 + "…" in html and "x" * 201 not in html


def test_html_kacislanir():
    train = [to_example(1, {"instruction": "<script>alert(1)</script>", "output": "a"})]
    html = report.render_html(_result(train, [Finding("format", "error", [1], "<b>")]))
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html


def test_eval_yoksa_karsilastirma_yok():
    train = [to_example(1, {"instruction": "a", "output": "b"})]
    html = report.render_html(_result(train, [], lengths=[3, 5, 100]))
    assert html.count("<svg") == 1


def test_histogram_kutulari():
    step = report._bin_step(list(range(100)))
    bins = report._hist(list(range(100)) + [10_000], step)
    assert len(bins) == report.N_BINS
    assert sum(bins) == 101
    assert bins[-1] >= 1  # aşırı uzun örnek son kutuda
