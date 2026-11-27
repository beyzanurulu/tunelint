"""tunelint komut satırı arayüzü."""

import time
from pathlib import Path

import typer

from . import clean, report
from .checks import conflict, duplicate, leakage, length, near_duplicate
from .checks import format as format_check
from .loader import load_jsonl
from .models import Config, Finding, RunResult

app = typer.Typer(add_completion=False, help="Fine-tune verisini eğitimden önce tarar.")

# length ayrıca çalıştırılır (tokenizer bir kez yüklenir)
CHECKS = [format_check, duplicate, near_duplicate, leakage, conflict]


def _word_counts(examples) -> list[int]:
    return [len(length.example_text(ex).split()) for ex in examples]


def run_checks(train_path: str | Path, eval_path: str | Path | None, config: Config) -> RunResult:
    """Dosyaları okur ve bütün kontrolleri sırayla çalıştırır."""
    train, findings = load_jsonl(train_path)
    train_lines = len(train) + len(findings)
    eval_ = None
    if eval_path:
        eval_, eval_load = load_jsonl(eval_path)
        # eval satırları train'den çıkarılmasın diye id'siz uyarı olarak eklenir
        findings += [Finding(f.check, "warning", [], f"Eval satır {f.example_ids[0]}: {f.message}")
                     for f in eval_load]

    seconds: dict[str, float] = {}
    skipped: dict[str, str] = {}

    start = time.perf_counter()
    tokenizer, reason = length.get_tokenizer(config)
    if tokenizer is None:
        skipped[length.CHECK] = reason
        findings.append(Finding(length.CHECK, "warning", [], reason))
        train_lengths, eval_lengths, unit = _word_counts(train), None, "kelime"
        if eval_:
            eval_lengths = _word_counts(eval_)
    else:
        findings += length.run(train, eval_, config, tokenizer=tokenizer)
        train_lengths, unit = length.count_tokens(train, tokenizer), "token"
        eval_lengths = length.count_tokens(eval_, tokenizer) if eval_ else None
    seconds[length.CHECK] = time.perf_counter() - start

    for check in CHECKS:
        if check is leakage and eval_ is None:
            skipped[check.CHECK] = "--eval verilmedi"
            continue
        start = time.perf_counter()
        findings += check.run(train, eval_, config)
        seconds[check.CHECK] = time.perf_counter() - start

    return RunResult(
        train_path=str(train_path), eval_path=str(eval_path) if eval_path else None,
        train=train, eval=eval_, findings=findings, train_lines=train_lines,
        seconds=seconds, skipped=skipped, train_lengths=train_lengths,
        eval_lengths=eval_lengths, length_unit=unit,
    )


@app.callback()
def main() -> None:
    """Fine-tune verisini eğitimden önce tarar, sorunları raporlar, temiz veri çıkarır."""


@app.command()
def check(
    train: Path = typer.Argument(..., exists=True, dir_okay=False, help="Eğitim JSONL dosyası"),
    eval: Path | None = typer.Option(None, "--eval", exists=True, dir_okay=False,
                                     help="Değerlendirme JSONL dosyası"),
    model: str | None = typer.Option(None, "--model", help="Tokenizer için model adı"),
    out: Path = typer.Option(Path("rapor"), "--out", help="Çıktı klasörü"),
    max_tokens: int = typer.Option(2048, "--max-tokens", help="Bu sayının üstü error"),
    min_tokens: int = typer.Option(5, "--min-tokens", help="Bu sayının altı warning"),
    near_dup_threshold: float = typer.Option(0.85, "--near-dup-threshold",
                                             help="Yakın tekrar için MinHash benzerlik eşiği"),
    conflict_threshold: float = typer.Option(0.5, "--conflict-threshold",
                                             help="Bu benzerliğin altındaki cevaplar çelişki"),
) -> None:
    """Veriyi tara, terminal özeti ve temiz veri dosyalarını üret."""
    config = Config(model=model, max_tokens=max_tokens, min_tokens=min_tokens,
                    near_dup_threshold=near_dup_threshold,
                    conflict_threshold=conflict_threshold)
    result = run_checks(train, eval, config)
    try:
        paths = clean.write_outputs(result, out)
        paths["html"] = report.write_html(result, out)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from e
    report.print_summary(result, paths)
