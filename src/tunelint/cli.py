"""tunelint komut satırı arayüzü."""

from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="Fine-tune verisini eğitimden önce tarar.")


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
) -> None:
    """Veriyi tara ve rapor üret."""
    typer.echo("Kontroller henüz yazılmadı.")
