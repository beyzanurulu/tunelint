# tunelint

Fine-tune verisini eğitimden önce tarayan, sorunları raporlayan ve temiz bir veri dosyası çıkaran açık kaynak Python aracı. Tek komutla çalışır.

## Kapsam (ilk sürüm)

- Girdi: JSONL talimat veya sohbet verisi. İki format desteklenir:
  - Talimat: `{"instruction": ..., "input": ..., "output": ...}` (Alpaca tarzı)
  - Sohbet: `{"messages": [{"role": "user"|"assistant"|"system", "content": ...}]}`
- İsteğe bağlı ayrı bir değerlendirme (eval) dosyası.
- Çıktı: terminal özeti, `rapor/index.html`, `rapor/train.clean.jsonl`, `rapor/findings.json`.
- Kapsam dışı: görüntü verisi, web arayüzü, sınıflandırma etiket hatası.

## Kontroller

1. format: eksik alan, boş cevap, bozuk rol sırası
2. length: modelin tokenizer'ıyla token sayısı; sınırı aşan ve çok kısa örnekler
3. duplicate: birebir tekrar (normalize edilmiş metnin hash'i)
4. near_duplicate: yakın tekrar (datasketch MinHash + LSH)
5. leakage: eval örneklerinin train'de birebir veya yakın karşılığı
6. conflict: aynı veya çok benzer soruya farklı cevaplar

## Yapı

```
src/tunelint/
  cli.py          # Typer komutları
  loader.py       # JSONL okuma, iki formatı ortak yapıya çevirme
  models.py       # Example ve Finding veri sınıfları
  checks/         # her kontrol ayrı modül, aynı arayüz
  report.py       # terminal özeti + HTML rapor (Jinja2)
  clean.py        # temiz veri dosyasını yazma
tests/
examples/         # küçük örnek veri dosyaları
```

Her kontrol aynı imzaya sahip bir fonksiyondur:
`def run(train: list[Example], eval: list[Example] | None, config: Config) -> list[Finding]`

`Finding` alanları: `check`, `severity` ("error" | "warning"), `example_ids`, `message`.

## Kurallar

- En sade çözümü seç. Gereksiz soyutlama, sınıf hiyerarşisi veya bağımlılık ekleme.
- Girdi dosyasını asla değiştirme veya silme. Temiz veriyi ayrı dosyaya yaz; çıkarılan her örneğin sebebi raporda görünsün.
- Varsayılan eşikler mantıklı olsun, ama `--` parametreleriyle değiştirilebilsin.
- Her kontrol için en az bir pytest testi yaz; testler `examples/` içindeki küçük dosyaları kullansın.
- Büyük veri setlerinde (50 bin+ örnek) birkaç dakikada bitmeli; O(n²) karşılaştırmadan kaçın.
- Bağımlılıklar: typer, datasets, datasketch, transformers (yalnızca tokenizer), jinja2, rich. Yenisini eklemeden önce sor.

## Komutlar

```bash
pip install -e ".[dev]"
pytest
tunelint check examples/train.jsonl --eval examples/eval.jsonl --model Qwen/Qwen2.5-0.5B --out rapor/
```
