# tunelint

Fine-tune verisini eğitimden önce tarayan, sorunları raporlayan ve temiz bir veri dosyası çıkaran komut satırı aracı.

Alpaca'da örneklerin %{DUP_PCT}'i tekrar, değerlendirme setinin %{LEAK_PCT}'i eğitim setinde de var; {SONUC}

## Kurulum

```bash
pip install tunelint
```

PyPI sürümü yayınlanana kadar:

```bash
pip install git+https://github.com/beyzanurulu/tunelint.git
```

Python 3.10 veya üstü gerekir. Uzunluk kontrolü için yalnızca modelin tokenizer'ı indirilir, model ağırlıkları indirilmez. PyTorch gerekmez.

## Kullanım

```bash
tunelint check train.jsonl --eval eval.jsonl --model Qwen/Qwen2.5-0.5B --out rapor/
```

Girdi dosyalarına yazılmaz. Çıktılar `--out` klasörüne yazılır:

| Dosya | İçerik |
|---|---|
| `train.clean.jsonl` | error bulgusu olmayan train örnekleri, orijinal formatlarında |
| `eval.clean.jsonl` | train'e sızmamış eval örnekleri (`--eval` verildiyse) |
| `findings.json` | bütün bulgular ve çıkarılan her örneğin sebebi |
| `index.html` | tek dosyalık rapor, dış bağlantı yok |

İki format desteklenir. Aynı dosyada ikisi birlikte de bulunabilir:

```jsonl
{"instruction": "...", "input": "...", "output": "..."}
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

### Örnek çıktı

`examples/` klasöründeki, bilerek sorunlu hazırlanmış küçük dosyalarla:

```
tunelint examples/train.jsonl (20 satır)  eval: examples/eval.jsonl (20 örnek)
  format          6 error               0.0 sn
  length          temiz                 2.5 sn
  duplicate       1 error               0.0 sn
  near_duplicate  1 error               0.0 sn
  leakage         2 error               0.0 sn  Değerlendirme setinin %10.0'i eğitimde de var
  conflict        1 warning             0.0 sn
Çıkarılan 7 · Kalan 13 → rapor/train.clean.jsonl
Eval'den çıkarılan 2 → rapor/eval.clean.jsonl
rapor/index.html
rapor/findings.json
```

### Parametreler

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `--eval` | yok | Değerlendirme dosyası; verilmezse leakage atlanır |
| `--model` | yok | Tokenizer'ı kullanılacak model; verilmezse length atlanır |
| `--out` | `rapor` | Çıktı klasörü |
| `--max-tokens` | 2048 | Bu sayının üstü error |
| `--min-tokens` | 5 | Bu sayının altı warning |
| `--near-dup-threshold` | 0.85 | Yakın tekrar için Jaccard benzerlik eşiği |
| `--conflict-threshold` | 0.5 | Bu benzerliğin altındaki cevaplar "farklı" sayılır |

## Kontroller

| Kontrol | Ne arar | Seviye | Temiz veriden çıkarır mı |
|---|---|---|---|
| format | Bozuk JSON, eksik alan, boş veya sadece boşluk cevap, sohbette rol sırası hatası | error | evet |
| length | Tokenizer ile prompt+cevap token sayısı `--max-tokens` üstünde / `--min-tokens` altında | error / warning | yalnızca error |
| duplicate | Normalize edilmiş (küçük harf, boşluklar sadeleşmiş) prompt+cevap metni birebir aynı; ilk örnek kalır | error | evet |
| near_duplicate | Kelime 5-gram MinHash LSH ile yakın tekrar; ilk örnek kalır | error | evet |
| leakage | Eval örneğinin train'de birebir veya yakın karşılığı | error | eval'den çıkarır, train'e dokunmaz |
| conflict | Aynı veya benzer soruya belirgin farklı cevaplar | warning | hayır |

Yakın tekrar için iki koşul birlikte aranır: prompt+cevap benzerliği eşiğin üstünde olmalı, cevaplar da belirgin farklı olmamalı. İkinci koşul olmadan, aynı uzun paragraf üzerine farklı sorular soran örnekler (Dolly'de sık görülür) tekrar sayılıp siliniyordu.

Çelişki kontrolü örnek silmez, çünkü bazı soruların gerçekten birden fazla doğru cevabı vardır.

## Rapor

<!-- Ekran görüntüsü eklenince aşağıdaki satırın yorumunu kaldır: -->
<!-- ![HTML rapor](docs/rapor.png) -->

Raporda özet kartları, her kontrol için en fazla 20 örnek (prompt ve cevabın ilk 200 karakteri), uzunluk histogramı ve train/eval uzunluk dağılımlarının karşılaştırması bulunur. Alpaca ve Dolly raporları: [results/alpaca/index.html](results/alpaca/index.html), [results/dolly/index.html](results/dolly/index.html).

## Alpaca ve Dolly bulguları

`scripts/run_public.py` iki veri setini Hugging Face'ten indirir, %5'ini sabit seed (42) ile eval olarak ayırır ve tunelint'i `--model Qwen/Qwen2.5-0.5B` ve varsayılan eşiklerle çalıştırır. Süreler tek bir Windows makinesinde, GPU kullanmadan ölçüldü; veri setinin indirilmesini içermez, tokenizer'ın yüklenmesini içerir.

| Veri seti | Train | Eval | format | length | duplicate | near_duplicate | leakage | conflict | Çıkarılan | Süre |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tatsu-lab/alpaca | 49402 | 2600 | 26 | 0 | 0 | 1 | 0 (%0.0) | 0 | 27 (%0.1) | 63 sn |
| databricks/databricks-dolly-15k | 14260 | 751 | 0 | 33 | 16 | 10 | 1 (%0.1) | 120 | 57 (%0.4) | 35 sn |

- **Alpaca:** 26 örneğin cevabı boş. Birebir tekrar yok. Bir yakın tekrar çifti var (iki farklı talimatla aynı çarpım tablosu). Sabit seed'li rastgele ayrımda eval'e sızan örnek çıkmadı.
- **Dolly:** 16 birebir ve 10 yakın tekrar var. 31 örnek 2048 token sınırını aşıyor, 2 örnek 5 tokendan kısa. 120 çelişki grubunun 114'ünde soru birebir aynı (örneğin "What is the stock market?" sorusuna içeriği farklı iki cevap). Bu gruplar elle incelenmedi; bir kısmı hata değil, aynı soruya verilmiş farklı ama geçerli cevaplar olabilir. Bu yüzden çelişkiler yalnızca uyarı olarak raporlanır.

Ayrıntılar `results/<veri_seti>/findings.json` dosyalarında.

## Sınırlamalar

- Yakın tekrar kelime 5-gram'larıyla ölçülür. Anlamca aynı ama farklı kelimelerle yazılmış örnekleri (parafraz) yakalamaz.
- 5 kelimeden kısa metinler tek bir shingle olur; bu yüzden çok kısa metinlerde yakın tekrar fiilen birebir eşleşmeye döner.
- Çelişki kontrolü yalnızca kelime örtüşmesine bakar. Aynı anlamı farklı kelimelerle anlatan iki cevabı çelişki sayabilir, kelimeleri benzer ama anlamı zıt iki cevabı kaçırabilir.
- Normalizasyon küçük harf ve boşlukla sınırlıdır; noktalama ve Unicode farkları ayrı metin sayılır.
- Sohbet formatında token sayısı mesaj içerikleriyle hesaplanır; modelin sohbet şablonunun eklediği özel token'lar sayılmaz.
- Görüntü verisi, sınıflandırma etiket hataları ve içerik kalitesi (yanlış bilgi, zararlı içerik) kapsam dışıdır.

## Katkı

```bash
git clone https://github.com/beyzanurulu/tunelint.git
cd tunelint
pip install -e ".[dev]"
pytest
ruff check .
```

- Her kontrol `src/tunelint/checks/` altında ayrı bir modüldür ve aynı imzaya sahiptir: `run(train, eval, config) -> list[Finding]`.
- Yeni bir kontrol için en az bir test yazın; testler `examples/` içindeki küçük dosyaları kullanır.
- Girdi dosyası asla değiştirilmez; çıkarılan her örneğin sebebi `findings.json`'da görünmelidir.
- Büyük veri setlerinde (50 bin+ örnek) O(n²) karşılaştırmadan kaçının.
- Yeni bağımlılık eklemeden önce bir issue açın.

## Lisans

MIT
