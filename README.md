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
| format | Bozuk JSON, eksik alan, boş veya sadece boşluk cevap, `<nooutput>` / `N/A` gibi yer tutucu cevap, sohbette rol sırası hatası | error | evet |
| format | `<noinput>` / `None` / `N/A` gibi yer tutucu girdi | warning | hayır |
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

Raporda özet kartları, her kontrol için en fazla 20 örnek (prompt ve cevabın ilk 200 karakteri), uzunluk histogramı ve train/eval uzunluk dağılımlarının karşılaştırması bulunur. Taranan her veri setinin raporu `results/<veri_seti>/index.html` altında.

## Popüler veri setlerinde bulgular

`scripts/run_public.py` 16 veri setini Hugging Face'ten indirir, %5'ini sabit seed (42) ile eval olarak ayırır ve tunelint'i `--model Qwen/Qwen2.5-0.5B` ve varsayılan eşiklerle çalıştırır. SlimOrca ve ShareGPT'den sabit seed'le 50 bin örneklik rastgele alt küme alındı. Süreler tek bir Windows makinesinde, GPU kullanmadan ölçüldü; indirme süresini içermez, tokenizer'ın yüklenmesini içerir. `format` sütunu error ve warning toplamıdır; "Çıkarılan" yalnızca error bulgularıdır.

| Veri seti | Train | Eval | format | length | duplicate | near_duplicate | leakage | conflict | Çıkarılan | Süre |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alpaca | 49402 | 2600 | 457 | 0 | 0 | 1 | 0 (%0.0) | 0 | 62 (%0.1) | 34 sn |
| alpaca-cleaned | 49172 | 2588 | 17 | 0 | 3 | 0 | 2 (%0.1) | 9 | 3 (%0.0) | 49 sn |
| alpaca-gpt4 | 49402 | 2600 | 396 | 0 | 0 | 1 | 0 (%0.0) | 0 | 1 (%0.0) | 48 sn |
| dolly | 14260 | 751 | 1 | 33 | 16 | 10 | 1 (%0.1) | 120 | 57 (%0.4) | 16 sn |
| open-platypus | 23680 | 1246 | 0 | 15 | 0 | 18 | 3 (%0.2) | 67 | 33 (%0.1) | 34 sn |
| wizardlm-evol-70k | 66500 | 3500 | 1 | 227 | 59 | 0 | 4 (%0.1) | 1 | 287 (%0.4) | 122 sn |
| no-robots | 9025 | 475 | 15 | 17 | 0 | 0 | 0 (%0.0) | 5 | 32 (%0.4) | 15 sn |
| oasst-guanaco | 9354 | 492 | 2356 | 25 | 0 | 0 | 1 (%0.2) | 7 | 2375 (%25.4) | 16 sn |
| finetome-100k | 95000 | 5000 | 0 | 1840 | 413 | 408 | 85 (%1.7) | 2889 | 2659 (%2.8) | 413 sn |
| slimorca | 47500 | 2500 | 0 | 377 | 0 | 33 | 2 (%0.1) | 285 | 409 (%0.9) | 116 sn |
| sharegpt-vicuna | 47500 | 2500 | 17929 | 12394 | 4730 | 166 | 435 (%17.4) | 314 | 25093 (%52.8) | 296 sn |
| tr-alpaca-tflai | 49318 | 2596 | 7 | 0 | 1 | 2 | 0 (%0.0) | 8 | 3 (%0.0) | 36 sn |
| tr-instructions-merve | 48985 | 2578 | 0 | 0 | 0 | 1 | 0 (%0.0) | 14 | 1 (%0.0) | 36 sn |
| tr-dolly-atasoglu | 14263 | 751 | 0 | 105 | 17 | 7 | 0 (%0.0) | 135 | 128 (%0.9) | 17 sn |
| tr-alpaca-gpt4-malhajar | 49402 | 2600 | 0 | 0 | 0 | 1 | 0 (%0.0) | 4 | 1 (%0.0) | 51 sn |
| tr-alpaca-brew | 43064 | 2267 | 5 | 32 | 3 | 0 | 0 (%0.0) | 126 | 35 (%0.1) | 49 sn |

Öne çıkanlar:

- **oasst-guanaco (timdettmers/openassistant-guanaco):** Train kısmındaki 9354 sohbetin 2356'sı cevapsız bir kullanıcı mesajıyla bitiyor. Ham veri setinin tamamında bu oran 9846'da 2470. Metin `### Human: ... ### Assistant: ...` biçiminde olduğu için bu örneklerle eğitilen model, cevaptan sonra yeni bir `### Human:` satırı üretmeyi de görür.
- **ShareGPT (ShareGPT_V3_unfiltered_cleaned_split.json, 50 bin alt küme):** 17.438 sohbet assistant mesajıyla başlıyor. Bu dosyada uzun sohbetler parçalara bölündüğü için devam parçaları asistanla başlıyor. Bunun dışında 290 boş sohbet, 4730 birebir tekrar ve `chatgpt`, `bing`, `bard` gibi standart dışı roller var. Rastgele ayrımda eval'in %17,4'ü train'de de bulunuyor; bunun büyük kısmı birebir tekrarlardan.
- **FineTome-100k:** 413 birebir ve 408 yakın tekrar var. Eval'in %1,7'si train'de de var. 2889 çelişki grubunun 2599'unda soru birebir aynı; set farklı kaynakları birleştirdiği için aynı soruya farklı cevaplar içeriyor.
- **Alpaca:** 26 boş cevap ve `<nooutput>` gibi 35 yer tutucu cevap var. 396 örneğin girdisi `<noinput>` gibi bir yer tutucu. Aynı talimat ve girdileri kullanan alpaca-gpt4'te bu 396 yer tutucu girdi de olduğu gibi duruyor.
- **Türkçe setler:** Taranan beş Türkçe sette bu kontrollerin bulduğu sorun oranı düşük (en yüksek: tr-dolly-atasoglu, %0,9 çıkarılan). Çevirinin getirdiği hataları (yanlış çeviri, karışık dil) bu kontroller ölçmüyor.

Çelişki grupları elle incelenmedi; bir kısmı hata değil, aynı soruya verilmiş farklı ama geçerli cevaplar olabilir. Bu yüzden çelişkiler yalnızca uyarı olarak raporlanır.

### tunelint neyi kaçırıyor: Alpaca ve alpaca-cleaned

`scripts/compare_cleaned.py`, orijinal Alpaca'yı topluluğun temizlediği `yahma/alpaca-cleaned` ile karşılaştırır. alpaca-cleaned'daki cevapların %96'sı `vicgalle/alpaca-gpt4` ile birebir aynı, yani cevapların çoğu GPT-4 cevaplarıyla değiştirilmiş. Bu yüzden satır satır karşılaştırma yerine, her sorun deseninin iki sürümde kaç kez geçtiği sayıldı:

| Desen | Orijinal | Temizlenmiş | tunelint orijinalde işaretledi |
|---|---:|---:|---:|
| boş cevap | 28 | 0 | 28 |
| cevap yer tutucu (`<nooutput>`, `N/A`, `None`) | 60 | 0 | 38 |
| girdi yer tutucu (`<noinput>`, `N/A`, `None`) | 413 | 20 | 411 |
| görsel veya bağlantı ister (image, photo, url, http) | 452 | 166 | 1 |
| cevap çok kısa (3 kelimeden az) | 3694 | 1058 | 82 |
| cevap yarıda kesilmiş gibi (uzun ve noktalamasız bitiyor) | 1271 | 821 | 10 |

Yer tutucu kontrolü bu karşılaştırmadan sonra eklendi. Cevaptaki "None" bilerek sayılmıyor ("Hangileri asal?" sorusuna geçerli bir cevap olabilir); kalan 22 örnek bunlar. Görsel isteyen görevler, yarıda kesilmiş cevaplar ve kısa ama yanlış cevaplar için güvenilir bir kural yazılmadı; tunelint bunları yakalamıyor.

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
