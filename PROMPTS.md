# tunelint promptları

Sırayla kullan. Her adımdan sonra testleri çalıştır ve commit at; sonraki adıma ancak o zaman geç.
`CLAUDE.md` repo kökünde olsun, asistan projeyi oradan tanır.

---

## Hafta 1

### 0. İskelet

```
CLAUDE.md'yi oku. Bu yapıya göre projenin iskeletini kur: pyproject.toml (src düzeni, typer ile `tunelint` komutu, dev bağımlılıkları pytest ve ruff), src/tunelint altındaki boş modüller, tests/ klasörü ve examples/ içinde 20'şer satırlık train.jsonl ve eval.jsonl. Örnek dosyalara bilerek birkaç sorun koy: boş cevap, birebir tekrar, yakın tekrar, eval'de de bulunan bir örnek, aynı soruya farklı cevap. `tunelint --help` çalışsın. Henüz kontrol yazma.
```

### 1. Veri yükleme ve format kontrolü

```
loader.py ve models.py'yi yaz. Loader talimat (instruction/input/output) ve sohbet (messages) formatlarını okuyup ortak bir Example yapısına çevirsin: id (satır numarası), prompt metni, cevap metni, ham kayıt. Bozuk JSON satırını atlamasın, Finding olarak raporlasın. Sonra checks/format.py: eksik alan, boş veya sadece boşluk olan cevap, sohbette rol sırası hatası (assistant ile başlama, art arda iki aynı rol, assistant ile bitmeme). Her durum için test yaz.
```

### 2. Uzunluk kontrolü

```
checks/length.py'yi yaz. --model parametresiyle verilen modelin tokenizer'ını transformers AutoTokenizer ile yükle (yalnızca tokenizer). Her örneğin toplam token sayısını hesapla. --max-tokens (varsayılan 2048) üstündekiler error, --min-tokens (varsayılan 5) altındakiler warning. Tokenizer yüklenemezse kontrolü atla ve uyarı ver, programı durdurma. Hızlı olsun: toplu (batch) tokenizasyon kullan.
```

### 3. Birebir tekrar

```
checks/duplicate.py'yi yaz. Metni normalize et (küçük harf, baştaki ve sondaki boşluk, art arda boşlukları teke indir) ve prompt+cevap için hash hesapla. Aynı hash'e sahip grupları bul; her gruptaki ilk örnek kalsın, diğerleri "duplicate" olarak raporlansın. Ayrıca yalnızca prompt'u aynı olanları ayrı say (bunlar conflict kontrolünde kullanılacak, şimdilik sadece say).
```

---

## Hafta 2

### 4. Yakın tekrar

```
checks/near_duplicate.py'yi datasketch MinHash ve MinHashLSH ile yaz. Kelime 5-gram shingle kullan, num_perm=128, varsayılan benzerlik eşiği 0.85 (--near-dup-threshold ile değişsin). Birebir tekrar olarak işaretlenmiş örnekleri tekrar sayma. Grupları birleştirirken basit bir union-find kullan. 50 bin örnekte birkaç dakikada bitmeli; examples/ dışında Alpaca'nın ilk 5 bin satırıyla süreyi ölçen küçük bir script de ekle.
```

### 5. Sızıntı

```
checks/leakage.py'yi yaz. --eval verildiyse, eval örneklerinin train'de birebir (hash) veya yakın (aynı MinHash LSH, eval örnekleri sorgu olarak) karşılığını bul. Sızan eval örneklerini ve train'deki eşlerini raporla. Özet satırı: "Değerlendirme setinin %X'i eğitimde de var". Temiz çıktıda sızan örnekleri train'den değil, ayrı bir eval.clean.jsonl dosyasından çıkar. near_duplicate ile ortak kodu tekrar yazma, paylaş.
```

### 6. Çelişki

```
checks/conflict.py'yi yaz. Prompt'u birebir aynı veya yakın tekrar olan örnekleri grupla. Grup içinde cevaplar birbirinden belirgin farklıysa (cevaplar arası MinHash benzerliği 0.5'in altındaysa) "conflict" warning'i ver. Bu kontrol örnek silmesin, yalnızca raporlasın; çünkü bazı sorular gerçekten birden fazla doğru cevaba sahip olabilir.
```

### 7. Temiz veri ve terminal özeti

```
clean.py ve report.py'nin terminal kısmını yaz. clean.py: error seviyesindeki bulgulara göre örnekleri çıkar, kalanları orijinal formatıyla train.clean.jsonl'e yaz. Hangi örneğin neden çıkarıldığını findings.json'a kaydet. Terminal özeti rich ile, her kontrol için tek satır, CLAUDE.md'deki örnek çıktıya benzer olsun. cli.py'deki `check` komutunu tüm kontrolleri sırayla çalıştıracak şekilde bağla. Uçtan uca bir test ekle: examples/ üzerinde çalışınca beklenen sayıda bulgu çıkıyor mu?
```

---

## Hafta 3

### 8. HTML rapor

```
report.py'ye Jinja2 ile tek dosyalık bir HTML rapor ekle (CSS içine gömülü, dış bağlantı yok). Bölümler: özet kartları (toplam örnek, çıkarılan, kalan), her kontrol için bulgu sayısı ve en fazla 20 örnek (prompt ve cevabın ilk 200 karakteri), uzunluk dağılımı için basit bir histogram (inline SVG, kütüphane yok), train ve eval uzunluk dağılımlarının karşılaştırması. Sade ve okunaklı olsun.
```

### 9. Gerçek veri setlerinde çalıştırma

```
scripts/run_public.py yaz: Hugging Face datasets ile tatsu-lab/alpaca ve databricks/databricks-dolly-15k veri setlerini indirip JSONL'e çevirsin, her birinin %5'ini rastgele (sabit seed ile) eval olarak ayırsın ve tunelint'i çalıştırsın. Sonuçları results/<veri_seti>/ altına yazsın ve her veri seti için tek satırlık bir özet tablosu (markdown) üretsin.
```

---

## Hafta 4

### 10. Kanıt deneyi

```
experiments/train_compare.ipynb adında Kaggle veya Colab'da (tek T4 GPU) çalışacak bir notebook yaz. Qwen/Qwen2.5-0.5B modelini peft ile LoRA kullanarak iki kez eğitsin: bir kez ham Alpaca train verisiyle, bir kez train.clean.jsonl ile. Eğitim ayarları iki çalışmada aynı olsun (seed, epoch, öğrenme oranı). Değerlendirme: sızıntıdan arındırılmış eval setinde eval loss, ayrıca ham eval setinde eval loss (sızıntının skoru ne kadar şişirdiğini göstermek için). Eğitim süresini de kaydet. Sonunda tek bir karşılaştırma tablosu yazdırsın. Kodu sade tut, gereksiz yapılandırma ekleme.
```

### 11. README

```
README.md yaz. En üstte tek cümlelik açıklama ve results/ ile deneyden gelen gerçek sayılarla tek bir sonuç cümlesi (sayıları ben vereceğim, yer tutucu bırak: {DUP_PCT}, {LEAK_PCT}, {SONUC}). Sonra: kurulum, tek komutluk kullanım, örnek terminal çıktısı, kontrollerin kısa tablosu, HTML rapordan bir ekran görüntüsü için yer, Alpaca ve Dolly bulguları, sınırlamalar, katkı rehberi. Abartılı dil kullanma; ölçmediğimiz hiçbir şeyi iddia etme.
```

### 12. PyPI yayını

```
Paketi PyPI'a yüklemeye hazırla: pyproject.toml'da sürüm 0.1.0, açıklama, lisans (MIT), proje bağlantıları. GitHub Actions ile iki iş akışı ekle: her push'ta ruff ve pytest; v* etiketiyle trusted publishing kullanarak PyPI'a yükleme. Önce TestPyPI'a yüklemek için adımları da yaz.
```

---

## Her zaman işe yarayanlar

**Gözden geçirme**
```
Son değişiklikleri CLAUDE.md'deki kurallara göre gözden geçir: gereksiz karmaşıklık, test edilmemiş durum, büyük veride yavaşlık, girdi dosyasını değiştiren bir yer var mı? Bulduklarını listele, düzeltmeden önce bana sor.
```

**Hata ayıklama**
```
Şu komut şu hatayı veriyor: <komut ve hata>. Önce sebebi bul ve açıkla, sonra en küçük düzeltmeyi yap ve bu durumu yakalayan bir test ekle.
```

**Yavaşlık**
```
tunelint 50 bin örnekte çok yavaş. Hangi kontrolün ne kadar sürdüğünü ölç, en yavaş olanı hızlandır. Sonucu değiştirmediğini testlerle göster.
```
