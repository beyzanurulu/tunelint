# Alpaca ve alpaca-cleaned karşılaştırması

Orijinal (tatsu-lab/alpaca): 52002 örnek. Temizlenmiş (yahma/alpaca-cleaned): 51760 örnek. Temizlenmiş sürümdeki cevapların 49915 tanesi (%96) vicgalle/alpaca-gpt4 ile birebir aynı.

| Desen | Orijinal | Temizlenmiş | tunelint orijinalde işaretledi |
|---|---:|---:|---:|
| boş cevap | 28 | 0 | 28 |
| cevap yer tutucu (<nooutput>, N/A, None) | 60 | 0 | 38 |
| girdi yer tutucu (<noinput>, N/A, None) | 413 | 20 | 411 |
| görsel veya bağlantı ister (image, photo, url, http) | 452 | 166 | 1 |
| cevap çok kısa (3 kelimeden az) | 3694 | 1058 | 82 |
| cevap yarıda kesilmiş gibi (uzun ve noktalamasız bitiyor) | 1271 | 821 | 10 |
