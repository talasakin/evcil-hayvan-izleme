# 🐾 Evcil Hayvan İzleme ve Yasak Bölge İhlal Tespiti

**Akın Tan Talas** — Bitirme Projesi

Ev kamerasında kedi ve köpekleri YOLO ile gerçek zamanlı tespit eden, hayvan yasak bir bölgeye (mutfak tezgahı, koltuk, bebek yatağı vb.) girdiğinde fotoğraf çekip kaydeden, telefona bildirim gönderen ve **hangi hayvanın** ihlal yaptığını tanıyan bir sistem. Tamamı bilgisayarda çalışır. Telegram bildirimi isteğe bağlıdır; kapalıyken sistem internetsiz çalışır.

## Özellikler

- **Gerçek zamanlı tespit:** YOLO11n ile kedi/köpek tespiti, RTX 3050'de ~37 FPS
- **Yasak bölgeler:** Panelde görüntüye tıklayarak çizilir; birden fazla bölge ve saat kuralı tanımlanabilir (ör. sadece 22:00–08:00 arası)
- **Erken uyarı:** Hayvan kutusunun belirli bir kısmı (varsayılan %30) bölgeye girince ya da ayakları bölgedeyken ihlal sayılır
- **Yanlış alarm önleme:** Art arda kare kontrolü ve kayıtlar arası bekleme süresi
- **Hayvan tanıma:** Kayıtlı hayvanlardan hangisinin ihlal yaptığını bulur (segmentasyon + YOLO özellikleri + renk; testte %89,7 doğruluk)
- **Kayıt:** İhlal anının fotoğrafı ve zaman damgası SQLite veritabanına yazılır
- **Streamlit paneli:** Canlı görüntü, bölge çizimi, hayvan kaydı, ihlal geçmişi ve istatistikler (günlük grafik, gün/saat ısı haritası, en çok ihlal yapan hayvan)
- **Telegram:** İhlalde telefona fotoğraflı bildirim; panelden açılıp kapatılır, tercih hatırlanır
- **Telefondan erişim:** Aynı Wi-Fi'deki telefondan panel açılabilir (panelde QR kod); şifre korumalı
- **Telefon kamerası:** Telefondaki IP kamera uygulamasının yayını görüntü kaynağı olarak kullanılabilir; seçilen kaynak ve telefon adresi panel kapatılıp açılınca da hatırlanır
- **Fotoğrafla test:** Dışarıdan yüklenen fotoğraflarda, canlı izlemeyle aynı kuralla tespit + bölge kontrolü + hayvan tanıma; fotoğrafa geçici bölge çizilebilir, sonuç istenirse ihlal geçmişine kaydedilir
- **Video kaynağı:** Kamera yerine video dosyasıyla da test edilebilir; kendi videon panelden yüklenir (en fazla 1 GB, sınır `.streamlit/config.toml` içinde) ve son yüklenen video hatırlanır

## Mimari

```
Kamera / Video ─► YOLO (tespit) ─► Bölge kontrolü ─► İhlal? ─┬─► Fotoğraf + SQLite
                                                              ├─► Hayvan tanıma (hangisi?)
                                                              └─► Telegram bildirimi
                         Streamlit paneli ◄── ortak arka plan işçisi (izleyici.py)
```

Kamera, YOLO ve kayıt işlemleri tek bir arka plan işçisinde çalışır. Bu sayede panel bilgisayardan ve telefondan aynı anda açılabilir, tarayıcı kapansa bile izleme sürer.

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Proje Python 3.13 ile denendi. PyTorch satırı NVIDIA ekran kartı içindir; ekran kartı yoksa atlanır, ikinci komut CPU sürümünü kurar.

Roboflow betiği (`roboflow_islem.py`) kendi OpenCV sürümünü getirdiği için ayrı bir ortama kurulur:

```bash
python -m venv .venv_roboflow
.venv_roboflow\Scripts\pip install roboflow
```

İsteğe bağlı ayarlar için `.streamlit/secrets.toml.ornek` dosyasını `secrets.toml` adıyla kopyalayıp doldurun: panel şifresi, Telegram bot bilgileri, Roboflow anahtarı.

## Çalıştırma

```bash
streamlit run app.py
```

- **Telefondan erişim:** `baslat.bat` dosyasına çift tıklayın (veya `streamlit run app.py --server.address 0.0.0.0`).
  Kenar çubuğundaki QR kodu telefonun kamerasıyla okutun; telefon bilgisayarla aynı Wi-Fi'de olmalı.
  İlk çalıştırmada Windows güvenlik duvarı sorarsa **Özel ağlar** için izin verin. Panel şifresi
  (`secrets.toml` → `[panel] sifre`) tanımlamanız önerilir.
- **Örnek video üretmek (kamera/hayvan yoksa):** `python ornek_video.py` (önce `python coco_hazirla.py`)
- **Demo istatistik verisi:** `python demo_veri.py`, ardından `$env:IHLAL_DB="demo.db"; streamlit run app.py`

## Deneyler ve sonuçlar

| Betik | Ne yapar | Sonuç |
|---|---|---|
| `coco_hazirla.py` | COCO 2017'den kedi/köpek veri seti (2.209 fotoğraf) | `veri/coco_kedikopek/` |
| `roboflow_islem.py` | Roboflow'a yükleme, veri artırımı, indirme | `veri/roboflow/` |
| `egit.py` | Transfer öğrenme deneyleri | `deneyler*/` |
| `karsilastir.py` | Modelleri aynı test setinde karşılaştırır | `sonuclar/karsilastirma.md` |
| `yolo_hiz.py` | YOLOv8n / v10n / 11n hız ve doğruluk karşılaştırması | `sonuclar/yolo_hiz.md` |
| `tanima_test.py` | Hayvan tanıma doğruluğu | `sonuclar/tanima_testi.md` |

**Transfer öğrenme (test seti, 449 fotoğraf):**

| Model | mAP50 | mAP50-95 | Boş karede yanlış alarm |
|---|---|---|---|
| Hazır model (COCO) | **0,803** | **0,631** | **0/100** |
| Backbone dondurulmuş | 0,790 | 0,562 | 3/100 |
| Roboflow artırımlı + dondurulmuş | 0,776 | 0,564 | 3/100 |
| Tam fine-tune | 0,760 | 0,525 | 20/100 |
| Sıfırdan eğitim | 0,391 | 0,192 | 1/100 |

Transfer öğrenme, sıfırdan eğitime göre yaklaşık iki kat daha başarılı. Hazır model en iyi sonucu veriyor, çünkü COCO'nun tamamıyla eğitilmiş ve kullandığımız alt küme ona yeni bilgi katmıyor. Modeli gerçekten iyileştirmek için ev kamerası görüntüleri gerekir.

## Dosya yapısı

| Dosya | Görev |
|---|---|
| `app.py` | Streamlit paneli |
| `izleyici.py` | Kamera + YOLO + bölge + kayıt işçisi |
| `zones.py` | Yasak bölgeler (çizim, saat kuralları, örtüşme hesabı) |
| `tanima.py` | Hayvan tanıma |
| `istatistik.py` | İstatistik grafikleri |
| `db.py` | SQLite veritabanı |
| `bildirim.py` | Telegram bildirimi |
| `ayarlar.py` | Gizli ayarların okunması |

## Veri kaynakları ve lisanslar

- **COCO 2017** (etiketler CC BY 4.0, fotoğraflar Flickr koşulları); etiketlerin YOLO formatı: Ultralytics
- **Hayvan tanıma fotoğrafları:** Wikimedia Commons (her fotoğrafın lisansı `veri/hayvanlar/*/kaynaklar.txt` dosyasında)
- **Modeller:** Ultralytics YOLO (AGPL-3.0)
