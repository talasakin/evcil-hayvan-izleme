"""Hayvan tanıma: "bu kedi hangisi?"

Fikir: Kayıtlı her hayvanın birkaç fotoğrafından bir "parmak izi" (sayı vektörü) çıkarılır.
Yeni görülen hayvanın parmak izi bunlarla karşılaştırılır, en çok benzeyen seçilir.
Parmak izi iki parçadan oluşur:
  - YOLO'nun "görme" katmanlarının çıktısı (şekil/desen/doku; model.embed ile, ek eğitim yok)
  - Renk dağılımı (HSV histogramı; tüy rengi)
Arka plan (halı, koltuk) karıştırmasın diye önce YOLO segmentasyon modeliyle hayvanın tam şekli
bulunur, sadece onun pikselleri kullanılır. Şekil bulunamazsa kutunun orta %60'ına bakılır.
Test (sonuclar/tanima_testi.md): tüm kutu %76, orta %60 %87, segmentasyon %91 doğruluk.
Hiçbir kayıtlı hayvana yeterince benzemiyorsa "Bilinmeyen" döner.
Eski (segmentasyonsuz) sürüm: yedek/tanima_orta60.py

Kayıtlar:  hayvanlar/<ad>/*.jpg   (sadece hayvanın kırpılmış görüntüleri)
           hayvanlar/kayit.json   {"Pamuk": {"tur": "cat"}, ...}
"""
import json
import os
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

KLASOR = Path("hayvanlar")
TANIMA_MODELI = "yolo11n.pt"   # panelde hangi tespit modeli seçilirse seçilsin parmak izi hep bununla
SEG_MODELI = "yolo11n-seg.pt"  # hayvanın tam şeklini (maskesini) bulmak için
_modeller, _kilit = {}, threading.Lock()  # panel ve izleme aynı anda kullanmasın diye kilit


def _yukle(yol):
    with _kilit:
        if yol not in _modeller:
            _modeller[yol] = YOLO(yol)
    return _modeller[yol]


def tanima_modeli():
    return _yukle(TANIMA_MODELI)


KAYIT = KLASOR / "kayit.json"
BILINMEYEN = "Bilinmeyen"
TUR_TR = {"cat": "Kedi", "dog": "Köpek"}

# tanima_test.py ile seçilen değerler (bkz. sonuclar/tanima_testi.md)
AGIRLIK_DERIN = 0.25  # parmak izinde YOLO özelliklerinin payı (kalanı renk); testte en iyisi
ESIK = 0.636          # bu benzerliğin altındaysa "Bilinmeyen" (doğru eşleşmelerin %95'i üstünde)


# ---------- Parmak izi ----------
def kirp(img, xyxy, pay=0.05):
    """Kutuyu biraz genişleterek keser (kenardaki kulak/kuyruk kesilmesin)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = map(int, xyxy)
    dx, dy = int((x2 - x1) * pay), int((y2 - y1) * pay)
    return img[max(0, y1 - dy):min(h, y2 + dy), max(0, x1 - dx):min(w, x2 + dx)]


ORTA_ORAN = 0.6  # kutunun orta %60'ı: kenarlardaki arka plan (halı, koltuk) rengi karıştırmasın


def orta(kesit, oran=ORTA_ORAN):
    """Kutunun ortasını alır. Test: tüm kutu %76 -> orta %60 %86 doğruluk (tanima_test.py)."""
    h, w = kesit.shape[:2]
    dy, dx = int(h * (1 - oran) / 2), int(w * (1 - oran) / 2)
    return kesit[dy:h - dy, dx:w - dx]


def renk_ozelligi(kesit, maske=None):
    """Tüy rengi: HSV histogramı (16 ton x 4 doygunluk x 4 parlaklık), parlaklığa az duyarlı.
    maske verilirse sadece hayvanın pikselleri sayılır."""
    hsv = cv2.cvtColor(kesit, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], maske, [16, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    hist = np.sqrt(hist / (hist.sum() + 1e-9))  # karekök: baskın rengin her şeyi ezmesini önler
    return hist / (np.linalg.norm(hist) + 1e-9)


def derin_ozellik(model, kesit):
    with _kilit:
        v = model.embed(kesit, verbose=False)[0].cpu().numpy().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def hayvan_maskesi(kesit, tur=None):
    """Kesitteki en büyük kedi/köpeğin şekli (0/255 maske, kesitle aynı boyutta) veya None."""
    try:
        seg = _yukle(SEG_MODELI)
    except Exception:  # model dosyası yoksa / inemiyorsa orta %60 yöntemi kullanılır
        return None
    siniflar = [i for i, n in seg.names.items() if n in ((tur,) if tur else ("cat", "dog"))]
    with _kilit:
        r = seg.predict(kesit, classes=siniflar, conf=0.25, retina_masks=True, verbose=False)[0]
    if r.masks is None or not len(r.masks):
        return None
    maskeler = r.masks.data.cpu().numpy() > 0.5
    en_buyuk = maskeler[int(maskeler.reshape(len(maskeler), -1).sum(1).argmax())]
    if en_buyuk.sum() < 0.05 * en_buyuk.size:  # kutunun %5'inden küçükse güvenilmez
        return None
    return en_buyuk.astype(np.uint8) * 255


def parcalar(model, kesit, tur=None):
    """(YOLO özelliği, renk özelliği). Önce segmentasyon, olmazsa orta %60."""
    maske = hayvan_maskesi(kesit, tur)
    if maske is not None:
        gri = kesit.copy()
        gri[maske == 0] = 128  # arka planı düz gri yap
        return derin_ozellik(model, gri), renk_ozelligi(kesit, maske)
    o = orta(kesit)
    return derin_ozellik(model, o), renk_ozelligi(o)


def birlestir(derin, renk, agirlik=AGIRLIK_DERIN):
    """İki parçayı ağırlıklarıyla birleştirir; iki parmak izinin çarpımı = benzerlik (-1..1)."""
    return np.concatenate([np.sqrt(agirlik) * derin, np.sqrt(1 - agirlik) * renk])


def parmak_izi(model, kesit, tur=None, agirlik=AGIRLIK_DERIN):
    return birlestir(*parcalar(model, kesit, tur), agirlik)


# ---------- Kayıtlar ----------
def kayitlari_oku():
    if not KAYIT.exists():
        return {}
    return json.loads(KAYIT.read_text(encoding="utf-8"))


def _kaydet(kayit):
    KLASOR.mkdir(exist_ok=True)
    KAYIT.write_text(json.dumps(kayit, ensure_ascii=False, indent=2), encoding="utf-8")


def en_buyuk_hayvan(model, img, siniflar, conf=0.4):
    """Görüntüdeki en büyük kedi/köpek kutusu (xyxy, sınıf adı) veya None."""
    with _kilit:
        r = model.predict(img, classes=siniflar, conf=conf, verbose=False)[0]
    if not len(r.boxes):
        return None
    alanlar = (r.boxes.xyxy[:, 2] - r.boxes.xyxy[:, 0]) * (r.boxes.xyxy[:, 3] - r.boxes.xyxy[:, 1])
    i = int(alanlar.argmax())
    return r.boxes.xyxy[i].tolist(), model.names[int(r.boxes.cls[i])]


def hayvan_ekle(model, siniflar, ad, tur, goruntuler):
    """Fotoğraflardan hayvanı bulup kırpar ve kaydeder. Dönen: kaydedilen fotoğraf sayısı."""
    klasor = KLASOR / ad
    klasor.mkdir(parents=True, exist_ok=True)
    adet = 0
    for img in goruntuler:
        bulunan = en_buyuk_hayvan(model, img, siniflar)
        if bulunan is None:
            continue
        kesit = kirp(img, bulunan[0])
        cv2.imwrite(str(klasor / f"{int(time.time() * 1000)}_{adet}.jpg"), kesit)
        adet += 1
    if adet:
        kayit = kayitlari_oku()
        kayit[ad] = {"tur": tur}
        _kaydet(kayit)
    return adet


def hayvan_sil(ad):
    kayit = kayitlari_oku()
    kayit.pop(ad, None)
    _kaydet(kayit)
    shutil.rmtree(KLASOR / ad, ignore_errors=True)


def foto_listesi(ad):
    return sorted((KLASOR / ad).glob("*.jpg"))


def _degisiklik_zamani():
    """Kayıtlar değişti mi? (kayit.json + klasörler)"""
    if not KLASOR.exists():
        return 0
    return max([os.path.getmtime(KLASOR)] + [os.path.getmtime(p) for p in KLASOR.iterdir()])


# ---------- Tanıyıcı ----------
class Taniyici:
    """Kayıtlı hayvanların parmak izlerini bellekte tutar; kayıtlar değişince yeniden hesaplar."""

    def __init__(self, model=None):
        self.model = model or tanima_modeli()
        self._zaman = None
        self.izler = {}  # ad -> (n, boyut) dizisi

    def _guncelle(self):
        z = _degisiklik_zamani()
        if z == self._zaman:
            return
        self._zaman = z
        self.izler = {}
        for ad, bilgi in kayitlari_oku().items():
            vektorler = [parmak_izi(self.model, cv2.imread(str(p)), bilgi.get("tur")) for p in foto_listesi(ad)]
            if vektorler:
                self.izler[ad] = np.stack(vektorler)

    def tani(self, kesit, tur=None):
        """Dönen: (ad, benzerlik). Tür biliniyorsa (kedi/köpek) sadece o türdeki kayıtlara bakar."""
        self._guncelle()
        kayit = kayitlari_oku()
        adaylar = {ad: v for ad, v in self.izler.items() if tur is None or kayit.get(ad, {}).get("tur") == tur}
        if not adaylar or kesit is None or kesit.size == 0:
            return BILINMEYEN, 0.0
        iz = parmak_izi(self.model, kesit, tur)
        # Her hayvan için en benzer 2 fotoğrafının ortalaması (tek şanslı fotoğrafa bağlı kalmasın)
        puan = {ad: float(np.sort(v @ iz)[-2:].mean()) for ad, v in adaylar.items()}
        ad = max(puan, key=puan.get)
        return (ad if puan[ad] >= ESIK else BILINMEYEN), puan[ad]
