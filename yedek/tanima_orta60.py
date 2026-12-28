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
TANIMA_MODELI = "yolo11n.pt"
_model, _kilit = None, threading.Lock()


def tanima_modeli():
    global _model
    with _kilit:
        if _model is None:
            _model = YOLO(TANIMA_MODELI)
    return _model
KAYIT = KLASOR / "kayit.json"
BILINMEYEN = "Bilinmeyen"
TUR_TR = {"cat": "Kedi", "dog": "Köpek"}

AGIRLIK_DERIN = 0.5
ESIK = 0.0


def kirp(img, xyxy, pay=0.05):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = map(int, xyxy)
    dx, dy = int((x2 - x1) * pay), int((y2 - y1) * pay)
    return img[max(0, y1 - dy):min(h, y2 + dy), max(0, x1 - dx):min(w, x2 + dx)]


ORTA_ORAN = 0.6


def orta(kesit, oran=ORTA_ORAN):
    h, w = kesit.shape[:2]
    dy, dx = int(h * (1 - oran) / 2), int(w * (1 - oran) / 2)
    return kesit[dy:h - dy, dx:w - dx]


def renk_ozelligi(kesit):
    hsv = cv2.cvtColor(kesit, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    hist = np.sqrt(hist / (hist.sum() + 1e-9))
    return hist / (np.linalg.norm(hist) + 1e-9)


def derin_ozellik(model, kesit):
    with _kilit:
        v = model.embed(kesit, verbose=False)[0].cpu().numpy().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def parmak_izi(model, kesit, agirlik=AGIRLIK_DERIN):
    o = orta(kesit)
    return np.concatenate([np.sqrt(agirlik) * derin_ozellik(model, o),
                           np.sqrt(1 - agirlik) * renk_ozelligi(o)])


def kayitlari_oku():
    if not KAYIT.exists():
        return {}
    return json.loads(KAYIT.read_text(encoding="utf-8"))


def _kaydet(kayit):
    KLASOR.mkdir(exist_ok=True)
    KAYIT.write_text(json.dumps(kayit, ensure_ascii=False, indent=2), encoding="utf-8")


def en_buyuk_hayvan(model, img, siniflar, conf=0.4):
    with _kilit:
        r = model.predict(img, classes=siniflar, conf=conf, verbose=False)[0]
    if not len(r.boxes):
        return None
    alanlar = (r.boxes.xyxy[:, 2] - r.boxes.xyxy[:, 0]) * (r.boxes.xyxy[:, 3] - r.boxes.xyxy[:, 1])
    i = int(alanlar.argmax())
    return r.boxes.xyxy[i].tolist(), model.names[int(r.boxes.cls[i])]


def hayvan_ekle(model, siniflar, ad, tur, goruntuler):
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
    if not KLASOR.exists():
        return 0
    return max([os.path.getmtime(KLASOR)] + [os.path.getmtime(p) for p in KLASOR.iterdir()])


class Taniyici:
    def __init__(self, model=None):
        self.model = model or tanima_modeli()
        self._zaman = None
        self.izler = {}

    def _guncelle(self):
        z = _degisiklik_zamani()
        if z == self._zaman:
            return
        self._zaman = z
        self.izler = {}
        for ad in kayitlari_oku():
            vektorler = [parmak_izi(self.model, cv2.imread(str(p))) for p in foto_listesi(ad)]
            if vektorler:
                self.izler[ad] = np.stack(vektorler)

    def tani(self, kesit, tur=None):
        self._guncelle()
        kayit = kayitlari_oku()
        adaylar = {ad: v for ad, v in self.izler.items() if tur is None or kayit.get(ad, {}).get("tur") == tur}
        if not adaylar or kesit is None or kesit.size == 0:
            return BILINMEYEN, 0.0
        iz = parmak_izi(self.model, kesit)
        puan = {ad: float(np.sort(v @ iz)[-2:].mean()) for ad, v in adaylar.items()}
        ad = max(puan, key=puan.get)
        return (ad if puan[ad] >= ESIK else BILINMEYEN), puan[ad]
