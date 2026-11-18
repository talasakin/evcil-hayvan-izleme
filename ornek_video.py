"""Test setindeki fotoğraflardan örnek bir kedi/köpek videosu üretir (slayt gösterisi gibi).

Evde hayvan olmadığı için paneli ve ihlal kaydını uçtan uca denemek / sunumda göstermek için.
Her fotoğraf FOTO_SURE saniye ekranda kalır; arada hayvansız ev fotoğrafları da var (alarm çalmamalı).

Kullanım:  python ornek_video.py   ->  videolar/ornek_kedi_kopek.mp4
Gerçek bir video (ör. telefonla çekilmiş ya da internetten indirilmiş) panelden de yüklenebilir.
"""
import os
import random
from pathlib import Path

import cv2
import numpy as np

TEST = Path("veri/coco_kedikopek/test")
CIKTI = Path("videolar/ornek_kedi_kopek.mp4")
W, H, FPS = 640, 480, 15
FOTO_SURE = 3  # saniye
HAYVANLI, HAYVANSIZ = 14, 4


def sigdir(img):
    """Oranı bozmadan 640x480'e sığdırır, kenarları siyah doldurur."""
    h, w = img.shape[:2]
    o = min(W / w, H / h)
    kucuk = cv2.resize(img, (int(w * o), int(h * o)))
    tuval = np.zeros((H, W, 3), np.uint8)
    y, x = (H - kucuk.shape[0]) // 2, (W - kucuk.shape[1]) // 2
    tuval[y:y + kucuk.shape[0], x:x + kucuk.shape[1]] = kucuk
    return tuval


def main():
    etiketler = sorted((TEST / "labels").glob("*.txt"))
    if not etiketler:
        print("Önce veri setini hazırla: python coco_hazirla.py")
        return
    dolu = [p for p in etiketler if p.read_text().strip()]
    bos = [p for p in etiketler if not p.read_text().strip()]
    rnd = random.Random(7)
    secim = rnd.sample(dolu, HAYVANLI) + rnd.sample(bos, HAYVANSIZ)
    rnd.shuffle(secim)

    os.makedirs(CIKTI.parent, exist_ok=True)
    yazici = cv2.VideoWriter(str(CIKTI), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for p in secim:
        kare = sigdir(cv2.imread(str(TEST / "images" / f"{p.stem}.jpg")))
        for _ in range(FPS * FOTO_SURE):
            yazici.write(kare)
    yazici.release()
    print(f"Video hazır: {CIKTI}  ({len(secim)} fotoğraf, {len(secim) * FOTO_SURE} sn)")


if __name__ == "__main__":
    main()
