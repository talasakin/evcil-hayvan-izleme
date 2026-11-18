"""YOLO sürümlerini (v8n, v10n, 11n) hız ve kaynak kullanımı açısından karşılaştırır.

Ölçülenler (her model aynı görüntüyle, aynı ayarlarla):
  Parametre (M), GFLOPs   : model büyüklüğü / hesap yükü (düşük = hafif)
  GPU FPS (uçtan uca)     : ön işleme + model + son işleme, panelde gördüğün hıza en yakın değer
  GPU FPS (sadece model)  : yalnızca ağın çalışma süresi
  GPU bellek (MB)         : tahmin sırasında en yüksek GPU bellek kullanımı
  CPU FPS                 : ekran kartı olmayan bir bilgisayarda beklenen hız
  mAP50 / mAP50-95        : sadece veri seti hazırsa (veri/roboflow/data.yaml), kedi/köpek test setinde

Kullanım:  python yolo_hiz.py              (CPU ölçümü dahil)
           python yolo_hiz.py --cpu-yok    (CPU ölçümünü atla, daha hızlı)
Çıktı:     sonuclar/yolo_hiz.csv ve sonuclar/yolo_hiz.md
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params

MODELLER = {"YOLOv8n": "yolov8n.pt", "YOLOv10n": "yolov10n.pt", "YOLO11n": "yolo11n.pt"}
KEDI_KOPEK = [15, 16]  # COCO sınıfları, panelle aynı ayar


def hiz_olc(model, img, device, tekrar, isinma=10):
    """FPS ölçer. Dönen: (uçtan uca FPS, sadece model FPS)."""
    for _ in range(isinma):  # ilk çalıştırmalar yavaştır, sayılmaz
        model.predict(img, classes=KEDI_KOPEK, device=device, verbose=False)
    toplam, sadece_model = [], []
    for _ in range(tekrar):
        r = model.predict(img, classes=KEDI_KOPEK, device=device, verbose=False)[0]
        toplam.append(sum(r.speed.values()))
        sadece_model.append(r.speed["inference"])
    return 1000 / np.mean(toplam), 1000 / np.mean(sadece_model)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tekrar", type=int, default=200, help="her ölçümde kaç kare işlensin")
    p.add_argument("--cpu-yok", action="store_true", help="CPU ölçümünü atla")
    p.add_argument("--data", default="veri/roboflow/data.yaml")
    p.add_argument("--cikti", default="sonuclar")
    a = p.parse_args()

    # Herkes aynı görüntüyle ölçülsün: Ultralytics'in örnek görüntüsü (640 genişliğe ölçekli)
    img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1])))
    gpu = torch.cuda.is_available()
    if gpu:
        print("GPU:", torch.cuda.get_device_name(0))

    veri_var = os.path.exists(a.data)
    if veri_var:
        from karsilastir import degerlendir, veri_setini_oku
        names, klasor = veri_setini_oku(a.data)
        goruntuler = sorted(f for f in klasor.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    else:
        print(f"Not: {a.data} yok, doğruluk (mAP) ölçülmeyecek. Veri seti gelince tekrar çalıştır.")

    satirlar, modeller = [], {}
    for ad, dosya in MODELLER.items():
        print(f"\n--- {ad} ---")
        model = YOLO(dosya)  # dosya yoksa Ultralytics'ten otomatik indirilir
        params, gflops = get_num_params(model.model), get_flops(model.model, imgsz=640)
        s = {"Model": ad, "Parametre (M)": round(params / 1e6, 2), "GFLOPs": round(gflops, 1)}
        if gpu:
            # Bellek: sadece bu modelin eklediği kısım (öncekiler sayılmasın)
            taban = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            hiz_olc(model, img, 0, 20)
            s["GPU bellek (MB)"] = round((torch.cuda.max_memory_allocated() - taban) / 2**20)
        modeller[ad] = model
        satirlar.append(s)

    if gpu:
        # 3 tur, her turda sıra değişir; ekran kartı ısınması/sırası kimseyi kayırmasın. Ortanca alınır.
        olcum = {ad: [] for ad in modeller}
        adlar = list(modeller)
        for tur in range(3):
            sira = adlar[tur:] + adlar[:tur]
            print(f"GPU ölçüm turu {tur + 1}/3: {sira}")
            for ad in sira:
                olcum[ad].append(hiz_olc(modeller[ad], img, 0, a.tekrar))
        for s in satirlar:
            fps = np.median(olcum[s["Model"]], axis=0)
            s["GPU FPS (uçtan uca)"] = round(float(fps[0]), 1)
            s["GPU FPS (sadece model)"] = round(float(fps[1]), 1)

    for s in satirlar:
        ad = s["Model"]
        dosya = MODELLER[ad]
        if not a.cpu_yok:
            fps, _ = hiz_olc(YOLO(dosya), img, "cpu", max(20, a.tekrar // 4), isinma=3)
            s["CPU FPS"] = round(float(fps), 1)
        if veri_var:
            m = degerlendir(dosya, goruntuler, names, True, 0 if gpu else "cpu")
            s["mAP50"], s["mAP50-95"] = m["mAP50"], m["mAP50-95"]

        print(s)

    tablo = pd.DataFrame(satirlar)
    os.makedirs(a.cikti, exist_ok=True)
    tablo.to_csv(f"{a.cikti}/yolo_hiz.csv", index=False, encoding="utf-8-sig")
    with open(f"{a.cikti}/yolo_hiz.md", "w", encoding="utf-8") as f:
        try:
            f.write(tablo.to_markdown(index=False))
        except ImportError:
            f.write(tablo.to_string(index=False))
    print("\n" + tablo.to_string(index=False))
    print(f"\nKaydedildi: {a.cikti}/yolo_hiz.csv ve .md")


if __name__ == "__main__":
    main()
