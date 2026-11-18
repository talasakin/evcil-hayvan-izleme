"""Dört modeli aynı test setinde karşılaştırır ve tablo üretir.

  1. Hazır model (COCO)      : yolo11n.pt, hiç eğitim yok
  2. Backbone dondurulmuş    : deneyler/donuk/weights/best.pt
  3. Tam fine-tune           : deneyler/tam/weights/best.pt
  4. Sıfırdan eğitim         : deneyler/sifirdan/weights/best.pt

Ölçütler:
  mAP50, mAP50-95 : tespit doğruluğu (yüksek = iyi)
  FPS             : saniyede işlenen kare (ön işleme + model + son işleme)
  Yanlış alarm    : hayvan OLMAYAN test karelerinin kaçında alarm eşiğini geçen tespit çıktı (düşük = iyi)
  Hatalı tespit   : eşiği geçen tespitlerin kaçı gerçek bir hayvana denk gelmedi (düşük = iyi)

Hepsi tek bir kodla ölçülür, böylece hazır model de eğitilenlerle adil şekilde kıyaslanır.

Kullanım:  python karsilastir.py
Çıktı:     sonuclar/karsilastirma.csv ve sonuclar/karsilastirma.md
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.metrics import ap_per_class, box_iou

ALARM_CONF = 0.4  # app.py'deki güven eşiğiyle aynı
IOUV = np.linspace(0.5, 0.95, 10)  # mAP50-95 için IoU eşikleri
COCO_KEDI, COCO_KOPEK = 15, 16


def veri_setini_oku(data_yaml):
    """data.yaml'dan sınıf adlarını ve test görüntü klasörünü bulur (yolları Ultralytics çözer)."""
    d = check_det_dataset(data_yaml)
    klasor = Path(d.get("test") or d["val"])
    if not klasor.exists():
        raise FileNotFoundError(f"Test klasörü bulunamadı: {klasor}")
    return d["names"], klasor


def etiketleri_oku(goruntu_yolu, w, h):
    """YOLO etiket dosyasını (sınıf cx cy w h, 0-1 arası) piksel xyxy kutulara çevirir."""
    etiket = Path(str(goruntu_yolu).replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")).with_suffix(".txt")
    if not etiket.exists():
        return np.zeros(0, int), np.zeros((0, 4))
    satirlar = [s.split() for s in etiket.read_text().strip().splitlines() if s.strip()]
    if not satirlar:
        return np.zeros(0, int), np.zeros((0, 4))
    a = np.array([[float(x) for x in s[:5]] for s in satirlar])
    cx, cy, bw, bh = a[:, 1] * w, a[:, 2] * h, a[:, 3] * w, a[:, 4] * h
    kutular = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    return a[:, 0].astype(int), kutular


def eslestir(tahmin_sinif, gt_sinif, iou):
    """Her tahmin, her IoU eşiğinde doğru mu? (Ultralytics'in kullandığı yöntemle aynı)"""
    dogru = np.zeros((len(tahmin_sinif), len(IOUV)), bool)
    iou = iou * (gt_sinif[:, None] == tahmin_sinif[None, :])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T  # (gt, tahmin) çiftleri
        if len(m):
            if len(m) > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            dogru[m[:, 1], i] = True
    return dogru


def sinif_eslemesi(names):
    """Hazır COCO modelinin kedi/köpek sınıflarını veri setinin sınıf numaralarına çevirir."""
    def bul(*kelimeler):
        for i, ad in names.items():
            if any(k in str(ad).lower() for k in kelimeler):
                return i
        return None

    eslem = {}
    kedi, kopek = bul("cat", "kedi"), bul("dog", "kopek", "köpek")
    if kedi is not None:
        eslem[COCO_KEDI] = kedi
    if kopek is not None:
        eslem[COCO_KOPEK] = kopek
    if not eslem:
        raise ValueError(f"Veri setinde kedi/köpek sınıfı bulunamadı: {names}")
    return eslem


def degerlendir(model_yolu, goruntuler, names, coco_mu, device):
    model = YOLO(model_yolu)
    eslem = sinif_eslemesi(names) if coco_mu else None
    siniflar = list(eslem) if coco_mu else None

    # Isınma (ilk tahminler yavaş olur, FPS'i bozmasın)
    ilk = cv2.imread(str(goruntuler[0]))
    for _ in range(5):
        model.predict(ilk, device=device, verbose=False)

    istatistik = []  # (dogru, guven, tahmin_sinif, gt_sinif)
    sureler = []
    bos_kare = bos_alarm = 0
    alarm_toplam = alarm_hatali = 0

    for yol in goruntuler:
        img = cv2.imread(str(yol))
        h, w = img.shape[:2]
        gt_sinif, gt_kutu = etiketleri_oku(yol, w, h)

        r = model.predict(img, conf=0.001, classes=siniflar, device=device, verbose=False)[0]
        sureler.append(sum(r.speed.values()))  # ms
        kutu = r.boxes.xyxy.cpu().numpy()
        guven = r.boxes.conf.cpu().numpy()
        sinif = r.boxes.cls.cpu().numpy().astype(int)
        if coco_mu:
            sinif = np.array([eslem[c] for c in sinif], int)

        if len(kutu) and len(gt_sinif):
            iou = box_iou(torch.tensor(gt_kutu, dtype=torch.float32),
                          torch.tensor(kutu, dtype=torch.float32)).numpy()
            dogru = eslestir(sinif, gt_sinif, iou)
        else:
            dogru = np.zeros((len(kutu), len(IOUV)), bool)
        istatistik.append((dogru, guven, sinif, gt_sinif))

        alarm = guven >= ALARM_CONF
        alarm_toplam += int(alarm.sum())
        alarm_hatali += int((alarm & ~dogru[:, 0]).sum())
        if len(gt_sinif) == 0:
            bos_kare += 1
            bos_alarm += int(alarm.any())

    dogru, guven, sinif, gt = [np.concatenate(x, 0) for x in zip(*istatistik)]
    if len(gt) and len(sinif):
        ap = ap_per_class(dogru, guven, sinif, gt)[5]
        map50, map5095 = float(ap[:, 0].mean()), float(ap.mean())
    else:
        map50 = map5095 = 0.0

    return {
        "mAP50": round(map50, 3),
        "mAP50-95": round(map5095, 3),
        "FPS": round(float(1000 / np.mean(sureler)), 1),
        "Yanlış alarm (boş kare)": f"{bos_alarm}/{bos_kare} (%{100 * bos_alarm / bos_kare:.0f})" if bos_kare else "boş kare yok",
        "Hatalı tespit oranı": f"%{100 * alarm_hatali / alarm_toplam:.0f}" if alarm_toplam else "-",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="veri/roboflow/data.yaml")
    p.add_argument("--deneyler", default="deneyler")
    p.add_argument("--cikti", default="sonuclar")
    a = p.parse_args()

    names, klasor = veri_setini_oku(a.data)
    goruntuler = sorted(f for f in klasor.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    print(f"Test seti: {klasor}  ({len(goruntuler)} görüntü)  sınıflar: {names}")
    device = 0 if torch.cuda.is_available() else "cpu"

    modeller = [
        ("Hazır model (COCO)", "yolo11n.pt", True),
        ("Backbone dondurulmuş", f"{a.deneyler}/donuk/weights/best.pt", False),
        ("Tam fine-tune", f"{a.deneyler}/tam/weights/best.pt", False),
        ("Sıfırdan eğitim", f"{a.deneyler}/sifirdan/weights/best.pt", False),
        # Roboflow'da veri artırımı yapılmış setle eğitilen model (varsa)
        ("Roboflow artırımlı + dondurulmuş", "deneyler_roboflow/donuk/weights/best.pt", False),
    ]
    satirlar = []
    for ad, yol, coco_mu in modeller:
        if not os.path.exists(yol):
            print(f"- {ad}: {yol} yok, atlandı (önce egit.py çalıştır)")
            continue
        print(f"- {ad} ölçülüyor...")
        satirlar.append({"Model": ad, **degerlendir(yol, goruntuler, names, coco_mu, device)})

    tablo = pd.DataFrame(satirlar)
    os.makedirs(a.cikti, exist_ok=True)
    tablo.to_csv(f"{a.cikti}/karsilastirma.csv", index=False, encoding="utf-8-sig")  # Excel Türkçe karakter için
    with open(f"{a.cikti}/karsilastirma.md", "w", encoding="utf-8") as f:
        try:
            f.write(tablo.to_markdown(index=False))  # 'tabulate' paketi gerekir
        except ImportError:
            f.write(tablo.to_string(index=False))
    print("\n" + tablo.to_string(index=False))
    print(f"\nKaydedildi: {a.cikti}/karsilastirma.csv ve .md")


if __name__ == "__main__":
    main()
