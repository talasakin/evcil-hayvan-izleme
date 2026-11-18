"""Transfer öğrenme deneyleri: aynı veri setinde üç farklı eğitim.

  donuk    : COCO ağırlıklarıyla başla, backbone (ilk 10 katman) dondurulmuş
  tam      : COCO ağırlıklarıyla başla, tüm katmanlar eğitilir (tam fine-tune)
  sifirdan : rastgele ağırlıklarla başla (transfer öğrenme yok)

(4. satır olan "hazır model" eğitim gerektirmez, karsilastir.py içinde ölçülür.)

Kullanım:
  python egit.py                      -> üç deneyi sırayla çalıştırır
  python egit.py --deney donuk        -> sadece birini
  python egit.py --epochs 50 --batch 16

Sonuçlar: deneyler/<deney_adi>/weights/best.pt
"""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

DENEYLER = {
    # ad: (başlangıç modeli, dondurulacak katman sayısı)
    "donuk": ("yolo11n.pt", 10),       # YOLO11n'de 0-9 arası katmanlar backbone
    "tam": ("yolo11n.pt", None),
    "sifirdan": ("yolo11n.yaml", None),  # .yaml = sadece mimari, ağırlık yok
}


def egit(ad, data, epochs, batch, imgsz, proje):
    model_dosyasi, freeze = DENEYLER[ad]
    print(f"\n===== Deney: {ad}  (model={model_dosyasi}, freeze={freeze}) =====")
    model = YOLO(model_dosyasi)
    model.train(
        data=data,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        freeze=freeze,
        pretrained=(ad != "sifirdan"),
        device=0 if torch.cuda.is_available() else "cpu",
        workers=2,           # Windows'ta düşük tutmak daha sorunsuz
        patience=20,         # 20 epoch iyileşme olmazsa erken dur
        seed=0,              # deneyler tekrarlanabilir olsun
        project=str(Path(proje).resolve()),  # tam yol: yoksa Ultralytics başına runs/detect ekliyor
        name=ad,
        exist_ok=True,
        plots=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--deney", choices=list(DENEYLER) + ["hepsi"], default="hepsi")
    p.add_argument("--data", default="veri/roboflow/data.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=16)  # 4 GB VRAM'de hata verirse 8 yap
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--proje", default="deneyler")
    a = p.parse_args()

    adlar = list(DENEYLER) if a.deney == "hepsi" else [a.deney]
    for ad in adlar:
        egit(ad, a.data, a.epochs, a.batch, a.imgsz, a.proje)
    print("\nBitti. Şimdi karşılaştırma için:  python karsilastir.py")


if __name__ == "__main__":  # Windows'ta eğitim için bu satır şart
    main()
