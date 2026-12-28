import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

DENEYLER = {
    "donuk": ("yolo11n.pt", 10),
    "tam": ("yolo11n.pt", None),
    "sifirdan": ("yolo11n.yaml", None),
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
        workers=2,
        patience=20,
        seed=0,
        project=str(Path(proje).resolve()),
        name=ad,
        exist_ok=True,
        plots=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--deney", choices=list(DENEYLER) + ["hepsi"], default="hepsi")
    p.add_argument("--data", default="veri/roboflow/data.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--proje", default="deneyler")
    a = p.parse_args()

    adlar = list(DENEYLER) if a.deney == "hepsi" else [a.deney]
    for ad in adlar:
        egit(ad, a.data, a.epochs, a.batch, a.imgsz, a.proje)
    print("\nBitti. Şimdi karşılaştırma için:  python karsilastir.py")


if __name__ == "__main__":
    main()
