"""COCO 2017'den kedi/köpek veri seti hazırlar (YOLO formatında, Roboflow dışa aktarımıyla aynı düzen).

Kaynaklar:
  Etiketler  : Ultralytics'in YOLO formatına çevirdiği COCO etiketleri (coco2017labels.zip, ~46 MB)
  Fotoğraflar: images.cocodataset.org (sadece seçilen ~2.000 fotoğraf indirilir)

Bölümler:
  train : COCO train2017'den kedi/köpekli fotoğraflar + hayvansız ev fotoğrafları (koltuk/yatak/masa/sandalye)
  valid : COCO train2017'den (train ile çakışmayan) aynı karışım
  test  : COCO val2017'den. Hazır COCO modeli val2017 ile EĞİTİLMEDİ, bu yüzden karşılaştırma adil olur.
Hayvansız fotoğraflar etiketsizdir; yanlış alarm oranı bunlarla ölçülür.

Sınıflar: 0 = cat, 1 = dog
Kullanım: python coco_hazirla.py        (yarıda kalırsa tekrar çalıştır, inmiş olanları atlar)
Lisans: COCO etiketleri CC BY 4.0; fotoğraflar Flickr kullanım koşullarına tabidir (akademik kullanım uygundur).
"""
import os
import random
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ETIKET_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
FOTO_URL = "http://images.cocodataset.org/{bolum}/{ad}.jpg"
KAYNAK = Path("veri/coco_kaynak")
HEDEF = Path("veri/coco_kedikopek")

COCO_KEDI, COCO_KOPEK = 15, 16
EV_ESYASI = {56, 57, 59, 60}  # sandalye, koltuk, yatak, yemek masası -> hayvansız ev fotoğrafı adayları
ADET = {  # (hayvanlı, hayvansız)
    "train": (1300, 130),
    "valid": (300, 30),
    "test": (None, 100),  # None = val2017'deki tüm kedi/köpekli fotoğraflar
}


def indir(url, yol, deneme=3):
    for i in range(deneme):
        try:
            r = requests.get(url, timeout=30, stream=True)
            r.raise_for_status()
            gecici = yol.with_suffix(yol.suffix + ".part")
            with open(gecici, "wb") as f:
                for parca in r.iter_content(1 << 16):
                    f.write(parca)
            gecici.replace(yol)  # yarım dosya kalmasın
            return True
        except Exception as e:
            if i == deneme - 1:
                print(f"  indirilemedi: {url} ({e})")
            time.sleep(2)
    return False


def etiketleri_tara(zf, bolum):
    """Her fotoğraf için: kedi/köpek satırları (yeni sınıf numarasıyla) ve ev eşyası var mı."""
    onek = f"coco/labels/{bolum}/"
    hayvanli, hayvansiz = {}, []
    for ad in zf.namelist():
        if not (ad.startswith(onek) and ad.endswith(".txt")):
            continue
        satirlar = zf.read(ad).decode().split("\n")
        siniflar = {int(s.split()[0]) for s in satirlar if s.strip()}
        foto = Path(ad).stem
        if siniflar & {COCO_KEDI, COCO_KOPEK}:
            yeni = [f"{0 if int(s.split()[0]) == COCO_KEDI else 1} {' '.join(s.split()[1:5])}"
                    for s in satirlar if s.strip() and int(s.split()[0]) in (COCO_KEDI, COCO_KOPEK)]
            hayvanli[foto] = yeni
        elif siniflar & EV_ESYASI:
            hayvansiz.append(foto)
    return hayvanli, sorted(hayvansiz)


def main():
    KAYNAK.mkdir(parents=True, exist_ok=True)
    zip_yol = KAYNAK / "coco2017labels.zip"
    if not zip_yol.exists():
        print("Etiketler indiriliyor (~46 MB)...")
        if not indir(ETIKET_URL, zip_yol):
            return

    print("Etiketler taranıyor (1-2 dakika sürebilir)...")
    with zipfile.ZipFile(zip_yol) as zf:
        tr_hayvan, tr_bos = etiketleri_tara(zf, "train2017")
        va_hayvan, va_bos = etiketleri_tara(zf, "val2017")
    print(f"  train2017: {len(tr_hayvan)} kedi/köpekli, {len(tr_bos)} hayvansız ev fotoğrafı")
    print(f"  val2017  : {len(va_hayvan)} kedi/köpekli, {len(va_bos)} hayvansız ev fotoğrafı")

    rnd = random.Random(0)  # her çalıştırmada aynı seçim
    tr_liste = sorted(tr_hayvan)
    rnd.shuffle(tr_liste)
    rnd.shuffle(tr_bos)
    rnd.shuffle(va_bos)
    n_tr, n_va = ADET["train"][0], ADET["valid"][0]
    secim = {
        "train": [(f, tr_hayvan[f], "train2017") for f in tr_liste[:n_tr]]
                 + [(f, [], "train2017") for f in tr_bos[:ADET["train"][1]]],
        "valid": [(f, tr_hayvan[f], "train2017") for f in tr_liste[n_tr:n_tr + n_va]]
                 + [(f, [], "train2017") for f in tr_bos[ADET["train"][1]:ADET["train"][1] + ADET["valid"][1]]],
        "test": [(f, s, "val2017") for f, s in sorted(va_hayvan.items())]
                + [(f, [], "val2017") for f in va_bos[:ADET["test"][1]]],
    }

    isler = []
    for bolum, liste in secim.items():
        (HEDEF / bolum / "images").mkdir(parents=True, exist_ok=True)
        (HEDEF / bolum / "labels").mkdir(parents=True, exist_ok=True)
        for foto, satirlar, kaynak in liste:
            (HEDEF / bolum / "labels" / f"{foto}.txt").write_text("\n".join(satirlar))
            hedef = HEDEF / bolum / "images" / f"{foto}.jpg"
            if not hedef.exists():
                isler.append((FOTO_URL.format(bolum=kaynak, ad=foto), hedef))
        kedi = sum(any(s.startswith("0 ") for s in x[1]) for x in liste)
        kopek = sum(any(s.startswith("1 ") for s in x[1]) for x in liste)
        bos = sum(not x[1] for x in liste)
        print(f"  {bolum:5}: {len(liste)} fotoğraf (kedili {kedi}, köpekli {kopek}, hayvansız {bos})")

    print(f"{len(isler)} fotoğraf indirilecek...")
    basarisiz = 0
    with ThreadPoolExecutor(8) as havuz:
        gorevler = [havuz.submit(indir, url, yol) for url, yol in isler]
        for i, g in enumerate(as_completed(gorevler), 1):
            basarisiz += not g.result()
            if i % 200 == 0 or i == len(gorevler):
                print(f"  {i}/{len(gorevler)}")

    yaml = HEDEF / "data.yaml"
    yaml.write_text(
        f"path: {HEDEF.resolve().as_posix()}\n"
        "train: train/images\nval: valid/images\ntest: test/images\n"
        "nc: 2\nnames: ['cat', 'dog']\n", encoding="utf-8")
    print(f"\nBitti. Veri seti: {yaml}" + (f"  ({basarisiz} fotoğraf inemedi, tekrar çalıştır)" if basarisiz else ""))


if __name__ == "__main__":
    main()
