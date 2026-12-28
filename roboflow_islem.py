import argparse
import sys
import time

from ayarlar import AyarHatasi, secrets_oku

KAYNAK = "veri/coco_kedikopek"
HEDEF = "veri/roboflow"
FORMAT = "yolov11"

ARTIRIM = {
    "augmentation": {
        "flip": {"horizontal": True, "vertical": False},
        "brightness": {"brighten": True, "darken": True, "percent": 20},
        "blur": {"pixels": 1},
        "noise": {"percent": 2},
        "image": {"versions": 3},
    },
    "preprocessing": {"auto-orient": True},
}


def ayarlar():
    try:
        r = secrets_oku().get("roboflow", {})
    except AyarHatasi as e:
        sys.exit(str(e))
    anahtar, proje = str(r.get("api_key", "")).strip(), str(r.get("proje", "evcil-hayvan")).strip()
    if not anahtar:
        sys.exit(".streamlit/secrets.toml dosyasına [roboflow] api_key yaz (şablon: secrets.toml.ornek).")
    return anahtar, proje


def baglan():
    from roboflow import Roboflow
    anahtar, proje = ayarlar()
    ws = Roboflow(api_key=anahtar).workspace()
    print(f"Çalışma alanı: {getattr(ws, 'url', '?')}  proje: {proje}")
    return ws, proje


def yukle(ws, proje):
    print(f"{KAYNAK} yükleniyor (2.209 fotoğraf, internet hızına göre 10-30 dk sürebilir)...")
    ws.upload_dataset(KAYNAK, proje, num_workers=8, project_license="CC BY 4.0",
                      project_type="object-detection", batch_name="COCO kedi-kopek", num_retries=2)
    print("Yükleme bitti.")


def versiyon(ws, proje):
    no = ws.project(proje).generate_version(ARTIRIM)
    print(f"Artırımlı sürüm oluşturuluyor: v{no} (Roboflow'da birkaç dakika sürebilir)")
    return no


def indir(ws, proje, no=None):
    p = ws.project(proje)
    if no is None:
        surumler = p.versions()
        if not surumler:
            sys.exit("Projede henüz sürüm yok. Önce: roboflow_islem.py versiyon")
        no = max(int(str(v.version).split("/")[-1]) for v in surumler)
    for deneme in range(40):
        try:
            p.version(no).download(FORMAT, location=HEDEF, overwrite=True)
            print(f"v{no} indirildi: {HEDEF}/data.yaml")
            return
        except Exception as e:
            print(f"  sürüm henüz hazır değil, bekleniyor... ({e.__class__.__name__})")
            time.sleep(15)
    sys.exit("Sürüm 10 dakikada hazır olmadı; biraz sonra 'indir' komutunu tekrar çalıştır.")


def bos_fotolari_ekle():
    import shutil
    from pathlib import Path
    adet = 0
    for bolum in ("train", "valid", "test"):
        kaynak, hedef = Path(KAYNAK) / bolum, Path(HEDEF) / bolum
        if not hedef.exists():
            continue
        for etiket in (kaynak / "labels").glob("*.txt"):
            if etiket.read_text().strip():
                continue
            foto = kaynak / "images" / f"{etiket.stem}.jpg"
            if foto.exists() and not (hedef / "images" / foto.name).exists():
                shutil.copy2(foto, hedef / "images" / foto.name)
                (hedef / "labels" / etiket.name).write_text("")
                adet += 1
    print(f"{adet} hayvansız fotoğraf geri eklendi.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("islem", choices=["yukle", "versiyon", "indir", "hepsi", "bos_ekle"])
    p.add_argument("--surum", type=int, help="indirilecek sürüm no (boşsa en sonuncusu)")
    a = p.parse_args()
    if a.islem == "bos_ekle":
        bos_fotolari_ekle()
        return
    ws, proje = baglan()
    if a.islem in ("yukle", "hepsi"):
        yukle(ws, proje)
    no = a.surum
    if a.islem in ("versiyon", "hepsi"):
        no = versiyon(ws, proje)
    if a.islem in ("indir", "hepsi"):
        indir(ws, proje, no)
        bos_fotolari_ekle()


if __name__ == "__main__":
    main()
