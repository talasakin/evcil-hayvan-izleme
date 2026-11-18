"""Tanıma denemesi için Wikimedia Commons'tan bilinen hayvanların fotoğraflarını indirir.

Her hayvanın aynı bireye ait birden çok fotoğrafı var -> kayıt + tanıma testi yapılabilir.
Fotoğraflar serbest lisanslı (Creative Commons / kamu malı), 640 px genişliğe küçültülmüş halleri iner.
Kaynak listesi (lisans ve sayfa adresiyle) her klasörde kaynaklar.txt dosyasına yazılır.

Kullanım:  python hayvan_indir.py   ->  veri/hayvanlar/<ad>/*.jpg
"""
import time
from pathlib import Path

import requests

API = "https://commons.wikimedia.org/w/api.php"
HEDEF = Path("veri/hayvanlar")
EN_FAZLA = 30  # hayvan başına
HAYVANLAR = {  # klasör adı: (Commons kategorisi, tür)
    "Larry": ("Larry (cat)", "cat"),
    "Gladstone": ("Gladstone (cat)", "cat"),
    "Palmerston": ("Palmerston (cat)", "cat"),
    "Bo": ("Bo (dog)", "dog"),
    "Commander": ("Commander (dog)", "dog"),
}

S = requests.Session()
S.headers["User-Agent"] = "pet-monitoring-student-project/1.0 (educational use)"


def api(**params):
    for deneme in range(4):
        try:
            r = S.get(API, params={**params, "format": "json"}, timeout=30)
            return r.json()
        except Exception:
            time.sleep(3 * (deneme + 1))  # Commons yoğunsa bekle
    return {}


def dosyalar(kategori):
    r = api(action="query", list="categorymembers", cmtitle=f"Category:{kategori}",
            cmtype="file", cmlimit=500)
    return [m["title"] for m in r.get("query", {}).get("categorymembers", [])
            if m["title"].lower().endswith((".jpg", ".jpeg", ".png"))]


def kucuk_adres(baslik):
    r = api(action="query", titles=baslik, prop="imageinfo", iiprop="url|extmetadata", iiurlwidth=640)
    sayfa = next(iter(r.get("query", {}).get("pages", {}).values()), {})
    bilgi = (sayfa.get("imageinfo") or [{}])[0]
    lisans = bilgi.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "?")
    return bilgi.get("thumburl"), bilgi.get("descriptionurl"), lisans


def main():
    for ad, (kategori, tur) in HAYVANLAR.items():
        klasor = HEDEF / ad
        klasor.mkdir(parents=True, exist_ok=True)
        liste = sorted(dosyalar(kategori))[:EN_FAZLA]
        kaynaklar, inen = [], 0
        for i, baslik in enumerate(liste):
            yol = klasor / f"{i:03d}.jpg"
            adres, sayfa, lisans = kucuk_adres(baslik)
            if not adres:
                continue
            kaynaklar.append(f"{yol.name}\t{lisans}\t{sayfa}")
            if not yol.exists():
                try:
                    r = S.get(adres, timeout=30)
                    r.raise_for_status()
                    yol.write_bytes(r.content)
                    time.sleep(0.3)  # Commons'u yormamak için
                except Exception as e:
                    print(f"  inemedi: {baslik} ({e})")
                    continue
            inen += 1
        (klasor / "kaynaklar.txt").write_text(f"tur\t{tur}\n" + "\n".join(kaynaklar), encoding="utf-8")
        print(f"{ad:11} ({tur}): {inen}/{len(liste)} fotoğraf")


if __name__ == "__main__":
    main()
