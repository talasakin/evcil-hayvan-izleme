"""Hayvan tanımanın doğruluğunu ölçer (Commons'tan inen bilinen hayvanlarla).

1. veri/hayvanlar/<ad>/ fotoğraflarında YOLO ile hayvanı bulur, kırpar
   (birden fazla aynı tür hayvan olan fotoğraflar atlanır: hangisinin kim olduğu belirsiz)
2. Her hayvanın KAYIT_SAYISI fotoğrafı "kayıt", kalanı "test" olur (rastgele, TEKRAR kez)
3. Parmak izinin renk/YOLO ağırlığını dener, en iyisini seçer
4. "Bilinmeyen" eşiğini ölçer: bir hayvan kayıtlı değilken yanlışlıkla başkası sanılıyor mu?
Sonuç: sonuclar/tanima_testi.md  (+ seçilen değerleri tanima.py'ye yazman için ekrana basar)
"""
import random
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from tanima import kirp, parcalar  # panelin kullandığı yolun aynısı (segmentasyon + yedek)

KAYNAK = Path("veri/hayvanlar")
KIRPIK = Path("veri/hayvanlar_kirpik")
KAYIT_SAYISI, TEKRAR = 5, 20
AGIRLIKLAR = [0.0, 0.25, 0.5, 0.75, 1.0]


def kirpilmislari_hazirla(model):
    veriler = {}  # ad -> (tur, [(derin, renk)])
    for klasor in sorted(p for p in KAYNAK.iterdir() if p.is_dir()):
        tur = (klasor / "kaynaklar.txt").read_text(encoding="utf-8").splitlines()[0].split("\t")[1]
        sinif = [k for k, v in model.names.items() if v == tur]
        (KIRPIK / klasor.name).mkdir(parents=True, exist_ok=True)
        ozellikler = []
        for foto in sorted(klasor.glob("*.jpg")):
            img = cv2.imread(str(foto))
            if img is None:
                continue
            r = model.predict(img, classes=sinif, conf=0.5, verbose=False)[0]
            if len(r.boxes) != 1:  # hayvan yok ya da birden fazla -> belirsiz, atla
                continue
            kesit = kirp(img, r.boxes.xyxy[0].tolist())
            if min(kesit.shape[:2]) < 40:  # çok küçük, tanınmaz
                continue
            cv2.imwrite(str(KIRPIK / klasor.name / foto.name), kesit)
            ozellikler.append(parcalar(model, kesit, tur))
        veriler[klasor.name] = (tur, ozellikler)
        print(f"  {klasor.name:11} ({tur}): {len(ozellikler)} kullanılabilir fotoğraf")
    return veriler


def birlestir(d, r, w):
    return np.concatenate([np.sqrt(w) * d, np.sqrt(1 - w) * r])


def puanla(galeri, iz):
    return {ad: float(np.sort(v @ iz)[-2:].mean()) for ad, v in galeri.items()}


def deney(veriler, w, rnd):
    """Bir rastgele bölme: doğruluk + doğru eşleşme puanları + 'kayıtsız hayvan' puanları."""
    galeri, testler = {}, []
    for ad, (tur, oz) in veriler.items():
        idx = list(range(len(oz)))
        rnd.shuffle(idx)
        galeri[ad] = (tur, np.stack([birlestir(*oz[i], w) for i in idx[:KAYIT_SAYISI]]))
        testler += [(ad, tur, birlestir(*oz[i], w)) for i in idx[KAYIT_SAYISI:]]
    dogru, dogru_puan, yabanci_puan = 0, [], []
    for ad, tur, iz in testler:
        ayni_tur = {a: v for a, (t, v) in galeri.items() if t == tur}
        p = puanla(ayni_tur, iz)
        tahmin = max(p, key=p.get)
        dogru += tahmin == ad
        if tahmin == ad:
            dogru_puan.append(p[ad])
        # Bu hayvan hiç kayıtlı olmasaydı: en yüksek puan (yanlışlıkla başkası sanılma riski)
        digerleri = {a: v for a, v in p.items() if a != ad}
        if digerleri:
            yabanci_puan.append(max(digerleri.values()))
    return dogru / len(testler), dogru_puan, yabanci_puan, len(testler)


def main():
    model = YOLO("yolo11n.pt")
    print("Fotoğraflar kırpılıyor...")
    veriler = {a: v for a, v in kirpilmislari_hazirla(model).items() if len(v[1]) > KAYIT_SAYISI}
    print(f"Teste giren hayvanlar: {list(veriler)}")

    satirlar, en_iyi = [], None
    for w in AGIRLIKLAR:
        rnd = random.Random(0)
        sonuc = [deney(veriler, w, rnd) for _ in range(TEKRAR)]
        dogruluk = np.mean([s[0] for s in sonuc])
        satirlar.append((w, dogruluk, sonuc[0][3]))
        if en_iyi is None or dogruluk > en_iyi[1]:
            en_iyi = (w, dogruluk, sonuc)
        print(f"  YOLO payı {w:.2f} (renk {1 - w:.2f}): doğruluk %{dogruluk * 100:.1f}")

    w, dogruluk, sonuc = en_iyi
    dp = np.concatenate([s[1] for s in sonuc])
    yp = np.concatenate([s[2] for s in sonuc])
    # Eşik: doğru eşleşmelerin %95'ini kabul edecek değer (evde kayıtsız hayvan nadir,
    # kayıtlı hayvanı boşuna "Bilinmeyen" yapmamak daha önemli)
    esik = float(np.percentile(dp, 5))
    red = float((yp < esik).mean())

    rapor = ["# Hayvan tanıma testi", "",
             f"Kayıt: hayvan başına {KAYIT_SAYISI} fotoğraf, kalanlar test. {TEKRAR} farklı rastgele bölmenin ortalaması.",
             "Sadece aynı türdeki (kedi/köpek) kayıtlar arasında seçim yapılır.", "",
             "| Hayvan | Tür | Kullanılabilir fotoğraf |", "|---|---|---|"]
    rapor += [f"| {a} | {t} | {len(o)} |" for a, (t, o) in veriler.items()]
    rapor += ["", "| YOLO özelliği payı | Renk payı | Doğruluk |", "|---|---|---|"]
    rapor += [f"| {x:.2f} | {1 - x:.2f} | %{d * 100:.1f} |" for x, d, _ in satirlar]
    rapor += ["", f"**Seçilen:** YOLO payı {w:.2f}, doğruluk %{dogruluk * 100:.1f}", "",
              f"**Bilinmeyen eşiği:** {esik:.3f} (doğru eşleşmelerin %95'i bunun üstünde). "
              f"Kayıtlı olmayan bir hayvan bu eşikle %{red * 100:.0f} oranında doğru şekilde 'Bilinmeyen' sayılıyor."]
    Path("sonuclar").mkdir(exist_ok=True)
    Path("sonuclar/tanima_testi.md").write_text("\n".join(rapor), encoding="utf-8")
    print("\n".join(rapor[-3:]))
    print(f"\ntanima.py için: AGIRLIK_DERIN = {w}, ESIK = {esik:.3f}")


if __name__ == "__main__":
    main()
