"""Webcam'den eğitim için kare toplar.

Kullanım:  python veri_topla.py
  BOŞLUK : o anki kareyi kaydet
  A      : otomatik kayıt aç/kapat (her OTO_ARALIK saniyede bir kare)
  Q / Esc: çık

Kareler veri/ham/ klasörüne kaydedilir. Sonra bu klasörü Roboflow'a yükleyip etiketlersin.
Evde hayvan yoksa: telefonda/monitörde kedi-köpek videosu açıp kameraya göster.
Hayvansız boş oda kareleri de topla (yanlış alarmı azaltmak için önemli).
"""
import os
import time

import cv2

KAYIT_KLASORU = os.path.join("veri", "ham")
OTO_ARALIK = 1.0  # saniye
KAMERA_NO = 0


def open_camera(idx):
    """Birden fazla arka ucu dener, kamera ısınana kadar bekler (app.py ile aynı mantık)."""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            for _ in range(30):
                ok, _f = cap.read()
                if ok:
                    return cap
                time.sleep(0.1)
        cap.release()
    return None


def kaydet(kare):
    ad = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}.jpg"
    yol = os.path.join(KAYIT_KLASORU, ad)
    cv2.imwrite(yol, kare)
    return yol


def main():
    os.makedirs(KAYIT_KLASORU, exist_ok=True)
    cap = open_camera(KAMERA_NO)
    if cap is None:
        print("Kamera açılamadı. Başka bir program kamerayı kullanıyor olabilir.")
        return

    sayac = len([f for f in os.listdir(KAYIT_KLASORU) if f.endswith(".jpg")])
    otomatik = False
    son_kayit = 0.0
    print(f"Hazır. Klasörde şu an {sayac} kare var.")

    while True:
        ok, kare = cap.read()
        if not ok:
            print("Kameradan görüntü alınamadı.")
            break

        if otomatik and time.time() - son_kayit >= OTO_ARALIK:
            kaydet(kare)
            sayac += 1
            son_kayit = time.time()

        # Yazıları kopyaya çiz, kaydedilen kare temiz kalsın
        ekran = kare.copy()
        durum = "OTOMATIK KAYIT ACIK" if otomatik else "Bosluk: kaydet | A: otomatik | Q: cik"
        renk = (0, 0, 255) if otomatik else (255, 255, 255)
        cv2.putText(ekran, durum, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2)
        cv2.putText(ekran, f"Kayitli kare: {sayac}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Veri Toplama", ekran)

        tus = cv2.waitKey(1) & 0xFF
        if tus == ord(" "):
            print("Kaydedildi:", kaydet(kare))
            sayac += 1
        elif tus in (ord("a"), ord("A")):
            otomatik = not otomatik
            print("Otomatik kayıt:", "açık" if otomatik else "kapalı")
        elif tus in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Bitti. Toplam {sayac} kare: {KAYIT_KLASORU}")


if __name__ == "__main__":
    main()
