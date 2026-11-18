"""Kamera + YOLO + bölge kontrolü + kayıt işini yapan TEK arka plan işçisi.

Neden ayrı? Panel bilgisayardan ve telefondan aynı anda açılabilir. Her sayfa kendi kamerasını
açmaya çalışsa kamera "meşgul" olur ve ihlaller iki kez kaydedilir. Bunun yerine tek bir işçi
çalışır, bütün sayfalar onun son karesini gösterir. Tarayıcı kapansa bile izleme sürer.
"""
import os
import threading
import time
from datetime import datetime

import cv2
import torch
from ultralytics import YOLO

import bildirim
import tanima
from db import log_violation
from zones import ZONES_PATH, draw_zones, load_zones, zones_containing, zones_overlapping

HAZIR_MODEL = "yolo11n.pt"
VIDEO_KLASORU = "videolar"


def hayvan_siniflari(names):
    """Modelin sınıf listesinden kedi/köpek numaralarını bulur.
    Hazır COCO modelinde 15/16, bizim eğittiğimiz modelde 0/1 -> sabit numara kullanılmaz."""
    return [i for i, ad in names.items() if str(ad).lower() in ("cat", "dog", "kedi", "köpek", "kopek")]


def open_camera(idx):
    """Birden fazla arka ucu dener, kamera ısınana kadar bekler."""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            for _ in range(30):  # ~3 sn'ye kadar ısınma
                ok, _f = cap.read()
                if ok:
                    return cap, backend
                time.sleep(0.1)
        cap.release()
    return None, None


def ip_kamera_ac(url):
    """Telefondaki IP kamera uygulamasının yayınını açar (ör. http://192.168.1.5:8080/video).
    Bağlanamazsa 5 sn içinde vazgeçer (adres yanlışsa panel uzun süre donmasın)."""
    if not url:
        return None
    try:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                                     cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    except Exception:
        return None
    if cap.isOpened():
        ok, _ = cap.read()
        if ok:
            return cap
    cap.release()
    return None


def _zones_mtime():
    return os.path.getmtime(ZONES_PATH) if os.path.exists(ZONES_PATH) else 0


class Izleyici:
    def __init__(self):
        self.model, self.model_yolu, self.siniflar = None, None, []
        self.device = 0 if torch.cuda.is_available() else "cpu"
        # Panelden değiştirilen ayarlar (tüm cihazlar ortak kullanır)
        self.ayar = {"cam_index": 0, "conf": 0.4, "streak_needed": 5, "cooldown": 10, "telegram": False,
                     "kaynak": "kamera", "video": None, "model": HAZIR_MODEL,
                     "ip_url": "",         # telefon kamerası yayın adresi (kaynak "ip" iken)
                     "yontem": "ortusme",  # "ortusme" (kutunun %X'i bölgede) veya "ayak" (alt-orta nokta)
                     "oran": 0.30}         # örtüşme yönteminde eşik
        self._thread = None
        self._dur = threading.Event()
        # Sayfaların okuduğu son durum
        self.kare = None        # kutular/bölgeler çizilmiş son kare
        self.ham_kare = None    # çizimsiz son kare (bölge çizmek için)
        self.ihlal = set()      # şu an ihlal edilen bölgeler
        self.hata = None
        self.backend = None
        self.kayit_sayaci = 0   # yeni ihlal kaydedildikçe artar (sayfalar geçmişi yenilesin diye)
        self.taniyici = None    # kayıtlı hayvan varsa "hangi hayvan?" sorusunu cevaplar (ilk ihlalde yüklenir)
        self.son_tanima = None  # (ad, benzerlik) panelde göstermek için

    @property
    def calisiyor(self):
        return self._thread is not None and self._thread.is_alive()

    def baslat(self):
        if self.calisiyor:
            return
        self._dur.clear()
        self.hata = None
        self._thread = threading.Thread(target=self._dongu, daemon=True)
        self._thread.start()

    def durdur(self):
        self._dur.set()
        if self._thread:
            self._thread.join(timeout=5)
        self.kare = None
        self.ihlal = set()

    def _model_yukle(self, yol):
        """Model değiştiyse yükle (aynıysa tekrar yükleme, zaman kaybı olmasın)."""
        if self.model_yolu != yol:
            self.model = YOLO(yol)
            self.model_yolu = yol
            self.siniflar = hayvan_siniflari(self.model.names)

    def _kim(self, ham, hit):
        """İhlal yapan hayvan hangisi? Kayıtlı hayvan yoksa None (eski davranış).
        Sadece ihlal anında çalışır, canlı görüntüyü yavaşlatmaz."""
        if not tanima.kayitlari_oku():
            return None
        try:
            if self.taniyici is None:
                self.taniyici = tanima.Taniyici()
            ad, benzerlik = self.taniyici.tani(tanima.kirp(ham, hit[3]), tur=hit[0])
            self.son_tanima = (ad, benzerlik)
            return ad
        except Exception as e:  # tanıma bozulsa bile ihlal kaydı yapılsın
            print("Hayvan tanınamadı:", e)
            return None

    def _kaynak_ac(self, a):
        """Kamera ya da video dosyası açar. Dönen: (cap, video_fps veya None)."""
        if a["kaynak"] == "video":
            if not a["video"] or not os.path.exists(a["video"]):
                self.hata = "Önce bir video dosyası seç veya yükle."
                return None, None
            cap = cv2.VideoCapture(a["video"])
            if not cap.isOpened():
                self.hata = f"Video açılamadı: {a['video']}"
                return None, None
            self.backend = "video"
            return cap, cap.get(cv2.CAP_PROP_FPS) or 25
        if a["kaynak"] == "ip":
            cap = ip_kamera_ac(a["ip_url"])
            if cap is None:
                self.hata = (f"Telefon kamerasına bağlanılamadı ({a['ip_url'] or 'adres boş'}). "
                             "Telefon ve bilgisayar aynı Wi-Fi'de mi, uygulamada yayın başladı mı?")
                return None, None
            self.backend = "telefon (IP kamera)"
            return cap, None
        cap, self.backend = open_camera(int(a["cam_index"]))
        if cap is None:
            self.hata = "Kamera açılamadı. Başka bir program kullanıyor olabilir veya kamera numarası yanlış."
        return cap, None

    def _dongu(self):
        a0 = dict(self.ayar)
        try:
            self._model_yukle(a0["model"])
        except Exception as e:
            self.hata = f"Model yüklenemedi ({a0['model']}): {e}"
            return
        if not self.siniflar:
            self.hata = f"Bu modelde kedi/köpek sınıfı yok: {self.model.names}"
            return
        cap, video_fps = self._kaynak_ac(a0)
        if cap is None:
            return
        zones, zm = load_zones(), _zones_mtime()
        streak, last_log, prev = 0, 0.0, time.time()
        basarisiz = 0
        try:
            while not self._dur.is_set():
                t0 = time.time()
                ok, frame = cap.read()
                if not ok:
                    basarisiz += 1
                    if video_fps and basarisiz < 3:  # video bitti -> başa sar, döngüde oynat
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    if a0["kaynak"] == "ip" and basarisiz < 40:
                        # Wi-Fi anlık kopabilir: biraz bekle, 20. denemede bağlantıyı baştan kur
                        time.sleep(0.25)
                        if basarisiz == 20:
                            cap.release()
                            cap = ip_kamera_ac(a0["ip_url"]) or cap
                        continue
                    self.hata = {"video": "Video okunamadı.",
                                 "ip": "Telefon kamerasıyla bağlantı koptu."}.get(a0["kaynak"], "Görüntü alınamadı.")
                    break
                basarisiz = 0
                if _zones_mtime() != zm:  # panelden bölge eklendi/silindi -> yeniden oku
                    zones, zm = load_zones(), _zones_mtime()
                a = dict(self.ayar)
                ham = frame.copy()
                H, W = frame.shape[:2]
                now = datetime.now()

                res = self.model.predict(frame, classes=self.siniflar, conf=a["conf"],
                                         device=self.device, verbose=False)[0]
                violated, hit = set(), None  # hit = (hayvan, güven, bölge adları)
                for box in res.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    label = self.model.names[int(box.cls[0])]
                    score = float(box.conf[0])
                    foot = (int((x1 + x2) / 2), y2)  # kutunun alt-orta noktası
                    if a["yontem"] == "ortusme":
                        # Kutunun en az `oran` kadarı bölgedeyse VEYA ayakları bölgedeyse ihlal.
                        # Örtüşme kenardan girerken erken uyarır; ayak kontrolü de uzun boylu hayvanın
                        # (kutusu bölgenin üstüne taşan) içeride durduğu durumu kaçırmasın diye.
                        eslesen, en_yuksek = zones_overlapping(zones, (x1, y1, x2, y2), W, H, a["oran"], now)
                        inside = sorted(set(eslesen) | set(zones_containing(zones, foot, W, H, now)))
                        yazi = f"{label} {score:.2f} | %{en_yuksek * 100:.0f}"
                    else:
                        # Ayak noktası bölgedeyse ihlal (geç ama perspektife karşı sağlam)
                        inside = zones_containing(zones, foot, W, H, now)
                        yazi = f"{label} {score:.2f}"
                    violated.update(inside)
                    if inside and (hit is None or score > hit[1]):
                        hit = (label, score, ", ".join(inside), (x1, y1, x2, y2))
                    color = (0, 0, 255) if inside else (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    if a["yontem"] != "ortusme":
                        cv2.circle(frame, foot, 5, color, -1)
                    cv2.putText(frame, yazi, (x1, max(y1 - 8, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                draw_zones(frame, zones, violated, now)

                streak = streak + 1 if violated else 0
                if streak >= a["streak_needed"] and time.time() - last_log > a["cooldown"] and hit:
                    path = f"snapshots/{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(path, frame)
                    ad = self._kim(ham, hit)
                    log_violation(hit[0], hit[1], hit[2], path, pet_name=ad)
                    if a["telegram"]:  # arka planda gönderilir, görüntü takılmaz
                        bildirim.ihlal_bildir(hit[0], hit[1], hit[2], path, now.strftime("%d.%m.%Y %H:%M:%S"), ad)
                    last_log = time.time()
                    self.kayit_sayaci += 1

                t = time.time()
                cv2.putText(frame, f"FPS: {1 / max(t - prev, 1e-6):.1f}", (10, H - 12),  # sol alt: etiketlerle çakışmasın
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                prev = t
                self.ham_kare, self.kare, self.ihlal = ham, frame, violated
                if video_fps:  # video kendi hızında oynasın (yoksa saniyeler hızlı akar, kurallar bozulur)
                    time.sleep(max(0.0, 1 / video_fps - (time.time() - t0)))
        except Exception as e:  # beklenmeyen hata işçiyi sessizce öldürmesin, panelde görünsün
            self.hata = f"İzleme durdu: {e}"
        finally:
            cap.release()
