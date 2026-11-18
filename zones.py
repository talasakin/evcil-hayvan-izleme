"""Yasak bölgeleri zones.json dosyasında saklar ve kontrol eder.

Bir bölge örneği:
{
  "name": "Mutfak tezgahı",
  "points": [[100, 250], [540, 250], [540, 460], [100, 460]],   # piksel
  "frame_size": [640, 480],          # noktalar hangi görüntü boyutunda çizildi
  "enabled": true,                   # bölge açık mı
  "hours": {"start": "22:00", "end": "08:00"}   # null ise her saat yasak
}
"""
import json
import os
from datetime import datetime, time as dtime

import cv2
import numpy as np
from shapely import make_valid
from shapely.geometry import Polygon, box as dikdortgen

ZONES_PATH = "zones.json"

VARSAYILAN = [{
    "name": "Bolge-1",
    "points": [[100, 250], [540, 250], [540, 460], [100, 460]],
    "frame_size": [640, 480],
    "enabled": True,
    "hours": None,
}]


def load_zones():
    if not os.path.exists(ZONES_PATH):
        save_zones(VARSAYILAN)
    with open(ZONES_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_zones(zones):
    with open(ZONES_PATH, "w", encoding="utf-8") as f:
        json.dump(zones, f, ensure_ascii=False, indent=2)


def _saat(metin):
    s, d = map(int, metin.split(":"))
    return dtime(s, d)


def is_active(zone, now=None):
    """Bölge şu an yasak mı? (açık mı ve saat aralığının içinde mi)"""
    if not zone.get("enabled", True):
        return False
    hours = zone.get("hours")
    if not hours:
        return True
    t = (now or datetime.now()).time()
    bas, bit = _saat(hours["start"]), _saat(hours["end"])
    if bas <= bit:                   # örn. 09:00-17:00
        return bas <= t < bit
    return t >= bas or t < bit       # gece yarısını geçen, örn. 22:00-08:00


def scaled_points(zone, w, h):
    """Noktaları şu anki görüntü boyutuna ölçekler (kamera çözünürlüğü değişirse diye)."""
    fw, fh = zone.get("frame_size") or [w, h]
    pts = np.array(zone["points"], np.float32) * [w / fw, h / fh]
    return pts.astype(np.int32)


def zones_containing(zones, point, w, h, now=None):
    """Nokta, şu an aktif olan hangi bölgelerin içinde? Bölge adlarını döndürür."""
    return [z["name"] for z in zones
            if is_active(z, now) and cv2.pointPolygonTest(scaled_points(z, w, h), point, False) >= 0]


def overlap_ratio(zone, xyxy, w, h):
    """Hayvan kutusunun yüzde kaçı bölgenin içinde? (0.0 - 1.0)"""
    x1, y1, x2, y2 = xyxy
    kutu = dikdortgen(x1, y1, x2, y2)
    if kutu.area <= 0:
        return 0.0
    bolge = Polygon(scaled_points(zone, w, h))
    if not bolge.is_valid:  # kullanıcı köşeleri çapraz tıkladıysa (kendini kesen şekil) düzelt
        bolge = make_valid(bolge)  # iki parçayı da korur (buffer(0) birini atıyordu)
    return kutu.intersection(bolge).area / kutu.area


def zones_overlapping(zones, xyxy, w, h, oran, now=None):
    """Kutunun en az `oran` kadarı hangi aktif bölgelerin içinde?
    Dönen: ({bölge adı: oran}, en yüksek oran) - etikette gösterilsin diye en yüksek oran da döner."""
    sonuc, en_yuksek = {}, 0.0
    for z in zones:
        if not is_active(z, now):
            continue
        r = overlap_ratio(z, xyxy, w, h)
        en_yuksek = max(en_yuksek, r)
        if r >= oran:
            sonuc[z["name"]] = r
    return sonuc, en_yuksek


def hours_text(zone):
    h = zone.get("hours")
    return f"{h['start']}–{h['end']}" if h else "Her saat"


def draw_zones(frame, zones, violated=(), now=None):
    """Bölgeleri kareye çizer. İhlal olan kırmızı, aktif mavi, pasif (saat dışı/kapalı) gri."""
    h, w = frame.shape[:2]
    for z in zones:
        pts = scaled_points(z, w, h)
        if z["name"] in violated:
            renk = (0, 0, 255)
        elif is_active(z, now):
            renk = (255, 200, 0)
        else:
            renk = (150, 150, 150)
        cv2.polylines(frame, [pts], True, renk, 2)
        x, y = pts.min(axis=0)
        # OpenCV Türkçe harf çizemez, en yakın İngilizce harfe çevir
        ad = z["name"].translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))
        cv2.putText(frame, ad, (int(x) + 4, int(y) + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, renk, 2)
    return frame
