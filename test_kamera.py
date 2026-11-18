import cv2
import time
import numpy as np
import torch
from ultralytics import YOLO
import os
from db import init_db, log_violation

init_db()
os.makedirs("snapshots", exist_ok=True)
STREAK_NEEDED = 5     # art arda kaç karede ihlal sayılsın
COOLDOWN_SEC = 10     # iki kayıt arası bekleme
streak = 0
last_log = 0

device = 0 if torch.cuda.is_available() else "cpu"
print("Cihaz:", "GPU" if device == 0 else "CPU")

model = YOLO("yolo11n.pt")  # ilk çalıştırmada otomatik iner
CAT, DOG = 15, 16  # COCO sınıf numaraları

# Yasak bölge (kamera 640x480 varsayımıyla), sonra fareyle çizdireceğiz
zone = np.array([[100, 250], [540, 250], [540, 460], [100, 460]], np.int32)

cap = cv2.VideoCapture(0)
prev = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = model.predict(frame, classes=[CAT, DOG], conf=0.4,
                            device=device, verbose=False)[0]

    violation = False
    hit = None
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        foot = (int((x1 + x2) / 2), y2)  # kutunun alt-orta noktası
        inside = cv2.pointPolygonTest(zone, foot, False) >= 0
        violation |= inside
        if inside:
            hit = (model.names[int(box.cls[0])], float(box.conf[0]))

        color = (0, 0, 255) if inside else (0, 255, 0)
        label = model.names[int(box.cls[0])]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, foot, 5, color, -1)
        cv2.putText(frame, f"{label} {float(box.conf[0]):.2f}", (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Bölgeyi çiz
    zone_color = (0, 0, 255) if violation else (255, 200, 0)
    cv2.polylines(frame, [zone], True, zone_color, 2)
    if violation:
        cv2.putText(frame, "IHLAL!", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)

    now = time.time()
    cv2.putText(frame, f"FPS: {1 / (now - prev):.1f}", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    prev = now
    streak = streak + 1 if violation else 0
    if streak >= STREAK_NEEDED and time.time() - last_log > COOLDOWN_SEC:
        path = f"snapshots/{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(path, frame)
        log_violation(hit[0], hit[1], "Bolge-1", path)
        last_log = time.time()
        print("Ihlal kaydedildi:", path)

    cv2.imshow("Evcil Hayvan Izleme", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()