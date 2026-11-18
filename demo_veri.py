"""Sunum/deneme için sahte ihlal kayıtları üretir. Gerçek violations.db'ye DOKUNMAZ, demo.db'ye yazar.

Kullanım:
    python demo_veri.py
    $env:IHLAL_DB="demo.db"; streamlit run app.py      (paneli demo veriyle aç)
    Remove-Item Env:IHLAL_DB                            (gerçek veriye dön)
"""
import os
import random
from datetime import datetime, timedelta

os.environ["IHLAL_DB"] = "demo.db"
import db  # noqa: E402  (ortam değişkeni import'tan önce ayarlanmalı)

if os.path.exists(db.DB_PATH):
    os.remove(db.DB_PATH)
db.init_db()

random.seed(1)
bolgeler = ["Mutfak tezgahı", "Koltuk", "Yatak odası"]
# Gerçekçi olsun: geceleri ve akşamüstü daha çok ihlal
saat_agirligi = [3, 3, 2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 2, 2, 3, 4, 5, 5, 4, 4, 3, 3]
simdi = datetime.now()
adet = 0
for gun in range(60):
    for _ in range(random.randint(0, 6)):
        saat = random.choices(range(24), weights=saat_agirligi)[0]
        t = (simdi - timedelta(days=gun)).replace(hour=saat, minute=random.randint(0, 59), second=random.randint(0, 59))
        if t > simdi:
            continue
        # Sahte evde 3 hayvan: Pamuk en yaramazı (en çok ihlal), Zeytin orta, Karamel (köpek) en uslusu
        ad, tur = random.choices([("Pamuk", "cat"), ("Zeytin", "cat"), ("Karamel", "dog")], weights=[5, 3, 2])[0]
        db.log_violation(tur, round(random.uniform(0.45, 0.95), 2),
                         random.choices(bolgeler, weights=[5, 3, 2])[0], "snapshots/demo.jpg", timestamp=t,
                         pet_name=ad)
        adet += 1
print(f"{adet} sahte kayıt yazıldı: {db.DB_PATH}")
