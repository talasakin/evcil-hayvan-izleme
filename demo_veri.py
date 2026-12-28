import os
import random
from datetime import datetime, timedelta

os.environ["IHLAL_DB"] = "demo.db"
import db

if os.path.exists(db.DB_PATH):
    os.remove(db.DB_PATH)
db.init_db()

random.seed(1)
bolgeler = ["Mutfak tezgahı", "Koltuk", "Yatak odası"]
saat_agirligi = [3, 3, 2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 2, 2, 3, 4, 5, 5, 4, 4, 3, 3]
simdi = datetime.now()
adet = 0
for gun in range(60):
    for _ in range(random.randint(0, 6)):
        saat = random.choices(range(24), weights=saat_agirligi)[0]
        t = (simdi - timedelta(days=gun)).replace(hour=saat, minute=random.randint(0, 59), second=random.randint(0, 59))
        if t > simdi:
            continue
        ad, tur = random.choices([("Pamuk", "cat"), ("Zeytin", "cat"), ("Karamel", "dog")], weights=[5, 3, 2])[0]
        db.log_violation(tur, round(random.uniform(0.45, 0.95), 2),
                         random.choices(bolgeler, weights=[5, 3, 2])[0], "snapshots/demo.jpg", timestamp=t,
                         pet_name=ad)
        adet += 1
print(f"{adet} sahte kayıt yazıldı: {db.DB_PATH}")
