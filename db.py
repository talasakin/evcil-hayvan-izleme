import os
import sqlite3
from datetime import datetime

# Normalde violations.db; deneme için başka dosya verilebilir:  $env:IHLAL_DB="demo.db"
DB_PATH = os.environ.get("IHLAL_DB", "violations.db")

def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                animal TEXT NOT NULL,
                confidence REAL,
                zone_name TEXT,
                image_path TEXT,
                pet_name TEXT
            )""")
        # Eski veritabanlarında "hangi hayvan" sütunu yok -> ekle (eski kayıtlar boş kalır)
        sutunlar = [r[1] for r in con.execute("PRAGMA table_info(violations)")]
        if "pet_name" not in sutunlar:
            con.execute("ALTER TABLE violations ADD COLUMN pet_name TEXT")

def log_violation(animal, confidence, zone_name, image_path, timestamp=None, pet_name=None):
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "INSERT INTO violations (timestamp, animal, confidence, zone_name, image_path, pet_name) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ((timestamp or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"), animal,
             confidence, zone_name, image_path, pet_name))

def get_violations(limit=50):
    with sqlite3.connect(DB_PATH) as con:
        return con.execute(
            "SELECT timestamp, pet_name, animal, confidence, zone_name, image_path "
            "FROM violations ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

def get_all_violations():
    """İstatistikler için tüm kayıtlar: (zaman, hayvan türü, güven, bölge, hayvan adı)."""
    with sqlite3.connect(DB_PATH) as con:
        return con.execute(
            "SELECT timestamp, animal, confidence, zone_name, pet_name FROM violations").fetchall()
