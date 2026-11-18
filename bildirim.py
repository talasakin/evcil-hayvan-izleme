"""İhlal olunca Telegram'a fotoğraflı bildirim gönderir.

Ayarlar .streamlit/secrets.toml dosyasında durur (şablon: .streamlit/secrets.toml.ornek):
    [telegram]
    token = "123456:ABC..."   # BotFather'ın verdiği bot anahtarı
    chat_id = "123456789"     # mesajın gideceği sohbet

Komut satırından:
    python bildirim.py   -> chat_id boşsa bulur ve yazdırır, doluysa deneme mesajı gönderir
"""
import threading

import requests

from ayarlar import SECRETS_PATH as AYAR_DOSYASI, AyarHatasi, secrets_oku
API = "https://api.telegram.org/bot{token}/{metot}"
ZAMAN_ASIMI = 15  # saniye


def ayarlari_oku():
    """(token, chat_id) döndürür; dosya, değer yoksa ya da dosya bozuksa boş metin."""
    try:
        t = secrets_oku().get("telegram", {})
    except AyarHatasi as e:
        print(e)
        return "", ""
    return str(t.get("token", "")).strip(), str(t.get("chat_id", "")).strip()


def hazir_mi():
    token, chat_id = ayarlari_oku()
    return bool(token and chat_id)


def _istek(metot, token, **kw):
    r = requests.post(API.format(token=token, metot=metot), timeout=ZAMAN_ASIMI, **kw)
    veri = r.json()
    if not veri.get("ok"):
        raise RuntimeError(veri.get("description", f"HTTP {r.status_code}"))
    return veri["result"]


def mesaj_gonder(metin):
    token, chat_id = ayarlari_oku()
    _istek("sendMessage", token, data={"chat_id": chat_id, "text": metin})


def foto_gonder(yol, aciklama):
    token, chat_id = ayarlari_oku()
    with open(yol, "rb") as f:
        _istek("sendPhoto", token, data={"chat_id": chat_id, "caption": aciklama},
               files={"photo": f})


def ihlal_bildir(hayvan, guven, bolge, yol, zaman, ad=None):
    """Arka planda gönderir; kamera döngüsü internet yüzünden yavaşlamaz. Hata olursa sadece yazdırır.
    ad: tanınan hayvanın adı (kayıtlı hayvan yoksa None)."""
    turkce = {"cat": "Kedi", "dog": "Köpek"}.get(hayvan, hayvan)
    kim = f"{ad} ({turkce})" if ad else turkce
    aciklama = f"🚨 Yasak bölge ihlali\n🐾 {kim} (%{guven * 100:.0f})\n📍 {bolge}\n🕒 {zaman}"

    def gorev():
        try:
            foto_gonder(yol, aciklama)
        except Exception as e:  # internet yoksa vs. uygulama çökmesin
            print("Telegram bildirimi gönderilemedi:", e)

    threading.Thread(target=gorev, daemon=True).start()


def chat_id_bul(token):
    """Bota son yazan kişilerin sohbet numaralarını döndürür."""
    sonuc = _istek("getUpdates", token)
    bulunan = {}
    for u in sonuc:
        m = u.get("message") or u.get("channel_post") or {}
        c = m.get("chat")
        if c:
            bulunan[str(c["id"])] = c.get("first_name") or c.get("title") or ""
    return bulunan


if __name__ == "__main__":
    token, chat_id = ayarlari_oku()
    if not token:
        print(f"Önce {AYAR_DOSYASI} dosyasına bot token'ını yaz (şablon: {AYAR_DOSYASI}.ornek).")
    elif not chat_id:
        bulunan = chat_id_bul(token)
        if not bulunan:
            print("Hiç mesaj bulunamadı. Telegram'da botuna /start yaz, sonra bu komutu tekrar çalıştır.")
        for cid, ad in bulunan.items():
            print(f"chat_id = \"{cid}\"   ({ad})  -> bunu {AYAR_DOSYASI} dosyasına yaz")
    else:
        mesaj_gonder("✅ Evcil Hayvan İzleme: Telegram bildirimi çalışıyor!")
        print("Deneme mesajı gönderildi, telefonuna bak.")
