import threading

import requests

from ayarlar import SECRETS_PATH as AYAR_DOSYASI, AyarHatasi, secrets_oku
API = "https://api.telegram.org/bot{token}/{metot}"
ZAMAN_ASIMI = 15


def ayarlari_oku():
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
    turkce = {"cat": "Kedi", "dog": "Köpek"}.get(hayvan, hayvan)
    kim = f"{ad} ({turkce})" if ad else turkce
    aciklama = f"🚨 Yasak bölge ihlali\n🐾 {kim} (%{guven * 100:.0f})\n📍 {bolge}\n🕒 {zaman}"

    def gorev():
        try:
            foto_gonder(yol, aciklama)
        except Exception as e:
            print("Telegram bildirimi gönderilemedi:", e)

    threading.Thread(target=gorev, daemon=True).start()


def chat_id_bul(token):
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
