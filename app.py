import hmac
import os
import socket
import time
from datetime import time as dtime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

import bildirim
from ayarlar import AyarHatasi, secrets_oku
from db import init_db, get_violations
import tanima
from istatistik import istatistik_sekmesi
from izleyici import HAZIR_MODEL, VIDEO_KLASORU, Izleyici, ip_kamera_ac, open_camera
from zones import load_zones, save_zones, draw_zones, hours_text

st.set_page_config(page_title="Evcil Hayvan İzleme", layout="wide")
init_db()
os.makedirs("snapshots", exist_ok=True)

EDITOR_MAX_W = 800  # bölge düzenleyicide görüntünün en fazla genişliği
EKRAN_FPS = 15      # tarayıcıya saniyede en fazla kaç kare gönderilsin (telefon/Wi-Fi için yeterli)


@st.cache_resource
def get_izleyici():
    """Tüm sayfalar (bilgisayar, telefon) aynı tek işçiyi kullanır."""
    return Izleyici()


def panel_sifresi():
    """.streamlit/secrets.toml içindeki [panel] sifre değeri; yoksa boş.
    Dosya bozuksa paneli AÇMA (şifre sessizce devre dışı kalmasın)."""
    try:
        return str(secrets_oku().get("panel", {}).get("sifre", "")).strip()
    except AyarHatasi as e:
        st.error(str(e))
        st.stop()


def sifre_kontrol():
    """Şifre tanımlıysa, doğru girilene kadar paneli gösterme."""
    sifre = panel_sifresi()
    if not sifre or st.session_state.get("giris_ok"):
        return
    st.title("🐾 Evcil Hayvan İzleme")
    girilen = st.text_input("Panel şifresi", type="password")
    if girilen and hmac.compare_digest(girilen, sifre):
        st.session_state.giris_ok = True
        st.rerun()
    elif girilen:
        st.error("Şifre yanlış.")
    st.stop()


def yerel_ip():
    """Bilgisayarın ev ağındaki adresi (telefondan bağlanmak için). Dışarıya veri gönderilmez."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # sadece hangi ağ kartının kullanılacağını seçer
            return s.getsockname()[0]
    except OSError:
        return None


def history_df():
    rows = get_violations(50)
    df = pd.DataFrame(rows, columns=["Zaman", "Hayvan", "Tür", "Güven", "Bölge", "Fotoğraf"])
    df["Hayvan"] = df["Hayvan"].fillna("-")  # tanıma eklenmeden önceki kayıtlar
    df["Tür"] = df["Tür"].map(lambda t: {"cat": "Kedi", "dog": "Köpek"}.get(t, t))
    return df


def model_listesi():
    """Hazır model + eğitilmiş modeller (deneyler*/*/weights/best.pt)."""
    return [HAZIR_MODEL] + sorted(p.as_posix() for p in Path(".").glob("deneyler*/*/weights/best.pt"))


def model_adi(yol):
    if yol == HAZIR_MODEL:
        return "Hazır model (COCO, eğitimsiz)"
    deney = Path(yol).parent.parent.name
    on_ek = "Roboflow artırımlı" if "roboflow" in yol else "Eğitilmiş"
    return f"{on_ek}: " + {"donuk": "backbone dondurulmuş", "tam": "tam fine-tune",
                           "sifirdan": "sıfırdan"}.get(deney, deney)


def hayvanlarim_sekmesi():
    """Hayvan kaydı: ad + tür + birkaç fotoğraf. İhlallerde 'hangisi?' sorusu bunlarla cevaplanır."""
    ss = st.session_state
    ss.setdefault("pet_yukleme_no", 0)  # kayıttan sonra dosya kutusunu boşaltmak için
    kayit = tanima.kayitlari_oku()

    sol, sag = st.columns([2, 3])
    with sol:
        st.subheader("Yeni hayvan kaydet")
        ad = st.text_input("Adı", placeholder="ör. Pamuk").strip()
        tur = st.radio("Türü", ["cat", "dog"], format_func=tanima.TUR_TR.get, horizontal=True)
        dosyalar = st.file_uploader("Fotoğrafları (3–5 tane, farklı açılardan)", type=["jpg", "jpeg", "png"],
                                    accept_multiple_files=True, key=f"pet_foto_{ss.pet_yukleme_no}")
        st.caption("Aynı adla tekrar kaydedersen fotoğraflar o hayvana eklenir. "
                   "Hayvan fotoğrafta tek ve net görünmeli; sistem onu kendisi bulup kırpar.")
        if st.button("💾 Hayvanı kaydet", type="primary"):
            if not ad:
                st.error("Hayvana bir ad ver.")
            elif not dosyalar:
                st.error("En az bir fotoğraf yükle.")
            elif ad in kayit and kayit[ad]["tur"] != tur:
                st.error(f"'{ad}' zaten {tanima.TUR_TR[kayit[ad]['tur']]} olarak kayıtlı.")
            else:
                goruntuler = [cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR) for f in dosyalar]
                model = tanima.tanima_modeli()
                siniflar = [i for i, n in model.names.items() if n == tur]
                with st.spinner("Fotoğraflarda hayvan aranıyor..."):
                    n = tanima.hayvan_ekle(model, siniflar, ad, tur, [g for g in goruntuler if g is not None])
                if n == 0:
                    st.error(f"Fotoğrafların hiçbirinde {tanima.TUR_TR[tur].lower()} bulunamadı.")
                else:
                    ss.pet_yukleme_no += 1
                    ss.pet_mesaj = f"'{ad}' kaydedildi ({n}/{len(dosyalar)} fotoğrafta bulundu)."
                    st.rerun()
        if ss.get("pet_mesaj"):
            st.success(ss.pop("pet_mesaj"))

    with sag:
        st.subheader("Kayıtlı hayvanlar")
        if not kayit:
            st.info("Henüz kayıtlı hayvan yok. Kayıt yoksa ihlallerde sadece tür (kedi/köpek) yazılır.")
        for ad_, bilgi in kayit.items():
            fotolar = tanima.foto_listesi(ad_)
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"**{ad_}** · {tanima.TUR_TR.get(bilgi['tur'], bilgi['tur'])} · {len(fotolar)} fotoğraf")
            c1.image([str(p) for p in fotolar[:6]], width=90)
            if c2.button("Sil", key=f"pet_sil_{ad_}"):
                tanima.hayvan_sil(ad_)
                st.rerun()
        if get_izleyici().son_tanima:
            son_ad, benzerlik = get_izleyici().son_tanima
            st.caption(f"Son ihlalde tanınan: **{son_ad}** (benzerlik {benzerlik:.2f})")


def video_listesi():
    os.makedirs(VIDEO_KLASORU, exist_ok=True)
    return sorted(p.as_posix() for p in Path(VIDEO_KLASORU).iterdir()
                  if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"))


def grab_frame(idx):
    """Bölge çizmek için tek kare. İzleme açıksa onun son karesini kullan (kamera meşgul)."""
    izl = get_izleyici()
    if izl.calisiyor:
        return None if izl.ham_kare is None else izl.ham_kare.copy()
    if izl.ayar["kaynak"] == "ip":  # telefon kamerası seçiliyse ondan bir kare
        cap = ip_kamera_ac(izl.ayar["ip_url"])
        if cap is None:
            return None
        ok, frame = cap.read()
        cap.release()
        return frame if ok else None
    if izl.ayar["kaynak"] == "video":  # video seçiliyse onun ilk karesi
        if not izl.ayar["video"]:
            return None
        cap = cv2.VideoCapture(izl.ayar["video"])
        ok, frame = cap.read()
        cap.release()
        return frame if ok else None
    cap, _ = open_camera(idx)
    if cap is None:
        return None
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def add_point():
    """Görüntüye tıklanınca çalışır (sayfa yenilenmeden önce), noktayı taslağa ekler."""
    ss = st.session_state
    click = ss.get("zone_click")
    # Bileşen son tıklamayı tekrar döndürebilir, aynısını iki kez ekleme
    if not click or click.get("unix_time") == ss.get("last_click"):
        return
    ss.last_click = click.get("unix_time")
    W, H = ss.canvas_size
    sx, sy = W / click["width"], H / click["height"]  # ekrandaki boyut → gerçek piksel
    ss.draft.append([int(click["x"] * sx), int(click["y"] * sy)])


def zone_editor(cam_index):
    """Bölgeler sekmesi: görüntüye tıklayarak poligon çiz, kaydet, listele."""
    ss = st.session_state
    ss.setdefault("draft", [])        # çizilmekte olan bölgenin noktaları
    ss.setdefault("bg", None)         # üzerine çizim yapılan kamera karesi
    ss.setdefault("last_click", None)
    zones = load_zones()

    sol, sag = st.columns([3, 2])
    with sol:
        if st.button("📷 Kameradan/videodan yeni kare al"):
            frame = grab_frame(cam_index)
            if frame is None:
                st.warning("Kamera açılamadı veya henüz görüntü gelmedi. Birkaç saniye sonra tekrar dene.")
            else:
                ss.bg = frame

        if ss.bg is None:
            bg = np.full((480, 640, 3), 70, np.uint8)
            cv2.putText(bg, "Once 'Kameradan yeni kare al' butonuna bas", (40, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        else:
            bg = ss.bg
        canvas = draw_zones(bg.copy(), zones)
        pts = np.array(ss.draft, np.int32)
        if len(pts):
            cv2.polylines(canvas, [pts], len(pts) >= 3, (0, 255, 255), 2)
            for p in pts:
                cv2.circle(canvas, tuple(int(v) for v in p), 5, (0, 255, 255), -1)

        H, W = canvas.shape[:2]
        ss.canvas_size = (W, H)
        st.caption("Görüntüye tıklayarak bölgenin köşelerini sırayla işaretle (en az 3 nokta).")
        streamlit_image_coordinates(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB),
                                    key="zone_click", width=min(W, EDITOR_MAX_W),
                                    cursor="crosshair", on_click=add_point)

    with sag:
        st.subheader("Yeni bölge")
        st.write(f"İşaretlenen nokta: **{len(ss.draft)}**")
        b1, b2 = st.columns(2)
        if b1.button("↩️ Son noktayı sil", disabled=not ss.draft):
            ss.draft.pop()
            st.rerun()
        if b2.button("🗑️ Çizimi temizle", disabled=not ss.draft):
            ss.draft = []
            st.rerun()

        # key bölge sayısına bağlı: kayıttan sonra kutu yeni varsayılan adla gelsin
        ad = st.text_input("Bölge adı", value=f"Bolge-{len(zones) + 1}", key=f"ad_{len(zones)}")
        saatli = st.checkbox("Sadece belirli saatlerde yasak olsun")
        if saatli:
            c1, c2 = st.columns(2)
            bas = c1.time_input("Başlangıç", dtime(22, 0))
            bit = c2.time_input("Bitiş", dtime(8, 0))
            st.caption("Bitiş başlangıçtan önceyse gece yarısını geçen aralık sayılır (ör. 22:00–08:00).")

        if st.button("💾 Bölgeyi kaydet", type="primary"):
            ad = ad.strip()
            if len(ss.draft) < 3:
                st.error("En az 3 nokta işaretlemelisin.")
            elif not ad:
                st.error("Bölgeye bir ad ver.")
            elif any(z["name"] == ad for z in zones):
                st.error("Bu adda bir bölge zaten var.")
            else:
                zones.append({
                    "name": ad,
                    "points": ss.draft,
                    "frame_size": [W, H],
                    "enabled": True,
                    "hours": {"start": bas.strftime("%H:%M"), "end": bit.strftime("%H:%M")} if saatli else None,
                })
                save_zones(zones)
                ss.draft = []
                st.success(f"'{ad}' kaydedildi.")
                st.rerun()

        st.divider()
        st.subheader("Kayıtlı bölgeler")
        if not zones:
            st.info("Henüz bölge yok.")
        for i, z in enumerate(zones):
            c1, c2, c3 = st.columns([3, 1, 1])
            c1.markdown(f"**{z['name']}**  \n🕒 {hours_text(z)}")
            acik = c2.toggle("Açık", value=z.get("enabled", True), key=f"en_{z['name']}")
            if acik != z.get("enabled", True):
                z["enabled"] = acik
                save_zones(zones)
                st.rerun()
            if c3.button("Sil", key=f"del_{z['name']}"):
                zones.pop(i)
                save_zones(zones)
                st.rerun()


sifre_kontrol()
izl = get_izleyici()
ayar = izl.ayar


def ayar_kaydet(ad):
    """Kaydırıcı değişince ortak ayara yaz (diğer cihazdaki panel de aynı ayarı kullanır)."""
    ayar[ad] = st.session_state[ad]


# ---------- Kenar çubuğu (ayarlar) ----------
st.sidebar.title("Ayarlar")
# Tek buton, etiketi duruma göre değişir (iki ayrı buton eski kopyasını ekranda bırakıyordu)
if st.sidebar.button("⏹ İzlemeyi durdur" if izl.calisiyor else "▶ İzlemeyi başlat", key="baslat_durdur",
                     type="secondary" if izl.calisiyor else "primary", use_container_width=True):
    if izl.calisiyor:
        izl.durdur()
    else:
        izl.baslat()
        time.sleep(1)  # kamera açılırken kısa bekle
    st.rerun()
st.sidebar.caption("İzleme arka planda çalışır; sayfayı kapatsan da devam eder.")

# Değerler ortak ayardan gelir, değişince on_change ile geri yazılır
kilitli = izl.calisiyor  # kaynak/model değişikliği için önce izleme durdurulmalı
kilit_notu = "Değiştirmek için önce izlemeyi durdur." if kilitli else None

modeller = model_listesi()
if ayar["model"] not in modeller:
    ayar["model"] = modeller[0]
st.sidebar.selectbox("Model", modeller, index=modeller.index(ayar["model"]), key="model",
                     format_func=model_adi, on_change=ayar_kaydet, args=("model",),
                     disabled=kilitli, help=kilit_notu)

KAYNAKLAR = {"kamera": "📷 Kamera", "ip": "📱 Telefon kamerası", "video": "🎞️ Video dosyası"}
st.sidebar.radio("Görüntü kaynağı", list(KAYNAKLAR), index=list(KAYNAKLAR).index(ayar["kaynak"]),
                 key="kaynak", format_func=KAYNAKLAR.get,
                 on_change=ayar_kaydet, args=("kaynak",), disabled=kilitli, help=kilit_notu)
if ayar["kaynak"] == "kamera":
    st.sidebar.number_input("Kamera no", 0, 5, int(ayar["cam_index"]), key="cam_index",
                            on_change=ayar_kaydet, args=("cam_index",), disabled=kilitli, help=kilit_notu)
elif ayar["kaynak"] == "ip":
    st.sidebar.text_input("Telefonun yayın adresi", ayar["ip_url"], key="ip_url",
                          placeholder="http://192.168.1.5:8080/video",
                          on_change=ayar_kaydet, args=("ip_url",), disabled=kilitli,
                          help="Telefondaki IP kamera uygulamasının gösterdiği adres. "
                               "IP Webcam (Android): http://IP:8080/video  ·  DroidCam: http://IP:4747/video")
    st.sidebar.caption("Telefon ve bilgisayar aynı Wi-Fi'de olmalı.")
else:
    videolar = video_listesi()
    if videolar:
        if ayar["video"] not in videolar:
            ayar["video"] = videolar[0]
        st.sidebar.selectbox("Video", videolar, index=videolar.index(ayar["video"]), key="video",
                             format_func=os.path.basename, on_change=ayar_kaydet, args=("video",),
                             disabled=kilitli, help=kilit_notu)
    else:
        st.sidebar.caption(f"'{VIDEO_KLASORU}' klasöründe video yok, aşağıdan yükle.")
    yuklenen = st.sidebar.file_uploader("Video yükle", type=["mp4", "avi", "mov", "mkv"], disabled=kilitli)
    if yuklenen is not None:
        hedef = os.path.join(VIDEO_KLASORU, os.path.basename(yuklenen.name))
        if not os.path.exists(hedef) or os.path.getsize(hedef) != yuklenen.size:  # her yenilemede tekrar yazma
            with open(hedef, "wb") as f:
                f.write(yuklenen.getbuffer())
            ayar["video"] = hedef
            st.session_state.pop("video", None)  # seçim kutusu yeni videoyu göstersin
            st.rerun()
st.sidebar.slider("Güven eşiği", 0.1, 0.9, float(ayar["conf"]), 0.05, key="conf",
                  on_change=ayar_kaydet, args=("conf",))
st.sidebar.radio("İhlal yöntemi", ["ortusme", "ayak"], index=0 if ayar["yontem"] == "ortusme" else 1,
                 key="yontem", format_func={"ortusme": "Örtüşme oranı", "ayak": "Ayak noktası"}.get,
                 horizontal=True, on_change=ayar_kaydet, args=("yontem",),
                 help="Örtüşme: hayvan kutusunun belirli bir kısmı bölgeye girince VEYA ayakları "
                      "bölgedeyse uyarır (erken uyarır, içeride duranı da kaçırmaz). "
                      "Ayak noktası: sadece kutunun alt-orta noktası bölgeye girince uyarır (geç ama kamera "
                      "yandan bakıyorsa daha az yanlış alarm).")
if ayar["yontem"] == "ortusme":
    def oran_kaydet():
        ayar["oran"] = st.session_state["oran_yuzde"] / 100

    st.sidebar.slider("Bölgeye girme oranı (%)", 5, 100, int(round(ayar["oran"] * 100)), 5, key="oran_yuzde",
                      on_change=oran_kaydet, help="Hayvan kutusunun en az bu kadarı bölgedeyse ihlal sayılır.")
st.sidebar.slider("Art arda kare sayısı", 1, 15, int(ayar["streak_needed"]), key="streak_needed",
                  on_change=ayar_kaydet, args=("streak_needed",))
st.sidebar.slider("Kayıt bekleme süresi (sn)", 1, 60, int(ayar["cooldown"]), key="cooldown",
                  on_change=ayar_kaydet, args=("cooldown",))
tg_hazir = bildirim.hazir_mi()
st.sidebar.toggle("📱 Telegram bildirimi", value=bool(ayar["telegram"]) and tg_hazir, key="telegram",
                  on_change=ayar_kaydet, args=("telegram",), disabled=not tg_hazir)
if not tg_hazir:
    st.sidebar.caption("Kurmak için: .streamlit/secrets.toml dosyasını doldur.")
elif st.sidebar.button("Deneme mesajı gönder"):
    try:
        bildirim.mesaj_gonder("✅ Evcil Hayvan İzleme: deneme mesajı")
        st.sidebar.success("Gönderildi, telefonuna bak.")
    except Exception as e:
        st.sidebar.error(f"Gönderilemedi: {e}")
st.sidebar.caption("Cihaz: " + ("GPU" if izl.device == 0 else "CPU"))
if izl.backend is not None:
    st.sidebar.caption(f"Kamera arka ucu: {izl.backend}")

# Telefondan erişim bilgisi
st.sidebar.divider()
if st.get_option("server.address") == "0.0.0.0":
    ip = yerel_ip()
    port = st.get_option("server.port")
    st.sidebar.markdown(f"📱 **Telefondan aç:**  \n`http://{ip}:{port}`" if ip else "📱 Ağ adresi bulunamadı.")
    if not panel_sifresi():
        st.sidebar.warning("Panel şifresiz! Aynı Wi-Fi'deki herkes kamerayı görebilir. "
                           "secrets.toml'a [panel] sifre ekle.")
else:
    st.sidebar.caption("📱 Telefondan erişim kapalı. Açmak için:  \n"
                       "`streamlit run app.py --server.address 0.0.0.0`")

st.title("🐾 Evcil Hayvan İzleme ve Yasak Bölge İhlal Tespiti")
tab_live, tab_zone, tab_pet, tab_hist, tab_stat = st.tabs(
    ["Canlı Görüntü", "Bölgeler", "Hayvanlarım", "İhlal Geçmişi", "İstatistikler"])

with tab_live:
    status_slot = st.empty()
    frame_slot = st.empty()

with tab_zone:
    zone_editor(int(ayar["cam_index"]))

with tab_hist:
    hist_slot = st.empty()
    hist_slot.dataframe(history_df(), use_container_width=True)

with tab_pet:
    hayvanlarim_sekmesi()

with tab_stat:
    istatistik_sekmesi()

# ---------- Canlı döngü ----------
# Bu sayfa sadece işçinin son karesini gösterir; kamera/YOLO/kayıt işçide.
if izl.calisiyor:
    son_kare, son_sayac = None, izl.kayit_sayaci
    while izl.calisiyor:
        kare = izl.kare
        if kare is not None and kare is not son_kare:
            if izl.ihlal:
                status_slot.error("🚨 YASAK BÖLGE İHLALİ: " + ", ".join(sorted(izl.ihlal)))
            else:
                status_slot.success("✅ Her şey normal")
            # JPEG: PNG'ye göre çok daha küçük, telefonda/Wi-Fi'de akıcı
            frame_slot.image(kare, channels="BGR", output_format="JPEG", use_container_width=True)
            son_kare = kare
        if izl.kayit_sayaci != son_sayac:  # yeni ihlal kaydedildi -> geçmişi yenile
            son_sayac = izl.kayit_sayaci
            hist_slot.dataframe(history_df(), use_container_width=True)
        time.sleep(1 / EKRAN_FPS)
    st.rerun()  # izleme başka bir cihazdan durdurulduysa butonları güncelle
elif izl.hata:
    status_slot.error(izl.hata)
else:
    status_slot.info("Soldaki menüden izlemeyi başlat.")
