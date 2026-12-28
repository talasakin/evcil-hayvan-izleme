import hmac
import io
import os
import socket
import time
from datetime import time as dtime
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import segno
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates
from ultralytics import YOLO

import bildirim
from ayarlar import AyarHatasi, secrets_oku
from db import init_db, get_violations, log_violation
import tanima
from istatistik import istatistik_sekmesi
from izleyici import (HAZIR_MODEL, KALICI_AYARLAR, VIDEO_KLASORU, Izleyici, hayvan_siniflari, ip_kamera_ac,
                      kareyi_isle, open_camera)
from zones import load_zones, save_zones, draw_zones, hours_text

st.set_page_config(page_title="Evcil Hayvan İzleme", page_icon="🐾", layout="wide")
st.markdown("<style>@media (max-width: 640px) { h1 { font-size: 1.6rem !important; } }</style>",
            unsafe_allow_html=True)
init_db()
os.makedirs("snapshots", exist_ok=True)

EDITOR_MAX_W = 800
EKRAN_FPS = 15
TEST_MAX_W = 1280
VIDEO_UZANTILARI = ["mp4", "mov", "avi", "mkv", "webm", "m4v", "3gp"]


@st.cache_resource
def get_izleyici():
    return Izleyici()


def panel_sifresi():
    try:
        return str(secrets_oku().get("panel", {}).get("sifre", "")).strip()
    except AyarHatasi as e:
        st.error(str(e))
        st.stop()


def sifre_kontrol():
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
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return None


def history_df():
    rows = get_violations(50)
    df = pd.DataFrame(rows, columns=["Zaman", "Hayvan", "Tür", "Güven", "Bölge", "Fotoğraf"])
    df["Hayvan"] = df["Hayvan"].fillna("-")
    df["Tür"] = df["Tür"].map(lambda t: {"cat": "Kedi", "dog": "Köpek"}.get(t, t))
    return df


def model_listesi():
    egitilmis = sorted(p.as_posix() for p in Path(".").glob("deneyler*/*/weights/best.pt"))
    return egitilmis or [HAZIR_MODEL]


def model_adi(yol):
    if yol == HAZIR_MODEL:
        return "Hazır model (COCO)"
    deney = Path(yol).parent.parent.name
    on_ek = "Roboflow artırımlı" if "roboflow" in yol else "Eğitilmiş"
    return f"{on_ek}: " + {"donuk": "backbone dondurulmuş", "tam": "tam fine-tune",
                           "sifirdan": "sıfırdan"}.get(deney, deney)


def hayvanlarim_sekmesi():
    ss = st.session_state
    ss.setdefault("pet_yukleme_no", 0)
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
                  if p.suffix.lower().lstrip(".") in VIDEO_UZANTILARI)


def video_kaydet(yuklenen):
    izl = get_izleyici()
    calisiyordu = izl.calisiyor
    if calisiyordu:
        izl.durdur()
    hedef = (Path(VIDEO_KLASORU) / os.path.basename(yuklenen.name)).as_posix()
    with open(hedef, "wb") as f:
        f.write(yuklenen.getvalue())
    izl.ayar["video"] = hedef
    izl.kalici_kaydet()
    if calisiyordu:
        izl.baslat()


def grab_frame(idx):
    izl = get_izleyici()
    if izl.calisiyor:
        return None if izl.ham_kare is None else izl.ham_kare.copy()
    if izl.ayar["kaynak"] == "ip":
        cap = ip_kamera_ac(izl.ayar["ip_url"])
        if cap is None:
            return None
        ok, frame = cap.read()
        cap.release()
        return frame if ok else None
    if izl.ayar["kaynak"] == "video":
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
    ss = st.session_state
    click = ss.get("zone_click")
    if not click or click.get("unix_time") == ss.get("last_click"):
        return
    ss.last_click = click.get("unix_time")
    W, H = ss.canvas_size
    sx, sy = W / click["width"], H / click["height"]
    ss.draft.append([int(click["x"] * sx), int(click["y"] * sy)])


def zone_editor(cam_index):
    ss = st.session_state
    ss.setdefault("draft", [])
    ss.setdefault("bg", None)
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


@st.cache_resource
def test_modeli(yol):
    model = YOLO(yol)
    return model, hayvan_siniflari(model.names)


@st.cache_resource
def test_taniyici():
    return tanima.Taniyici()


def foto_oku(dosya):
    img = cv2.imdecode(np.frombuffer(dosya.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if w > TEST_MAX_W:
        img = cv2.resize(img, (TEST_MAX_W, int(h * TEST_MAX_W / w)), interpolation=cv2.INTER_AREA)
    return img


def test_nokta_ekle(anahtar, boyut):
    ss = st.session_state
    click = ss.get(f"tik_{anahtar}")
    if not click or click.get("unix_time") == ss.get(f"son_tik_{anahtar}"):
        return
    ss[f"son_tik_{anahtar}"] = click.get("unix_time")
    W, H = boyut
    ss.setdefault(f"taslak_{anahtar}", []).append(
        [int(click["x"] * W / click["width"]), int(click["y"] * H / click["height"])])


def foto_test_sekmesi():
    ss = st.session_state
    st.caption("Bilgisayardan veya telefondan fotoğraf yükle; sistem kenar çubuğundaki model ve ayarlarla "
               "(güven eşiği, ihlal yöntemi, bölgeye girme oranı) fotoğrafı inceler. Tek fotoğrafta "
               "'art arda kare' ve 'bekleme süresi' kuralları uygulanmaz.")
    dosyalar = st.file_uploader("Fotoğraf yükle", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                accept_multiple_files=True, key="test_dosyalari")
    if not dosyalar:
        st.info("Başlamak için bir veya birkaç fotoğraf yükle. Telefondan açtıysan kameradan da çekebilirsin.")
        return

    sira = 0
    if len(dosyalar) > 1:
        sira = st.selectbox("İncelenecek fotoğraf", range(len(dosyalar)), format_func=lambda i: dosyalar[i].name)
    dosya = dosyalar[sira]
    img = foto_oku(dosya)
    if img is None:
        st.error(f"'{dosya.name}' okunamadı. JPG veya PNG bir fotoğraf yükle.")
        return
    H, W = img.shape[:2]
    anahtar = f"{dosya.name}_{dosya.size}"

    mod = st.radio("Yasak bölge", ["ciz", "kayitli", "yok"], horizontal=True, key="test_bolge_modu",
                   format_func={"ciz": "✏️ Bu fotoğrafa bölge çiz", "kayitli": "📐 Kayıtlı bölgeleri kullan",
                                "yok": "Bölge yok (sadece tespit)"}.get)
    taslak = ss.setdefault(f"taslak_{anahtar}", [])
    if mod == "ciz":
        zones = [{"name": "Test bolgesi", "points": taslak, "frame_size": [W, H],
                  "enabled": True, "hours": None}] if len(taslak) >= 3 else []
    elif mod == "kayitli":
        zones = load_zones()
        st.caption("Kayıtlı bölgeler kameranın görüntüsüne göre çizildi; bu fotoğrafın açısı farklıysa "
                   "bölge doğru yere denk gelmeyebilir. O durumda bu fotoğrafa yeni bölge çiz.")
    else:
        zones = []

    model, siniflar = test_modeli(ayar["model"])
    sonuc = img.copy()
    violated, hit, tespitler = kareyi_isle(model, siniflar, sonuc, zones, dict(ayar), izl.device)

    if mod == "ciz":
        sol, sag = st.columns(2)
        with sol:
            st.markdown("**1) Bölgeyi çiz:** fotoğrafa tıklayarak köşeleri sırayla işaretle (en az 3 nokta).")
            tuval = img.copy()
            pts = np.array(taslak, np.int32)
            if len(pts):
                cv2.polylines(tuval, [pts], len(pts) >= 3, (0, 255, 255), 2)
                for p in pts:
                    cv2.circle(tuval, tuple(int(v) for v in p), 5, (0, 255, 255), -1)
            streamlit_image_coordinates(cv2.cvtColor(tuval, cv2.COLOR_BGR2RGB), key=f"tik_{anahtar}",
                                        use_column_width="always", cursor="crosshair",
                                        on_click=partial(test_nokta_ekle, anahtar, (W, H)))
            b1, b2 = st.columns(2)
            if b1.button("↩️ Son noktayı sil", disabled=not taslak, key="test_geri"):
                taslak.pop()
                st.rerun()
            if b2.button("🗑️ Temizle", disabled=not taslak, key="test_temizle"):
                taslak.clear()
                st.rerun()
        kutu = sag
    else:
        kutu = st.container()

    with kutu:
        st.markdown("**Sonuç**" if mod != "ciz" else "**2) Sonuç**")
        if violated:
            st.error("🚨 YASAK BÖLGE İHLALİ: " + ", ".join(sorted(violated)))
        elif tespitler:
            st.success(f"✅ {len(tespitler)} hayvan bulundu, yasak bölgede değil."
                       + (" (Önce bölge çiz.)" if mod == "ciz" and not zones else ""))
        else:
            st.info("Bu fotoğrafta kedi veya köpek bulunamadı (güven eşiği: "
                    f"{ayar['conf']:.2f}). Eşiği düşürüp tekrar deneyebilirsin.")
        st.image(sonuc, channels="BGR", use_container_width=True)

        if tespitler:
            tablo = pd.DataFrame([{
                "Tür": {"cat": "Kedi", "dog": "Köpek"}.get(t["tur"], t["tur"]),
                "Güven": round(t["guven"], 2),
                "Bölgede kalan": "-" if t["oran"] is None or not zones else f"%{t['oran'] * 100:.0f}",
                "İhlal edilen bölge": ", ".join(t["bolgeler"]) or "-",
            } for t in tespitler])
            st.dataframe(tablo, hide_index=True, use_container_width=True)

        ad = None
        if hit and tanima.kayitlari_oku():
            ad, benzerlik = test_taniyici().tani(tanima.kirp(img, hit[3]), tur=hit[0])
            st.write(f"🐾 Tanınan hayvan: **{ad}** (benzerlik {benzerlik:.2f})")

        if hit and st.button("💾 Bu ihlali geçmişe kaydet", key="test_kaydet",
                             help="Fotoğraf snapshots/ klasörüne, kayıt veritabanına yazılır; "
                                  "Telegram açıksa bildirim de gönderilir."):
            yol = f"snapshots/test_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(yol, sonuc)
            log_violation(hit[0], hit[1], hit[2], yol, pet_name=ad)
            if ayar["telegram"] and bildirim.hazir_mi():
                bildirim.ihlal_bildir(hit[0], hit[1], hit[2], yol, time.strftime("%d.%m.%Y %H:%M:%S"), ad)
            st.success("Kaydedildi. İhlal Geçmişi ve İstatistikler sekmelerinde görünür.")


def telefon_qr(adres):
    buf = io.BytesIO()
    segno.make(adres, error="m").save(buf, kind="png", scale=6, border=2)
    return buf.getvalue()


sifre_kontrol()
izl = get_izleyici()
ayar = izl.ayar


def ayar_kaydet(ad):
    ayar[ad] = st.session_state[ad]
    if ad in KALICI_AYARLAR:
        izl.kalici_kaydet()


st.sidebar.title("Ayarlar")
if st.sidebar.button("⏹ İzlemeyi durdur" if izl.calisiyor else "▶ İzlemeyi başlat", key="baslat_durdur",
                     type="secondary" if izl.calisiyor else "primary", use_container_width=True):
    if izl.calisiyor:
        izl.durdur()
    else:
        izl.baslat()
        time.sleep(1)
    st.rerun()

kilitli = izl.calisiyor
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
    if videolar and ayar["video"] not in videolar:
        ayar["video"] = videolar[0]
    st.session_state.setdefault("video_yukleme_no", 0)
    yuklenen = st.sidebar.file_uploader("Kendi videonu yükle", type=VIDEO_UZANTILARI,
                                        key=f"video_dosyasi_{st.session_state.video_yukleme_no}")
    if yuklenen is not None:
        video_kaydet(yuklenen)
        st.session_state.video_yukleme_no += 1
        st.session_state.video_mesaj = f"'{os.path.basename(yuklenen.name)}' yüklendi ve seçildi."
        st.rerun()
    if st.session_state.get("video_mesaj"):
        st.sidebar.success(st.session_state.pop("video_mesaj"))
    elif videolar:
        st.sidebar.caption(f"Seçili video: {os.path.basename(ayar['video'])}")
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
                      on_change=oran_kaydet)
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
if izl.backend is not None:
    st.sidebar.caption(f"Kamera arka ucu: {izl.backend}")

if st.get_option("server.address") == "0.0.0.0":
    st.sidebar.divider()
    ip = yerel_ip()
    port = st.get_option("server.port")
    if ip:
        adres = f"http://{ip}:{port}"
        st.sidebar.markdown(f"📱 **Telefondan aç:** telefonun kamerasıyla kodu okut  \n`{adres}`")
        st.sidebar.image(telefon_qr(adres), width=170)
        st.sidebar.caption("Telefon bilgisayarla aynı Wi-Fi'de olmalı. Tarayıcı menüsünden "
                           "\"Ana ekrana ekle\" dersen uygulama gibi açılır.")
    else:
        st.sidebar.markdown("📱 Ağ adresi bulunamadı (bilgisayar Wi-Fi'ye bağlı mı?).")
    if not panel_sifresi():
        st.sidebar.warning("Panel şifresiz! Aynı Wi-Fi'deki herkes kamerayı görebilir. "
                           "secrets.toml'a [panel] sifre ekle.")

st.title("🐾 Evcil Hayvan İzleme ve Yasak Bölge İhlal Tespiti")
tab_live, tab_zone, tab_test, tab_pet, tab_hist, tab_stat = st.tabs(
    ["Canlı Görüntü", "Bölgeler", "Fotoğrafla Test", "Hayvanlarım", "İhlal Geçmişi", "İstatistikler"])

with tab_live:
    status_slot = st.empty()
    frame_slot = st.empty()

with tab_zone:
    zone_editor(int(ayar["cam_index"]))

with tab_hist:
    hist_slot = st.empty()
    hist_slot.dataframe(history_df(), use_container_width=True)

with tab_test:
    foto_test_sekmesi()

with tab_pet:
    hayvanlarim_sekmesi()

with tab_stat:
    istatistik_sekmesi()

if izl.calisiyor:
    son_kare, son_sayac = None, izl.kayit_sayaci
    while izl.calisiyor:
        kare = izl.kare
        if kare is not None and kare is not son_kare:
            if izl.ihlal:
                status_slot.error("🚨 YASAK BÖLGE İHLALİ: " + ", ".join(sorted(izl.ihlal)))
            else:
                status_slot.success("✅ Her şey normal")
            frame_slot.image(kare, channels="BGR", output_format="JPEG", use_container_width=True)
            son_kare = kare
        if izl.kayit_sayaci != son_sayac:
            son_sayac = izl.kayit_sayaci
            hist_slot.dataframe(history_df(), use_container_width=True)
        time.sleep(1 / EKRAN_FPS)
    st.rerun()
elif izl.hata:
    status_slot.error(izl.hata)
else:
    status_slot.info("Soldaki menüden izlemeyi başlat.")
