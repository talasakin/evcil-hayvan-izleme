"""Panelin "İstatistikler" sekmesi: özet kutucuklar, günlük ihlal, saat ısı haritası, bölge dağılımı."""
from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from db import get_all_violations

MAVI = "#2a78d6"  # tek seri rengi
# Isı haritası: tek renk (mavi), açıktan koyuya = az'dan çok'a
ISI_RAMPASI = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
GUNLER = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
HAYVAN_TR = {"cat": "Kedi", "dog": "Köpek"}
ARALIKLAR = {"Son 7 gün": 7, "Son 30 gün": 30, "Son 90 gün": 90, "Tümü": None}


TANIMSIZ = "Tanımsız"  # hayvan tanıma eklenmeden önceki / kayıtlı hayvan yokken olan ihlaller


def veriyi_hazirla():
    df = pd.DataFrame(get_all_violations(), columns=["zaman", "hayvan", "guven", "bolge", "ad"])
    df["zaman"] = pd.to_datetime(df["zaman"])
    df["hayvan"] = df["hayvan"].map(lambda h: HAYVAN_TR.get(h, h))
    df["ad"] = df["ad"].fillna(TANIMSIZ)
    return df


def hayvan_grafigi(df):
    """Hangi hayvan kaç ihlal yaptı? (+ en çok girdiği bölge ve saat, fareyle üstüne gelince)"""
    satirlar = []
    for ad, g in df.groupby("ad"):
        bolgeler = g["bolge"].fillna("?").str.split(", ").explode().value_counts()
        saat = int(g["zaman"].dt.hour.mode()[0])
        satirlar.append({"Hayvan": ad, "Tür": g["hayvan"].mode()[0], "İhlal": len(g),
                         "En çok bölge": bolgeler.index[0], "En yoğun saat": f"{saat:02d}:00"})
    t = pd.DataFrame(satirlar)
    taban = alt.Chart(t).encode(y=alt.Y("Hayvan:N", sort="-x", title=None,
                                        axis=alt.Axis(labelOverlap=False, labelLimit=200)))
    cubuk = taban.mark_bar(color=MAVI, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        x=alt.X("İhlal:Q", title="İhlal sayısı", axis=alt.Axis(tickMinStep=1)),
        tooltip=["Hayvan:N", "Tür:N", "İhlal:Q", "En çok bölge:N", "En yoğun saat:N"])
    etiket = taban.mark_text(align="left", dx=4).encode(x="İhlal:Q", text="İhlal:Q")
    return (cubuk + etiket).properties(height=max(150, 50 * len(t))), t


def gunluk_grafik(df, gun_sayisi):
    bas = (df["zaman"].min().normalize() if gun_sayisi is None
           else pd.Timestamp(datetime.now().date() - timedelta(days=gun_sayisi - 1)))
    tum_gunler = pd.date_range(bas, pd.Timestamp(datetime.now().date()), freq="D")
    tablo = (df.assign(gun=df["zaman"].dt.normalize())
               .pivot_table(index="gun", columns="hayvan", values="guven", aggfunc="count", fill_value=0)
               .reindex(tum_gunler, fill_value=0))  # ihlal olmayan günler de 0 olarak görünsün
    for h in ("Kedi", "Köpek"):
        if h not in tablo:
            tablo[h] = 0
    tablo["Toplam"] = tablo["Kedi"] + tablo["Köpek"]
    tablo = tablo.rename_axis("Gün").reset_index()

    return alt.Chart(tablo).mark_bar(color=MAVI, cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                     width=alt.RelativeBandSize(0.8)).encode(  # her gün bir dolu çubuk
        x=alt.X("yearmonthdate(Gün):T", title=None, axis=alt.Axis(format="%d.%m", labelAngle=0, grid=False)),
        y=alt.Y("Toplam:Q", title="İhlal sayısı", axis=alt.Axis(tickMinStep=1)),
        tooltip=[alt.Tooltip("yearmonthdate(Gün):T", title="Gün", format="%d.%m.%Y"),
                 "Toplam:Q", "Kedi:Q", "Köpek:Q"],
    ).properties(height=260)


def isi_haritasi(df):
    sayim = (df.assign(Gün=df["zaman"].dt.dayofweek.map(lambda i: GUNLER[i]), Saat=df["zaman"].dt.hour)
               .groupby(["Gün", "Saat"]).size().rename("İhlal").reset_index())
    # 7 gün x 24 saatin hepsi görünsün (boş hücreler 0)
    izgara = pd.MultiIndex.from_product([GUNLER, range(24)], names=["Gün", "Saat"]).to_frame(index=False)
    sayim = izgara.merge(sayim, how="left").fillna({"İhlal": 0})

    return alt.Chart(sayim).mark_rect(stroke="white", strokeWidth=2, cornerRadius=2).encode(
        x=alt.X("Saat:O", title="Saat", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Gün:O", title=None, sort=GUNLER),
        color=alt.Color("İhlal:Q", title="İhlal", scale=alt.Scale(range=ISI_RAMPASI)),
        tooltip=["Gün:N", alt.Tooltip("Saat:O", title="Saat"), "İhlal:Q"],
    ).properties(height=230)


def bolge_grafigi(df):
    # Bir kayıt birden fazla bölgede olabilir ("Mutfak, Koltuk") -> ayır
    b = df["bolge"].fillna("?").str.split(", ").explode().value_counts().rename_axis("Bölge").reset_index(name="İhlal")
    taban = alt.Chart(b).encode(y=alt.Y("Bölge:N", sort="-x", title=None,
                                        axis=alt.Axis(labelOverlap=False, labelLimit=200)))  # tüm adlar görünsün
    cubuk = taban.mark_bar(color=MAVI, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        x=alt.X("İhlal:Q", title="İhlal sayısı", axis=alt.Axis(tickMinStep=1)),
        tooltip=["Bölge:N", "İhlal:Q"])
    etiket = taban.mark_text(align="left", dx=4).encode(x="İhlal:Q", text="İhlal:Q")
    return (cubuk + etiket).properties(height=max(150, 50 * len(b)))


def istatistik_sekmesi():
    df = veriyi_hazirla()
    if df.empty:
        st.info("Henüz ihlal kaydı yok. Kayıtlar geldikçe grafikler burada görünecek.")
        return

    f1, f2 = st.columns([3, 2])
    with f1:
        secim = st.segmented_control("Zaman aralığı", list(ARALIKLAR), default="Son 30 gün")
    adlar = sorted(df["ad"].unique(), key=lambda a: (a == TANIMSIZ, a))
    with f2:
        hayvan_secim = st.selectbox("Hayvan", ["Tümü"] + adlar) if len(adlar) > 1 else "Tümü"
    gun_sayisi = ARALIKLAR.get(secim or "Son 30 gün")
    if gun_sayisi:
        df = df[df["zaman"] >= pd.Timestamp(datetime.now().date() - timedelta(days=gun_sayisi - 1))]
    if df.empty:
        st.info("Bu aralıkta ihlal yok.")
        return

    # Hayvanlara göre karşılaştırma (filtre uygulanmadan önce: hepsi yan yana görünsün)
    if (df["ad"] != TANIMSIZ).any():
        st.subheader("Hangi hayvan en çok ihlal yaptı?")
        grafik, ozet = hayvan_grafigi(df)
        st.altair_chart(grafik, use_container_width=True)
        bilinen = ozet[ozet["Hayvan"] != TANIMSIZ].sort_values("İhlal", ascending=False)
        if len(bilinen):
            b = bilinen.iloc[0]
            st.caption(f"🏆 En çok ihlal: **{b['Hayvan']}** ({b['İhlal']} kez). "
                       f"En çok **{b['En çok bölge']}** bölgesine, en sık **{b['En yoğun saat']}** civarında giriyor.")

    if hayvan_secim != "Tümü":
        df = df[df["ad"] == hayvan_secim]
        st.markdown(f"#### {hayvan_secim} için ayrıntılar")

    bugun = pd.Timestamp(datetime.now().date())
    en_cok = df["bolge"].fillna("?").str.split(", ").explode().value_counts()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Toplam ihlal", len(df))
    k2.metric("Bugün", int((df["zaman"] >= bugun).sum()))
    k3.metric(f"En çok ihlal olan bölge ({en_cok.iloc[0]} kez)", en_cok.index[0])
    yogun_saat = df["zaman"].dt.hour.mode()[0]
    k4.metric("En yoğun saat", f"{yogun_saat:02d}:00–{(yogun_saat + 1) % 24:02d}:00")

    st.subheader("Günlük ihlal sayısı")
    st.altair_chart(gunluk_grafik(df, gun_sayisi), use_container_width=True)

    sol, sag = st.columns([3, 2])
    with sol:
        st.subheader("Hangi gün ve saatte?")
        st.altair_chart(isi_haritasi(df), use_container_width=True)
    with sag:
        st.subheader("Bölgelere göre")
        st.altair_chart(bolge_grafigi(df), use_container_width=True)

    with st.expander("Tablo görünümü"):
        t = df.sort_values("zaman", ascending=False).rename(
            columns={"zaman": "Zaman", "ad": "Hayvan", "hayvan": "Tür", "guven": "Güven", "bolge": "Bölge"})
        st.dataframe(t, use_container_width=True, hide_index=True)
