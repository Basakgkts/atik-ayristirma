import os
import hashlib
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

# ============================================================
# 1. SAYFA AYARLARI
# ============================================================

st.set_page_config(
    page_title="YeşilZekâ | Akıllı Atık Ayrıştırma",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "model.keras"
IMG_SIZE = (224, 224)

# model.keras dosyasının TrashNet sınıf sırası
SINIFLAR = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

TURKCE_ISIMLER = {
    "cardboard": "Karton",
    "glass": "Cam",
    "metal": "Metal",
    "paper": "Kağıt",
    "plastic": "Plastik",
    "trash": "Genel Çöp",
}

YONLENDIRMELER = {
    "Karton": {
        "ikon": "📦",
        "renk": "#b58a55",
        "aciklama": "Temiz ve kuru kartonları kâğıt-karton geri dönüşüm kutusuna bırakınız.",
    },
    "Cam": {
        "ikon": "🍾",
        "renk": "#29965a",
        "aciklama": "Cam atıkları cam kumbarasına bırakınız. Kırık camları güvenli şekilde taşıyınız.",
    },
    "Metal": {
        "ikon": "🥫",
        "renk": "#e68a22",
        "aciklama": "Metal ambalajları metal geri dönüşüm kutusuna bırakınız.",
    },
    "Kağıt": {
        "ikon": "📄",
        "renk": "#d4a900",
        "aciklama": "Temiz ve kuru kâğıtları kâğıt geri dönüşüm kutusuna bırakınız.",
    },
    "Plastik": {
        "ikon": "🧴",
        "renk": "#2686d9",
        "aciklama": "Plastik ambalajları plastik geri dönüşüm kutusuna bırakınız.",
    },
    "Genel Çöp": {
        "ikon": "🗑️",
        "renk": "#66727c",
        "aciklama": "Bu sınıfa giren atıkları yerel atık toplama kurallarına göre bertaraf ediniz.",
    },
}

# ============================================================
# 2. TASARIM
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --forest: #174b3a;
    --deep: #0b332a;
    --leaf: #21875a;
    --mint: #e8f5e9;
    --soft: #f5f9f4;
    --ink: #203d32;
    --muted: #678074;
    --line: #dce9dd;
}

.stApp {
    background:
        radial-gradient(circle at 90% 0%, rgba(207,238,213,.45), transparent 26rem),
        #f5f9f4;
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #123f32 0%, #092f29 100%);
}

[data-testid="stSidebar"] * {
    color: #f1fff3;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: var(--forest);
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
}

.hero {
    padding: 35px;
    border-radius: 25px;
    border: 1px solid #d4e8d5;
    background: linear-gradient(115deg, #e6f5e5, #f1f8e9 48%, #e0f1e8);
    margin-bottom: 22px;
}

.hero-kicker {
    color: #258255;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
}

.hero-title {
    color: #164b37;
    font-family: 'Manrope', sans-serif;
    font-size: clamp(30px, 3.3vw, 46px);
    font-weight: 800;
    margin: 12px 0;
}

.hero-subtitle {
    color: #4e6f5d;
    font-size: 15px;
    line-height: 1.7;
    max-width: 760px;
}

.panel {
    background: white;
    border: 1px solid var(--line);
    border-radius: 19px;
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: 0 7px 24px rgba(32,77,48,.045);
}

.category-card {
    background: white;
    border: 1px solid #e0ebdf;
    border-radius: 15px;
    padding: 15px 5px;
    text-align: center;
    min-height: 100px;
}

.category-icon {
    font-size: 27px;
}

.category-name {
    font-size: 12px;
    font-weight: 700;
    margin-top: 7px;
    color: #315843;
}

.result-card {
    background: white;
    border: 1px solid #e0ebe0;
    border-radius: 15px;
    padding: 17px;
    margin: 10px 0;
}

.muted {
    color: #678074;
    font-size: 13px;
    line-height: 1.6;
}

.tip-box {
    background: #f0f8ef;
    border: 1px solid #d8ead6;
    border-radius: 14px;
    padding: 14px;
    color: #42664d;
    font-size: 13px;
}

[data-testid="stMetric"] {
    background: white;
    padding: 17px;
    border: 1px solid var(--line);
    border-radius: 16px;
}

.stButton > button {
    border-radius: 12px;
    min-height: 42px;
    font-weight: 700;
    border: 1px solid #d7e7d8;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg,#2e995f,#187448);
    color: white;
    border: 0;
}

[data-testid="stFileUploader"] {
    background: #fbfefb;
    border: 2px dashed #b8d7b8;
    border-radius: 15px;
    padding: 12px;
}

.footer {
    background: linear-gradient(100deg,#123f32,#0a3029);
    color: #e9f8eb;
    border-radius: 16px;
    padding: 17px;
    text-align: center;
    font-size: 12px;
    margin-top: 25px;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 3. MODELİ YÜKLE
# ============================================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None

    return tf.keras.models.load_model(MODEL_PATH, compile=False)


# ============================================================
# 4. OTURUM VERİLERİ
# ============================================================

if "gecmis" not in st.session_state:
    st.session_state.gecmis = []

if "sayilan_gorseller" not in st.session_state:
    st.session_state.sayilan_gorseller = set()

if "istatistikler" not in st.session_state:
    st.session_state.istatistikler = {
        isim: 0 for isim in TURKCE_ISIMLER.values()
    }

if "kamera_acik" not in st.session_state:
    st.session_state.kamera_acik = False


# ============================================================
# 5. GÖRSEL İŞLEME VE TAHMİN
# ============================================================

def image_hash(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def predict_image(image):
    model = load_model()

    if model is None:
        raise FileNotFoundError(
            "model.keras dosyası bulunamadı."
        )

    image = image.convert("RGB")
    resized = image.resize(IMG_SIZE)

    image_array = np.array(
        resized,
        dtype=np.float32
    )

    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(
        image_array,
        verbose=0
    )

    scores = predictions[0]

    if len(scores) != len(SINIFLAR):
        raise ValueError(
            "Modelin çıktı sayısı 6 değil. "
            "Sınıf eşleştirmesi kontrol edilmeli."
        )

    results = []

    for index, score in enumerate(scores):
        english_name = SINIFLAR[index]
        turkish_name = TURKCE_ISIMLER[english_name]

        results.append({
            "isim": turkish_name,
            "guven": float(score) * 100,
        })

    results.sort(
        key=lambda x: x["guven"],
        reverse=True
    )

    return results


# ============================================================
# 6. ANALİZ EKRANI
# ============================================================

def render_analysis(image, source):
    try:
        with st.spinner("🌱 YeşilZekâ görseli analiz ediyor..."):
            results = predict_image(image)

        best = results[0]
        label = best["isim"]
        confidence = best["guven"]

        info = YONLENDIRMELER[label]

        digest = image_hash(image)

        if digest not in st.session_state.sayilan_gorseller:
            st.session_state.sayilan_gorseller.add(digest)

            st.session_state.istatistikler[label] += 1

            st.session_state.gecmis.append({
                "Tarih": datetime.now().strftime(
                    "%d.%m.%Y %H:%M"
                ),
                "Kaynak": source,
                "Atık Türü": label,
                "Güven (%)": round(confidence, 1),
            })

        st.markdown("---")
        st.markdown("## 🔍 Analiz Sonucu")

        original_col, result_col = st.columns(2)

        with original_col:
            st.markdown("#### 🖼️ Yüklenen Görsel")
            st.image(image, use_container_width=True)

        with result_col:
            st.markdown("#### 🧠 Yapay Zekâ Tahmini")

            st.markdown(
                f"""
                <div class="result-card"
                     style="border-left:6px solid {info['renk']};">
                    <div style="font-size:35px;">
                        {info['ikon']}
                    </div>
                    <h2 style="margin:5px 0;">
                        {label}
                    </h2>
                    <p style="color:#678074;">
                        Model güven skoru: %{confidence:.1f}
                    </p>
                    <div style="
                        background:{info['renk']};
                        color:white;
                        padding:12px;
                        border-radius:10px;
                        font-weight:700;">
                        {info['aciklama']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("### 📊 Diğer tahminler")

        for item in results:
            st.write(
                f"**{item['isim']}** — %{item['guven']:.1f}"
            )
            st.progress(
                min(max(item["guven"] / 100, 0), 1)
            )

        if confidence < 50:
            st.warning(
                "Modelin güven skoru düşük. "
                "Daha net, aydınlık ve yakın bir fotoğraf deneyebilirsiniz."
            )

        st.caption(
            "Modelin güven skoru, tahmin olasılığıdır; "
            "tek başına gerçek dünya doğruluk oranını göstermez."
        )

    except FileNotFoundError as exc:
        st.error(str(exc))

    except Exception as exc:
        st.error(f"Analiz sırasında hata oluştu: {exc}")


# ============================================================
# 7. SOL MENÜ
# ============================================================

with st.sidebar:
    st.markdown("# ♻️ YeşilZekâ")
    st.caption("Akıllı Atık Ayrıştırma")
    st.markdown("---")

    page = st.radio(
        "NAVİGASYON",
        [
            "🏡 Ana Sayfa",
            "📸 Canlı Kamera",
            "📁 Fotoğraf Analizi",
            "📊 İstatistikler",
            "🌱 Atık Rehberi",
        ]
    )

    st.markdown("---")

    if st.button(
        "🧹 İstatistikleri Sıfırla",
        use_container_width=True
    ):
        st.session_state.gecmis = []
        st.session_state.sayilan_gorseller = set()
        st.session_state.istatistikler = {
            isim: 0 for isim in TURKCE_ISIMLER.values()
        }
        st.rerun()

    st.markdown("---")
    st.caption("🌿 Her atığın doğru bir yeri var.")


# ============================================================
# 8. ÜST BANNER
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-kicker">
        🌿 DAHA TEMİZ BİR GELECEK İÇİN
    </div>
    <div class="hero-title">
        Atığını Tanı, Geleceği Koru.
    </div>
    <div class="hero-subtitle">
        Yapay zekâ ile atıklarını tanı, doğru ayrıştırma
        önerilerini öğren ve geri dönüşüm yolculuğunu takip et.
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 9. KATEGORİLER
# ============================================================

st.markdown("#### 🌈 Tanıyabildiğimiz Atık Türleri")

icons = {
    "Karton": "📦",
    "Cam": "🍾",
    "Metal": "🥫",
    "Kağıt": "📄",
    "Plastik": "🧴",
    "Genel Çöp": "🗑️",
}

columns = st.columns(6)

for col, (name, icon) in zip(columns, icons.items()):
    with col:
        st.markdown(
            f"""
            <div class="category-card">
                <div class="category-icon">{icon}</div>
                <div class="category-name">{name}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.write("")


# ============================================================
# 10. ANA SAYFA
# ============================================================

if page == "🏡 Ana Sayfa":

    left, right = st.columns([1.05, 0.95])

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)

        st.markdown("### 🌱 Analize Başla")
        st.write(
            "Bir fotoğraf yükleyerek atık sınıflandırma "
            "işlemine başlayabilirsin."
        )

        uploaded = st.file_uploader(
            "Fotoğraf seç",
            type=["jpg", "jpeg", "png"],
            key="home_upload"
        )

        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            render_analysis(image, "Ana Sayfa")

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)

        st.markdown("### 🍃 Nasıl Çalışır?")

        steps = [
            ("01", "Fotoğrafını seç", "Kameradan veya bilgisayarından görsel yükle."),
            ("02", "Yapay zekâ analiz etsin", "Model görseli altı atık sınıfından biriyle eşleştirir."),
            ("03", "Öneriyi incele", "Atık türünü ve ayrıştırma önerisini görüntüle."),
            ("04", "İlerlemeni takip et", "İstatistikler bölümünden analiz geçmişini incele."),
        ]

        for number, title, desc in steps:
            st.markdown(
                f"""
                <div style="display:flex;gap:13px;margin:18px 0;">
                    <div style="
                        min-width:38px;height:38px;
                        border-radius:12px;
                        background:#e3f3e3;
                        color:#24774a;
                        display:flex;
                        align-items:center;
                        justify-content:center;
                        font-weight:800;">
                        {number}
                    </div>
                    <div>
                        <b style="color:#234b37;">{title}</b>
                        <div class="muted">{desc}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown(
            '<div class="tip-box">💡 Daha iyi sonuç için atığı '
            'iyi aydınlatılmış ortamda ve net şekilde fotoğraflayın.</div>',
            unsafe_allow_html=True
        )

        st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# 11. CANLI KAMERA
# ============================================================

elif page == "📸 Canlı Kamera":

    st.markdown("## 📸 Kamera ile Atık Analizi")

    camera_image = st.camera_input(
        "Atığın fotoğrafını çek"
    )

    if camera_image:
        image = Image.open(camera_image).convert("RGB")
        render_analysis(image, "Kamera")


# ============================================================
# 12. FOTOĞRAF ANALİZİ
# ============================================================

elif page == "📁 Fotoğraf Analizi":

    st.markdown("## 📁 Fotoğraf Yükle ve Analiz Et")

    uploaded = st.file_uploader(
        "Bir görsel seç",
        type=["jpg", "jpeg", "png"],
        key="analysis_upload"
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        render_analysis(image, "Fotoğraf Analizi")


# ============================================================
# 13. İSTATİSTİKLER
# ============================================================

elif page == "📊 İstatistikler":

    st.markdown("## 📊 Geri Dönüşüm İstatistikleri")

    total = sum(st.session_state.istatistikler.values())

    st.metric(
        "Toplam analiz edilen atık",
        total
    )

    stats_df = pd.DataFrame([
        {
            "Atık Türü": name,
            "Adet": count
        }
        for name, count in st.session_state.istatistikler.items()
    ])

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Atık Türlerine Göre Dağılım")
        st.bar_chart(
            stats_df.set_index("Atık Türü")
        )

    with col2:
        st.markdown("### Sayısal Özet")
        st.dataframe(
            stats_df,
            use_container_width=True,
            hide_index=True
        )

    st.markdown("### 🧾 Analiz Geçmişi")

    if st.session_state.gecmis:
        history_df = pd.DataFrame(
            st.session_state.gecmis
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "⬇️ Geçmişi CSV Olarak İndir",
            data=csv_data,
            file_name="yesilzeka_analiz_gecmisi.csv",
            mime="text/csv"
        )

    else:
        st.info("Henüz analiz geçmişi bulunmuyor.")


# ============================================================
# 14. ATIK REHBERİ
# ============================================================

elif page == "🌱 Atık Rehberi":

    st.markdown("## 🌱 Atık Ayrıştırma Rehberi")

    for name, info in YONLENDIRMELER.items():

        st.markdown(
            f"""
            <div class="result-card"
                 style="border-left:6px solid {info['renk']};">
                <div style="display:flex;gap:15px;align-items:center;">
                    <div style="font-size:32px;">
                        {info['ikon']}
                    </div>
                    <div>
                        <h3 style="margin:0;">{name}</h3>
                        <p style="color:#678074;margin-top:6px;">
                            {info['aciklama']}
                        </p>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# 15. ALT BİLGİ
# ============================================================

st.markdown("""
<div class="footer">
    ♻️ YeşilZekâ | Akıllı Atık Ayrıştırma Sistemi<br>
    Daha temiz bir gelecek için teknoloji ve sürdürülebilirlik.
</div>
""", unsafe_allow_html=True)