import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ---------- 1) Sayfa ayarları ----------
st.set_page_config(page_title="Atık Ayrıştırma", page_icon="♻️", layout="centered")

# ---------- 2) Sınıf bilgileri ----------
# Sıra, Colab'daki sinif_isimleri ile AYNI olmalı!
SINIFLAR = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

BILGI = {
    "cardboard": {"ad": "Karton", "kutu": "Mavi kutu (kâğıt-karton)", "renk": "#1E6FD9"},
    "glass":     {"ad": "Cam",    "kutu": "Yeşil kutu (cam)",         "renk": "#2E9E4F"},
    "metal":     {"ad": "Metal",  "kutu": "Gri kutu (metal)",         "renk": "#9AA0A6"},
    "paper":     {"ad": "Kâğıt",  "kutu": "Mavi kutu (kâğıt-karton)", "renk": "#1E6FD9"},
    "plastic":   {"ad": "Plastik","kutu": "Sarı kutu (plastik)",      "renk": "#F2C200"},
    "trash":     {"ad": "Çöp (geri dönüşmeyen)", "kutu": "Koyu gri kutu (diğer atıklar)", "renk": "#4A4A4A"},
}

# ---------- 3) Modeli yükle (sadece bir kez) ----------
@st.cache_resource
def model_yukle():
    return tf.keras.models.load_model("model.keras")

model = model_yukle()

# ---------- 4) Tahmin fonksiyonu ----------
def tahmin_et(foto):
    foto = foto.convert("RGB").resize((224, 224), Image.BILINEAR)
    dizi = np.array(foto, dtype=np.float32)      # (224, 224, 3), değerler 0-255
    dizi = np.expand_dims(dizi, axis=0)           # (1, 224, 224, 3)
    return model.predict(dizi, verbose=0)[0]      # 6 olasılık

# ---------- 5) Arayüz ----------
st.title("♻️ Atık Ayrıştırma")
st.write("Bir atık fotoğrafı yükle, hangi geri dönüşüm kutusuna atılacağını söyleyeyim.")

kaynak = st.radio("Fotoğraf kaynağı:", ["Dosya yükle", "Kamera"], horizontal=True)
if kaynak == "Dosya yükle":
    dosya = st.file_uploader("Fotoğraf seç", type=["jpg", "jpeg", "png"])
else:
    dosya = st.camera_input("Fotoğraf çek")

if dosya is not None:
    foto = Image.open(dosya)
    st.image(foto, caption="Yüklenen fotoğraf", use_container_width=True)

    olasiliklar = tahmin_et(foto)
    en_iyi = int(np.argmax(olasiliklar))
    sinif = SINIFLAR[en_iyi]
    guven = float(olasiliklar[en_iyi])
    bilgi = BILGI[sinif]

    # Sonuç kartı
    st.markdown(
        f"""
        <div style="background:{bilgi['renk']};padding:20px;border-radius:12px;color:white;text-align:center">
            <h2 style="margin:0;color:white">{bilgi['ad']}</h2>
            <p style="margin:6px 0 0 0;font-size:18px">→ {bilgi['kutu']}</p>
            <p style="margin:6px 0 0 0">Güven: %{guven*100:.1f}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if guven < 0.6:
        st.warning("Model bu fotoğraftan pek emin değil. Nesneyi düz bir arka planda, "
                   "tek başına ve yakından çekmeyi dene.")

    # Tüm sınıfların olasılıkları
    st.subheader("Tüm olasılıklar")
    for i in np.argsort(olasiliklar)[::-1]:
        st.write(f"{BILGI[SINIFLAR[i]]['ad']}: %{olasiliklar[i]*100:.1f}")
        st.progress(float(olasiliklar[i]))

st.caption("Model: MobileNetV2 (transfer learning) · Veri seti: TrashNet · Test doğruluğu: %86,5")