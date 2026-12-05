# ♻️ Atık Ayrıştırma: Görüntü İşleme ile Atık Sınıflandırma

Yüklenen bir atık fotoğrafını 6 sınıftan birine ayıran ve hangi geri dönüşüm kutusuna
atılacağını gösteren bir web uygulaması.

## Yöntem
- **Veri seti:** TrashNet (2527 görüntü; karton, cam, metal, kâğıt, plastik, çöp)
- **Model:** MobileNetV2 ile transfer learning + ince ayar (fine-tuning)
- **Veri bölme:** %70 eğitim / %15 doğrulama / %15 test
- **Test doğruluğu:** %86,5

## Dosyalar
- `atik_ayristirma.ipynb`: veri hazırlama, model eğitimi ve değerlendirme (Google Colab)
- `model.keras`: eğitilmiş model
- `app.py`: Streamlit web uygulaması
- `requirements.txt`: gerekli kütüphaneler

## Çalıştırma
    pip install -r requirements.txt
    streamlit run app.py

Tarayıcıda `http://localhost:8501` adresi açılır.