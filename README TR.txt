# Haber Analizörü: NLP Boru Hattı ve Duygu Motoru

## Proje Özeti
Yapılandırılmamış İngilizce haber metinlerini otonom olarak analiz etmek, kategorize etmek ve özetlemek için tasarlanmış gelişmiş bir Doğal Dil İşleme (NLP) boru hattıdır (pipeline). Makine öğrenmesi sınıflandırıcılarını dilbilimsel analiz araçlarıyla birleştiren bu sistem, ham haber metinlerini yapılandırılmış verilere dönüştürerek medya duyarlılığı ve kilit aktörler hakkında anında içgörü sağlar.

## Temel Özellikler ve Mimari
* **Kategori Sınıflandırma:** Haber kategorisini yüksek doğrulukla tahmin etmek için makine öğrenmesi modelleriyle (örneğin LinearSVC, Logistic Regression) entegre edilmiş **TF-IDF Vektörizasyonu** kullanır.
* **Duygu Analizi (Sentiment):** Metnin tonunu değerlendirmek için **NLTK VADER** entegrasyonu kullanır ve duyarlılığı Pozitif, Negatif veya Nötr olarak sınıflandırmak için bileşik (compound) skorlar hesaplar.
* **Varlık İsmi Tanıma (NER):** Metinden kritik aktörleri (Kişiler, Kurumlar ve Yerler) ayıklamak için **spaCy** modelini kullanır.
* **Çıkarımsal Özetleme:** Uzun makaleleri otomatik Türkçe çevirisi ile birlikte kısa bir 3 cümlelik özete sıkıştırmak için **Sumy (LSA Summarizer)** kullanır.
* **Modüler Tasarım:** Sistem mimarisi, arka uç (backend) NLP motoru (`backend.py`) ve interaktif bir ön uç (frontend) arayüzü (`frontend.py`) olarak profesyonelce ikiye ayrılmıştır.

## Hedefe Özel Performans ve Metrikler
* **Haber Analizörü**
  * Accuracy: 0.79 | Recall: 0.79 | F1 Score: 0.79

## Görselleştirmeler
Proje deposu, metin verilerinin ve model performansının görsel analizlerini içermektedir:
* `heatmap.jpeg`: Karmaşıklık matrisi (confusion matrix) ve kategori ilişkileri analizi.
* `feature_importance.jpeg`: Modelin tahminlerini yönlendiren en etkili kelimeler (özellikler).
* `mekansal_dagilim.jpeg`: Haber veri setinin mekansal ve kategorik dağılımı.

## Kullanılan Teknolojiler
* **Dil:** Python
* **NLP ve ML:** Scikit-Learn, NLTK, spaCy, Sumy
* **Veri ve Görselleştirme:** Pandas, NumPy, Matplotlib, Seaborn
* **Arayüz (UI) Çatısı:** Streamlit

## Dokümantasyon
Hipotez testleri, model seçimi (MultinomialNB vs. LinearSVC) ve NLP mimarisinin kapsamlı bir dökümü için [NLP Proje Raporu](./Doğal%20Dil%20İşleme%20Rapor.pdf) dosyasının tam sürümünü inceleyebilirsiniz.

## Kurulum ve Çalıştırma
1. Proje deposunu yerel makinenize klonlayın.
2. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt

3. streamlit run frontend.py

## Demo
![Uygulama Demosu](./Demo.gif)