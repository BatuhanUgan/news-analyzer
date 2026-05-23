import pandas as pd
import numpy as np
import string
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline

# Doğal Dil İşleme (NLP) Modellerimiz
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

df = pd.read_csv('/Users/batuhanugan/Desktop/Haber/newsapi.csv')

df = df.dropna(subset=['headline'])
df['text'] = df['headline'] + " " + df['short_description'].fillna('')

def temizle(metin):
        metin = metin.lower()
        return "".join([karakter for karakter in metin if karakter not in string.punctuation])


df['temiz_text'] = df['text'].apply(temizle)


X = df['temiz_text']
y = df['category']

def model_secimi(X, y, hedef_isim):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # NLP'ye özel TF-IDF işlemi
    tfidf = TfidfVectorizer(stop_words='english', max_features=10000)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    modeller = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "LinearSVC": LinearSVC(random_state=42),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Yapay Sinir Agi (MLP)": MLPClassifier(hidden_layer_sizes=(100,), max_iter=300, random_state=42)
    }

    skorlar = []

    for isim, model in modeller.items():
        print(f" Tahmin etmek istedigimiz feature {isim} Modeli ile egitiliyor ...")
        model.fit(X_train_tfidf, y_train)
        
        y_pred = model.predict(X_test_tfidf)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        skorlar.append({
            "Model": isim,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1_Score": f1
        })

    sonuc_df = pd.DataFrame(skorlar).sort_values(by="Accuracy", ascending=False)
    print(f"\n                                  {hedef_isim}\n")
    print(sonuc_df.to_string(index=False))
    
    # En iyi modeli seçme kismi
    en_iyi_isim = sonuc_df.iloc[0]['Model']
    en_iyi_model = modeller[en_iyi_isim]
    
    en_iyi_pipeline = Pipeline([
        ('tfidf', tfidf),
        ('clf', en_iyi_model)
    ])
    
    dosya_adi = 'en_iyi_nlp_modeli.pkl'
    joblib.dump(en_iyi_pipeline, dosya_adi)
    
    print(f"\n{en_iyi_isim}, En iyi Model olarak secildi, '{dosya_adi}' adıyla başarıyla kaydedildi!")
    
    return sonuc_df, en_iyi_model, en_iyi_isim, tfidf, X_train_tfidf, X_test_tfidf, y_test

tablo_bilgisi = model_secimi(X, y, "Haber Kategori Tahmini")

_, en_iyi_model, en_iyi_isim, tfidf, X_train_tfidf, X_test_tfidf, y_test = tablo_bilgisi

# Grafikler!
# 1. Feature Importance
plt.figure(figsize=(10, 6))
# LinearSVC veya Logistic Reg gibi katsayısı olan modeller için:
if hasattr(en_iyi_model, 'coef_'):
    onem_dereceleri = np.max(np.abs(en_iyi_model.coef_), axis=0)
else:
    # Katsayısı olmayan modeller (Random Forest, MLP) için TF-IDF ortalaması
    onem_dereceleri = np.array(X_train_tfidf.mean(axis=0)).flatten()

en_iyi_indeksler = onem_dereceleri.argsort()[-15:] # En etkili 15 özellik (kelime)
ozellikler = tfidf.get_feature_names_out()[en_iyi_indeksler]
onemler = onem_dereceleri[en_iyi_indeksler]

sns.barplot(x=onemler, y=ozellikler, palette="viridis")
plt.title(f"{en_iyi_isim}: Feature Importance")
plt.xlabel("Önem Derecesi (TF-IDF / Katsayı)")
plt.ylabel("Özellikler (Kelimeler)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show() 


# 2. Korelasyon / İlişki Heatmap 
plt.figure(figsize=(12, 8))
y_pred_best = en_iyi_model.predict(X_test_tfidf)
corr_matrix = confusion_matrix(y_test, y_pred_best) # NLP'de en mantıklı heatmap budur
kategori_isimleri = sorted(y_test.unique())

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt="d", linewidths=0.5, 
            xticklabels=kategori_isimleri, yticklabels=kategori_isimleri)
plt.title("Özellikler Arasındaki İlişki")
plt.xlabel("Tahmin Edilen")
plt.ylabel("Gerçekte Olan")
plt.tight_layout()
plt.savefig("heatmap.png", dpi=300)
plt.show()


# 3. Mekansal Dağılım 
plt.figure(figsize=(10, 7))
# 10.000 kelimeyi ekranda gösterebilmek için 2 X-Y koordinatına sıkıştırıyoruz 
svd = TruncatedSVD(n_components=2, random_state=42)
X_2d = svd.fit_transform(X_test_tfidf)

sns.scatterplot(x=X_2d[:, 0], y=X_2d[:, 1], hue=y_test.values, style=y_test.values, alpha=0.6, s=100, palette="deep")
plt.title("Haber Kategorilerinin Mekansal Dağılımı")
plt.xlabel("Boylam (X Koordinatı)")
plt.ylabel("Enlem (Y Koordinatı)")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig("mekansal_dagilim.png", dpi=300)
plt.show()

