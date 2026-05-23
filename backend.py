import joblib
import string
import nltk
import spacy
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from deep_translator import GoogleTranslator

class HaberAnalizMotoru:
    def __init__(self):
        # Eğittiğimimizden cikan en iyi modeli yüklüyoruz
        self.model_pipeline = joblib.load('en_iyi_nlp_modeli.pkl')
        
        # Duygu Analizi (Sentiment) Kuruyoruz
        nltk.download('vader_lexicon', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        self.sia = SentimentIntensityAnalyzer()
        
        # Varlık İsmi Tanıma (NER) Kuruyoruz
        try:
            self.nlp_spacy = spacy.load("en_core_web_sm")
        except OSError:
            raise Exception("Lütfen terminalde şu komutu çalıştırın: python -m spacy download en_core_web_sm")

    def temizle(self, metin):
        metin = metin.lower()
        return "".join([karakter for karakter in metin if karakter not in string.punctuation])

    def kilit_kelimeleri_bul(self, temiz_metin):
        tfidf = self.model_pipeline.named_steps['tfidf']
        vektor = tfidf.transform([temiz_metin])
        kelimeler = tfidf.get_feature_names_out()
        skorlar = vektor.toarray()[0]
        
        kelime_skor = [(kelimeler[i], skorlar[i]) for i in range(len(kelimeler)) if skorlar[i] > 0]
        kelime_skor.sort(key=lambda x: x[1], reverse=True)
        return [k[0] for k in kelime_skor[:3]]

    def varliklari_bul(self, metin):
        doc = self.nlp_spacy(metin)
        varliklar = {'KİŞİ': set(), 'KURUM': set(), 'YER': set()}
        
        for ent in doc.ents:
            if ent.label_ == 'PERSON': varliklar['KİŞİ'].add(ent.text)
            elif ent.label_ == 'ORG': varliklar['KURUM'].add(ent.text)
            elif ent.label_ in ['GPE', 'LOC']: varliklar['YER'].add(ent.text)
            
        return {k: list(v) for k, v in varliklar.items() if v}

    def metni_ozetle(self, metin, cumle_sayisi=3):
        if len(metin.split()) < 20:
            return "Metin özet çıkarmak için çok kısa."
        parser = PlaintextParser.from_string(metin, Tokenizer("english"))
        summarizer = LsaSummarizer()
        ozet_cumleler = summarizer(parser.document, cumle_sayisi)
        return " ".join([str(cumle) for cumle in ozet_cumleler])

    def tam_analiz_yap(self, metin):
        """Frontend'in çağıracağı tek fonksiyon."""
        temiz_girdi = self.temizle(metin)
        kategori = self.model_pipeline.predict([temiz_girdi])[0]
        kelimeler = self.kilit_kelimeleri_bul(temiz_girdi)
        
        compound = self.sia.polarity_scores(metin)['compound']
        if compound >= 0.05:
            duygu = "POZİTİF"
        elif compound <= -0.05:
            duygu = "NEGATİF"
        else:
            duygu = "NÖTR"
            
        varliklar = self.varliklari_bul(metin)
        ozet = self.metni_ozetle(metin, cumle_sayisi=3)
        
        try:
            ozet_tr = GoogleTranslator(source='en', target='tr').translate(ozet)
        except Exception:
            ozet_tr = "Çeviri işlemi şu an gerçekleştirilemedi."
        
        return {
            "kategori": kategori,
            "etkili_kelimeler": kelimeler,
            "duygu_etiketi": duygu,
            "duygu_skoru": compound,
            "varliklar": varliklar,
            "ozet": ozet,
            "ozet_tr": ozet_tr  
        }
