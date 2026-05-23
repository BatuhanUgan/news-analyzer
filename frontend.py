import streamlit as st
from backend import HaberAnalizMotoru

st.set_page_config(page_title="Duygucuların Haber Analiz Merkezi",
                   page_icon="📰", layout="wide")


@st.cache_resource
def sistemi_baslat():
    return HaberAnalizMotoru()


motor = sistemi_baslat()

st.markdown("<h1 style='text-align: center; color: #1E3A8A;'>🌍 Haber Analiz Merkezi</h1>",
            unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: gray;'>İngilizce haber metnini girin, duygucular analiz etsin.</h4>", unsafe_allow_html=True)
st.divider()

kullanici_metni = st.text_area("Haber Metnini Buraya Yapıştırın:", height=200,
                               placeholder="Örnek: Apple unveiled a new AI technology in California today...")

if st.button("🔍 Haberi Analiz Et", use_container_width=True):
    if not kullanici_metni.strip():
        st.warning("Lütfen analiz etmek için bir haber metni girin.")
    else:
        with st.spinner('Model metni okuyor ve analiz ediyor...'):
            sonuc = motor.tam_analiz_yap(kullanici_metni)

            st.success("Analiz Tamamlandı!")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### 📂 Kategori Tahmini")
                st.info(f"**{sonuc['kategori']}**")

                st.markdown("### 🧠 Neden Bu Kategori?")
                if sonuc['etkili_kelimeler']:
                    etiketler = " ".join(
                        [f"<span style='background-color:#E2E8F0; padding:5px 10px; border-radius:15px; margin-right:5px; color: black;'>{k}</span>" for k in sonuc['etkili_kelimeler']])
                    st.markdown(
                        f"Kararda etkili olan kelimeler:<br><br>{etiketler}", unsafe_allow_html=True)
                else:
                    st.write("Belirgin bir kelime bulunamadı.")

                st.markdown("### 🎯 Metin Özeti")
                st.write(f"*{sonuc['ozet']}*")

                st.markdown("### 🇹🇷 Türkçe Çevirisi")
                st.info(f"{sonuc['ozet_tr']}")

            with col2:
                st.markdown("### 🎭 Haber Pozitif mi, Negatif mi?")
                skor = sonuc['duygu_skoru']
                etiket = sonuc['duygu_etiketi']

                yuzde_skor = int(((skor + 1) / 2) * 100)

                if etiket == "POZİTİF":
                    st.success(f"**{etiket}**")
                    renk = "#22c55e"
                elif etiket == "NEGATİF":
                    st.error(f"**{etiket}**")
                    renk = "#ef4444"
                else:
                    st.warning(f"**{etiket}**")
                    renk = "#94a3b8"

                # Özel HTML/CSS Bar Tasarımı 
                html_bar = f"""
                <style>
                .hizli-baloncuk-kutusu {{
                    position: relative;
                    width: 100%;
                    background-color: #1E293B;
                    border-radius: 15px;
                    margin-top: 15px;
                    margin-bottom: 10px;
                    border: 1px solid #334155;
                    cursor: pointer;
                }}
                .hizli-baloncuk-kutusu .baloncuk-yazisi {{
                    visibility: hidden;
                    width: max-content;
                    background-color: #334155;
                    color: #fff;
                    text-align: center;
                    border-radius: 8px;
                    padding: 6px 12px;
                    position: absolute;
                    z-index: 100;
                    bottom: 150%;
                    left: 50%;
                    transform: translateX(-50%);
                    opacity: 0;
                    font-size: 13px;
                    font-weight: bold;
                    box-shadow: 0px 4px 6px rgba(0,0,0,0.4);
                }}
                .hizli-baloncuk-kutusu:hover .baloncuk-yazisi {{
                    visibility: visible;
                    opacity: 1;
                }}
                .hizli-baloncuk-kutusu .baloncuk-yazisi::after {{
                    content: "";
                    position: absolute;
                    top: 100%;
                    left: 50%;
                    margin-left: -5px;
                    border-width: 5px;
                    border-style: solid;
                    border-color: #334155 transparent transparent transparent;
                }}
                </style>

                <div class="hizli-baloncuk-kutusu">
                    <span class="baloncuk-yazisi">% {yuzde_skor}</span>
                    <div style="width: {yuzde_skor}%; background-color: {renk}; height: 16px; border-radius: 15px; transition: width 0.8s cubic-bezier(0.25, 1, 0.5, 1);"></div>
                </div>
                """
                
                st.markdown(html_bar, unsafe_allow_html=True)
                st.caption("DUYGU BARI")
            
                st.markdown("### 🔎 Önemli isimler ve Kelimler")
                varliklar = sonuc['varliklar']
                kisiler = varliklar.get('KİŞİ', [])
                kurumlar = varliklar.get('KURUM', [])
                yerler = varliklar.get('YER', [])
                
                if kisiler:
                    st.markdown(f"**👤 Kişiler:** {', '.join(kisiler)}")
                else:
                    st.info("👤 Kişiler: Haberde belirgin bir kişi bulunamadı.")
                    
                if kurumlar:
                    st.markdown(f"**🏢 Kurumlar:** {', '.join(kurumlar)}")
                else:
                    st.info("🏢 Kurumlar: Haberde belirgin bir kurum bulunamadı.")
                    
                if yerler:
                    st.markdown(f"**🌍 Yerler:** {', '.join(yerler)}")
                else:
                    st.info("🌍 Yerler: Haberde belirgin bir lokasyon bulunamadı.")