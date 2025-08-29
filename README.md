# Analisis Peluang Ekspor Indonesia

Proyek ini adalah aplikasi berbasis **Streamlit** untuk menganalisis peluang ekspor Indonesia berdasarkan data perdagangan dunia, GDP, populasi, dan faktor ekonomi lainnya.  
Aplikasi menggunakan model **Machine Learning (Random Forest Regressor)** untuk memprediksi potensi ekspor Indonesia per negara, lalu membandingkannya dengan data aktual untuk menemukan *Export Gap* (peluang ekspor yang belum dimanfaatkan).

---

## Fitur Utama
- HS Code Explorer: Pilih kode HS untuk produk tertentu dan lihat data ekspor-impor terkait.
- Agregasi Data: Menampilkan total impor negara tujuan, ekspor aktual Indonesia, dan pangsa pasar.
- Prediksi dengan Machine Learning: Menggunakan Random Forest Regressor untuk estimasi nilai ekspor potensial.
- Export Gap Analysis: Mengukur perbedaan antara potensi ekspor dengan ekspor aktual.
- Peta Interaktif (GeoJSON): Visualisasi negara dengan peluang ekspor terbesar.
- Rekomendasi Strategis: Menampilkan top 10 negara target ekspor dengan potensi terbesar.
- Evaluasi Model: Cross-validation MAE, R² score, dan training MAE ditampilkan untuk transparansi kinerja model.

---

## Struktur Proyek
```
.
├── main.py                # Aplikasi utama Streamlit
├── country_mapping.py      # Mapping nama negara → standar GeoJSON
├── dataset/               # Folder berisi dataset perdagangan & ekonomi
```

---

## Instalasi
1. Clone repository ini
   ```bash
   git clone <url-repo>
   cd <nama-folder>
   ```
2. Install dependency
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi
   ```bash
   streamlit run main.py
   ```

---

## Dataset
- `wits.csv` : Daftar HS Code dan produk
- `hs01.csv`, `hs02.csv`, dst : Data ekspor berdasarkan HS Code
- `hs01import.csv`, `hs02import.csv`, dst : Data impor berdasarkan HS Code
- `API_GDP.csv` : Data GDP (World Bank)
- `API_POPUL.csv` : Data populasi (World Bank)
- `custom.geo.json` : GeoJSON negara dunia untuk visualisasi peta

---

## Catatan
Hasil analisis yang ditampilkan adalah estimasi berbasis data historis dan model prediktif.  
Untuk pengambilan keputusan strategis, disarankan melakukan analisis pasar lebih mendalam serta konsultasi dengan ahli perdagangan internasional.
