# 🍱 Sistem Analisis Klasifikasi Sentimen MBG

**Sistem Analisis Klasifikasi Sentimen Terhadap Program Makan Bergizi Gratis  
di Media Sosial X Berbasis Machine Learning**

---

## 📋 Deskripsi

Aplikasi web berbasis **Streamlit** untuk menganalisis sentimen opini publik
terhadap Program Makan Bergizi Gratis (MBG) dari media sosial X (Twitter).
Menggunakan tiga algoritma machine learning:

- **SVM** (Support Vector Machine)  
- **Random Forest**  
- **Naive Bayes**  

dengan ekstraksi fitur **TF-IDF** dan preprocessing khusus bahasa Indonesia.

---

## 🗂️ Struktur Folder

```
sentimen_mbg_streamlit/
├── app.py               # Aplikasi utama Streamlit
├── db.py                # Koneksi & operasi database MySQL
├── preprocessing.py     # Pipeline preprocessing teks
├── model.py             # Training & prediksi ML
├── requirements.txt     # Dependensi Python
├── database.sql         # Script SQL buat database & tabel
├── README.md            # Dokumentasi ini
│
├── data/
│   └── hasil_labeling_sentimen.csv   # Dataset utama
│
└── models/              # Folder model tersimpan (auto-dibuat)
    ├── tfidf.pkl
    ├── model_svm.pkl
    ├── model_random_forest.pkl
    └── model_naive_bayes.pkl
```

---

## ⚙️ Cara Menjalankan

### 1. Persiapan XAMPP

1. Buka **XAMPP Control Panel**
2. Klik **Start** pada **Apache** dan **MySQL**
3. Buka browser → `http://localhost/phpmyadmin`
4. Klik **Import** → pilih file `database.sql` → klik **Go**

### 2. Setup Python

```bash
# Buat virtual environment
python -m venv venv

# Aktifkan (Windows)
venv\Scripts\activate

# Aktifkan (Mac/Linux)
source venv/bin/activate

# Install dependensi
pip install -r requirements.txt
```

### 3. Konfigurasi Database

Buka `db.py` dan sesuaikan jika XAMPP Anda menggunakan konfigurasi berbeda:

```python
DB_CONFIG = {
    "host":     "localhost",
    "port":     3306,
    "user":     "root",
    "password": "",          # isi jika ada password
    "database": "db_sentimen_mbg",
}
```

### 4. Jalankan Aplikasi

```bash
streamlit run app.py
```

Buka browser → `http://localhost:8501`

### 5. Login

| Username | Password | Role  |
|----------|----------|-------|
| admin    | admin123 | admin |

---

## 📌 Fitur Aplikasi

| Menu              | Fitur                                                   |
|-------------------|---------------------------------------------------------|
| 🏠 Dashboard       | Metrik total, pie chart, bar chart, tren harian, tabel |
| 📤 Import Dataset  | Upload CSV/Excel, preview, simpan ke MySQL             |
| 📋 Data Sentimen   | Filter label & tanggal, download CSV                  |
| 🔧 Preprocessing   | Demo per-teks & batch preprocessing dataset            |
| 🤖 Training Model  | Latih SVM, RF, NB dengan split 80:20                   |
| 📊 Evaluasi Model  | Confusion matrix, report, perbandingan antar model     |
| 🔮 Prediksi        | Klasifikasi teks baru + probabilitas                   |

---

## 🔧 Teknologi

- **Frontend**: Streamlit
- **Backend**: Python 3.11+
- **Database**: MySQL (XAMPP)
- **ML**: scikit-learn (SVM, Random Forest, Naive Bayes)
- **NLP**: TF-IDF, NLTK, PySastrawi, WordCloud
- **Visualisasi**: Plotly, Matplotlib, Seaborn

---

## 📊 Dataset

- **Sumber**: Media Sosial X (Twitter)
- **Topik**: Program Makan Bergizi Gratis (MBG)
- **Jumlah**: 6.000 data
- **Label**: Positif (3.087) · Netral (2.213) · Negatif (700)

---

## 📝 Catatan

- Download NLTK data otomatis saat pertama kali dijalankan
- Model tersimpan di folder `models/` setelah training
- Jika Sastrawi tidak terinstall, stemming dilewati (tidak error)
- Pastikan MySQL XAMPP aktif sebelum menjalankan aplikasi
