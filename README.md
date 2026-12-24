# 🏨 StayGuard AI — Hotel Booking Cancellation Prediction

Aplikasi AI berbasis web untuk memprediksi risiko pembatalan reservasi hotel secara *real-time* menggunakan **Deep Learning (Feedforward Neural Network)**, **XGBoost**, dan **Random Forest**. Proyek ini dikembangkan sebagai Ujian Akhir Praktikum (UAP) Mata Kuliah **Pembelajaran Mesin**, Laboratorium Informatika, Universitas Muhammadiyah Malang.

## 🔗 Tautan Demo Langsung
- **Live Demo:** `[https://uapmachinelearning-byvfqmzt3wzp7evnfdd7v8.streamlit.app]`

## 📌 Deskripsi Proyek
Pembatalan reservasi mendadak (*last-minute cancellation*) merupakan salah satu tantangan utama industri perhotelan karena menyebabkan kamar kosong dan hilangnya potensi pendapatan. **StayGuard AI** membantu manajemen hotel:
1. Memprediksi probabilitas pembatalan sejak tamu melakukan pemesanan kamar.
2. Mengelompokkan pemesanan ke dalam kategori **Risiko Rendah, Sedang, atau Tinggi**.
3. Memberikan rekomendasi tindakan operasional otomatis (kebijakan deposit, pengingat H-7, atau pengelolaan kapasitas).

## 📂 Dataset & Preprocessing
- **Sumber Dataset:** [Hotel Booking Demand — Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Ukuran Awal:** 119.390 baris, 32 kolom (target: `is_canceled`).
- **Tahapan Pembersihan & Anti-Leakage:**
  - Menghapus kolom *data leakage* (`reservation_status` dan `reservation_status_date`) karena nilainya baru diketahui setelah status akhir reservasi terjadi.
  - Menghapus kolom `company` (>90% *missing values*), baris tidak valid (0 tamu atau `adr < 0` / outlier > 5000), serta baris duplikat persis.
  - Memilih **16 fitur inti** (6 kategorikal, 10 numerik) yang seluruhnya tersedia saat tamu memesan.
  - Membagi data secara *stratified*: **80% Training / 10% Validation / 10% Held-Out Test** (8.697 sampel uji).
  - Menerapkan `StandardScaler` untuk fitur numerik dan `OneHotEncoder` untuk fitur kategorikal (di-`fit` hanya pada data *training*).

## 🧠 Model yang Digunakan
1. **Feedforward Neural Network (FNN / MLP)** — Dibangun dengan TensorFlow/Keras (Dense 128 → 64 → 32 → Sigmoid) dilengkapi `BatchNormalization`, `Dropout`, `EarlyStopping`, dan `ReduceLROnPlateau`.
2. **XGBoost Classifier** — Model *gradient boosted decision trees* dengan `early_stopping_rounds=20` dan regularisasi *subsampling*.
3. **Random Forest Classifier** — Model *bagging ensemble* dengan pembatasan kedalaman (`max_depth=18`) agar generalisasi stabil dan ukuran file tetap ringan.

## 📊 Hasil & Analisis Perbandingan Model (Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Train Time (s) | Inference (ms/sample) | Ukuran Model (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Feedforward Neural Network (FNN)** | **0.8117** | 0.7126 | **0.5200** | **0.6013** | 0.8404 | 31.49 | 0.0949 | **0.24** |
| **XGBoost** | 0.8106 | 0.7188 | 0.5036 | 0.5922 | **0.8428** | **1.86** | **0.0011** | 0.40 |
| **Random Forest** | 0.8081 | **0.7350** | 0.4648 | 0.5695 | 0.8379 | 2.59 | 0.0070 | 12.74 |

### Ringkasan Analisis
- **FNN (Deep Learning)** meraih **Accuracy (81,17%)**, **Recall (52,00%)**, **F1-Score (60,13%)** tertinggi, serta ukuran file terkecil (**0,24 MB**)—paling seimbang untuk mendeteksi reservasi yang benar-benar akan batal.
- **XGBoost** meraih **ROC-AUC tertinggi (0,8428)** dengan waktu *training* tercepat (**1,86 detik**) dan inferensi tercepat (**0,0011 ms/sampel**)—paling ideal untuk pemeringkatan risiko secara efisien.
- **Random Forest** meraih **Precision tertinggi (73,50%)** sehingga paling minim *false alarm*, namun memiliki *recall* lebih rendah dan ukuran model paling besar (**12,74 MB**).

### Visualisasi Evaluasi
[results/metrics_bar_chart.png]
[results/roc_curves.png]
[results/confusion_matrices.png]
[results/feature_importance.png]

## 🗂️ Struktur Folder Proyek
```text
├── .streamlit/config.toml      # Pengaturan tema aplikasi
├── models/                     # Model tersimpan (.keras, .joblib) & feature_config.json
├── notebooks/                  # Notebook 01_eda hingga 06_evaluation
├── results/                    # Tabel CSV & grafik evaluasi
├── utils/predictor.py          # Modul load model, inferensi & rekomendasi bisnis
├── app.py                      # Aplikasi web Streamlit (Mode Gelap/Terang)
├── requirements.txt            # Daftar dependensi Python
└── README.md                   # Dokumentasi proyek
```

## ⚙️ Langkah Instalasi & Menjalankan Secara Lokal

1. **Clone repositori:**
   ```bash
   git clone [https://github.com/GopinnDA/UAP_MACHINE_LEARNING.git/](https://github.com/GopinnDA/UAP_MACHINE_LEARNING.git/)<GopinnDA>/<UAP_MACHINE_LEARNING>.git
   cd <UAP_MACHINE_LEARNING>
   ```
2. **Buat dan aktifkan virtual environment:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```
3. **Instal dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```

## 👤 Pengembang
- **Nama:** `[GOVINDA ABDURRASYID ALTAMIS]`
- **NIM:** `[202510370110251]`
- **Program Studi:** Informatika — Universitas Muhammadiyah Malang