# IF3170_G26_rispekkkkk

Tugas Besar 2 IF3170 Inteligensi Artifisial: prediksi pembatalan pemesanan penginapan (`is_canceled`). Repository ini berisi implementasi *from scratch* lima algoritma klasifikasi, yaitu KNN, Decision Tree Learning (C4.5), Logistic Regression, SVM, dan Naive Bayes, beserta pipeline preprocessing, perbandingan dengan scikit-learn, dan submisi ke [kompetisi Kaggle](https://www.kaggle.com/t/f1501c0f1c234e5eabe5b479e7ced777).

## Struktur repository

```
IF3170_G26_rispekkkkk/
├── data/              # dataset dari Kaggle (tidak di-commit)
├── docs/              # laporan (laporan.tex, laporan.pdf) dan gambar untuk laporan
├── output/            # hasil run: model tersimpan, grafik, dan file submisi
└── src/
    ├── main.ipynb     # notebook utama
    ├── preprocessing.py
    └── models/        # kelas model from scratch (knn.py, svm.py, logistic_regression.py, dtl.py, dan naive_bayes.py)
```

## Setup

Butuh Python 3 dan library berikut:

```bash
pip install -r requirements.txt
```

Notebook diuji dengan Python 3.14, NumPy 2.5, pandas 3.1, matplotlib 3.11, dan scikit-learn 1.9.

## Dataset

Berikut adalah cara menyiapkan dataset:

1. Buka [halaman kompetisi Kaggle](https://www.kaggle.com/t/f1501c0f1c234e5eabe5b479e7ced777) dan join kompetisinya.
2. Pada tab **Data**, download `train.csv`, `test.csv`, dan `sample_submission.csv`.
3. Simpan ketiga file di folder `data/` pada root repository:

```
IF3170_G26_rispekkkkk/
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── src/
│   └── main.ipynb
└── ...
```

Notebook `src/main.ipynb` membaca data dari `data/` di root repository, baik dijalankan dari folder `src/` maupun dari root. Jika dijalankan di Google Colab, upload ketiga file ke folder `data/` di direktori kerja Colab (`/content/data/`).

## Cara menjalankan

1. Dari root repository, jalankan:

   ```bash
   jupyter notebook src/main.ipynb
   ```

2. Pilih **Run All**. Seluruh notebook selesai dalam sekitar 18 menit. Bagian paling lama adalah tuning KNN, Logistic Regression, SVM, dan Decision Tree, karena semua model diimplementasikan *from scratch*.
3. Model yang sudah dilatih tersimpan di `output/models/`, dan grafik tersimpan di `output/figures/`.

Jika memakai Google Colab, upload juga folder `src/` (termasuk `src/models/` dan `src/preprocessing.py`) ke direktori kerja Colab agar notebook dapat meng-import kelas model.

## Pembagian tugas

| Nama | NIM | Tugas |
|---|---|---|
| Neswa Eka Anggara | 13524136 | EDA, pipeline preprocessing, KNN, *cost-sensitive classification*, integrasi, laporan |
| Reysha Syafitri Mulya Ramadhan | 13524137 | Modul evaluasi, Decision Tree Learning (C4.5), visualisasi tree, laporan |
| Ramadhian Nabil Firdaus Gumay | 13524126 | Logistic Regression, feature selection, dimensionality reduction, kontur log-loss, laporan |
| Jonathan Alveraldo Bangun | 13524120 | Support Vector Machine, visualisasi SVM, laporan |
| Muhammad Jordan Ferimeison | 13524047 | Naive Bayes, laporan |
