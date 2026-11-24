# IF3170_G26_rispekkkkk

Tugas Besar 2 IF3170 Inteligensi Artifisial: prediksi pembatalan pemesanan penginapan (`is_canceled`). Repository ini berisi implementasi *from scratch* lima algoritma klasifikasi, yaitu KNN, Decision Tree Learning (C4.5), Logistic Regression, SVM, dan Naive Bayes, beserta pipeline preprocessing, perbandingan dengan scikit-learn, dan submisi ke [kompetisi Kaggle](https://www.kaggle.com/t/f1501c0f1c234e5eabe5b479e7ced777).

## Struktur repository

```
IF3170_G26_rispekkkkk/
├── data/                       # dataset dari Kaggle
├── docs/
│   ├── laporan.tex             # sumber laporan
│   ├── laporan.pdf             # laporan
│   └── figures/                # gambar untuk laporan
├── output/
│   ├── submission.csv          # submisi final (KNN)
│   ├── submission_<model>.csv  # submisi setiap model
│   ├── models/                 # model tersimpan (dibuat saat Run All)
│   └── figures/                # grafik (dibuat saat Run All)
├── src/
│   ├── main.ipynb              # notebook utama
│   ├── preprocessing.py        # pipeline preprocessing dan resampling
│   ├── evaluation.py           # fungsi evaluasi bersama
│   ├── config.py               # seed dan path data/output
│   ├── svm_visualization.py    # visualisasi bidang pemisah SVM
│   ├── logreg_contour.py       # video kontur log-loss Logistic Regression
│   └── models/                 # kelas model from scratch: knn.py, dtl.py, logistic_regression.py, svm.py, naive_bayes.py
└── requirements.txt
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

## Hasil

Macro F1 setiap model pada data validation (20% `train.csv`, stratified):

| Model | Macro F1 |
|---|---|
| KNN (k = 21, Manhattan, voting `distance`, bobot fitur) | 0,843 |
| Decision Tree C4.5 (threshold 0,38) | 0,816 |
| SVM (kernel Gaussian, C = 10) | 0,777 |
| Logistic Regression (Elastic Net) | 0,747 |
| Naive Bayes | 0,744 |

Submisi final ke Kaggle (`output/submission.csv`) memakai KNN. Penjelasan lengkap ada di `docs/laporan.pdf`.

## Pembagian tugas

| Nama | NIM | Tugas |
|---|---|---|
| Muhammad Jordan Ferimeison | 13524047 | Naive Bayes, graf Naive Bayes, laporan |
| Jonathan Alveraldo Bangun | 13524120 | Support Vector Machine, visualisasi SVM, laporan |
| Ramadhian Nabil Firdaus Gumay | 13524126 | Logistic Regression, feature selection, dimensionality reduction, kontur log-loss, laporan |
| Neswa Eka Anggara | 13524136 | EDA, pipeline preprocessing, KNN, *cost-sensitive classification*, integrasi notebook, submisi Kaggle, laporan |
| Reysha Syafitri Mulya Ramadhan | 13524137 | Modul evaluasi bersama, Decision Tree Learning (C4.5), visualisasi tree, optimasi model (CCP), laporan |
