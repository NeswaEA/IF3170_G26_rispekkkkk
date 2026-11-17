# IF3170_G26_rispekkkkk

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