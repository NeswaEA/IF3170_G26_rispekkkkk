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

cara jalanin DTL
```python
python -c "
import pandas as pd
from src.preprocessing import remove_duplicates, split_xy, FEATURES, CAT_COLS
from src.dtl import C45Classifier

train_df = pd.read_csv('data/train.csv', dtype={'id': str})
test_df = pd.read_csv('data/test.csv', dtype={'id': str})

train_clean = remove_duplicates(train_df)
X_train, y_train = split_xy(train_clean)
X_test, _ = split_xy(test_df)

cat_indices = [FEATURES.index(c) for c in CAT_COLS]

dtl = C45Classifier(
    max_depth=15,
    min_samples_split=20,
    min_samples_leaf=5,
    ccp_alpha=0.001,
    categorical_features=cat_indices
)
dtl.fit(X_train, y_train, feature_names=FEATURES)

preds = dtl.predict(X_test)
sub = pd.DataFrame({'id': test_df['id'], 'is_canceled': preds})
sub.to_csv('output/submission_dtl.csv', index=False)
print('Submission berhasil dibuat di output/submission_dtl.csv')
"
```

Notebook `src/main.ipynb` membaca data dari `data/` di root repository, baik dijalankan dari folder `src/` maupun dari root. Jika dijalankan di Google Colab, upload ketiga file ke folder `data/` di direktori kerja Colab (`/content/data/`).