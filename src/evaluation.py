"""Modul evaluasi model: split data, metrik performa, dan tabel perbandingan.

Modul ini digunakan bersama oleh seluruh anggota kelompok (KNN, DTL,
Logistic Regression, SVM, dan Naive Bayes) untuk memastikan format evaluasi
dan pelaporan yang seragam sesuai spesifikasi tugas besar.

Fitur utama:
  1. Split dataset:
     - stratified_train_val_split: split stratified 80:20 (atau kustom) memakai SEED
     - get_stratified_kfold: generator StratifiedKFold memakai SEED
     - evaluate_cv: evaluasi k-fold cross validation terintegrasi
  2. Metrik evaluasi:
     - accuracy, precision, recall, f1, kaggle_metric (F1 binary), roc_auc
     - calculate_metrics: menghitung seluruh metrik sekaligus dalam dict/DataFrame
     - print_metrics & classification_report
     - calculate_confusion_matrix & plot_confusion_matrix
  3. Perbandingan model:
     - compare_models: membandingkan model from scratch vs scikit-learn
       (metrik performa, waktu training, dan waktu prediksi)
     - format_comparison_table: merender tabel perbandingan rapi untuk laporan
"""

import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

# Import SEED dari config, dengan fallback yang aman jika dipanggil dari berbagai path
try:
    from config import SEED
except ImportError:
    try:
        from src.config import SEED
    except ImportError:
        SEED = 42


# ===========================================================================
#  1. SPLIT DATA (Stratified Split & Stratified K-Fold)
# ===========================================================================

def stratified_train_val_split(X, y, test_size=0.2, seed=SEED):
    """
    Bagi dataset menjadi training dan validation set secara stratified.

    Parameters
    ----------
    X : array-like atau pd.DataFrame of shape (n_samples, n_features)
        Fitur data.
    y : array-like atau pd.Series of shape (n_samples,)
        Label target.
    test_size : float, default=0.2
        Proporsi data validation (default 20%).
    seed : int, default=SEED
        Random seed dari config.py untuk reproducibility.

    Returns
    -------
    X_train, X_val, y_train, y_val
    """
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )


def get_stratified_kfold(n_splits=5, shuffle=True, seed=SEED):
    """
    Buat objek StratifiedKFold scikit-learn dengan SEED yang konsisten.

    Parameters
    ----------
    n_splits : int, default=5
        Jumlah fold (lipatan) cross-validation.
    shuffle : bool, default=True
        Apakah data diacak sebelum dibagi.
    seed : int, default=SEED
        Random seed dari config.py.

    Returns
    -------
    StratifiedKFold
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed)


# ===========================================================================
#  2. METRIK EVALUASI
# ===========================================================================

def kaggle_metric(y_true, y_pred):
    """
    Metrik resmi kompetisi Kaggle pembatalan hotel (F1-Score untuk kelas 1).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
    y_pred : array-like of shape (n_samples,)

    Returns
    -------
    float : F1-Score kelas positif (is_canceled = 1)
    """
    return f1_score(y_true, y_pred, average='binary', zero_division=0)


def calculate_metrics(y_true, y_pred, y_prob=None):
    """
    Hitung seluruh metrik klasifikasi standar:
    Accuracy, Precision, Recall, F1-Score, Kaggle Metric, dan ROC-AUC (jika y_prob ada).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth label (0 atau 1).
    y_pred : array-like of shape (n_samples,)
        Prediksi kelas dari model (0 atau 1).
    y_prob : array-like of shape (n_samples,) atau (n_samples, 2), optional
        Probabilitas prediksi untuk kelas positif (1). Jika diberikan,
        ROC-AUC akan dihitung.

    Returns
    -------
    dict: dictionary berisi nilai masing-masing metrik (dibulatkan ke 4 desimal)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'kaggle_metric': float(kaggle_metric(y_true, y_pred)),
    }

    if y_prob is not None:
        try:
            # Ambil probabilitas kelas 1 jika input berbentuk 2D (n_samples, 2)
            if hasattr(y_prob, 'ndim') and y_prob.ndim == 2:
                prob_pos = y_prob[:, 1]
            else:
                prob_pos = y_prob
            metrics['roc_auc'] = float(roc_auc_score(y_true, prob_pos))
        except Exception:
            metrics['roc_auc'] = np.nan
    else:
        metrics['roc_auc'] = np.nan

    return metrics


def print_metrics(y_true, y_pred, y_prob=None, model_name="Model"):
    """
    Cetak ringkasan metrik evaluasi dan classification report ke terminal / notebook.
    """
    m = calculate_metrics(y_true, y_pred, y_prob)
    print(f"=== Evaluasi Performa: {model_name} ===")
    print(f"  • Accuracy     : {m['accuracy']:.4f}")
    print(f"  • Precision    : {m['precision']:.4f}")
    print(f"  • Recall       : {m['recall']:.4f}")
    print(f"  • F1-Score     : {m['f1']:.4f}")
    print(f"  • F1-Macro     : {m['f1_macro']:.4f}")
    print(f"  • Kaggle Metric: {m['kaggle_metric']:.4f}")
    if not np.isnan(m['roc_auc']):
        print(f"  • ROC-AUC      : {m['roc_auc']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Not Canceled (0)', 'Canceled (1)'], zero_division=0))


def calculate_confusion_matrix(y_true, y_pred):
    """
    Hitung confusion matrix beserta rincian TN, FP, FN, TP.

    Returns
    -------
    dict : {'matrix': np.ndarray, 'TN': int, 'FP': int, 'FN': int, 'TP': int}
    """
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        'matrix': cm,
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn),
        'TP': int(tp),
    }


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    """
    Visualisasikan confusion matrix dalam bentuk heatmap dengan Matplotlib.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    title : str, default="Confusion Matrix"
    save_path : str or Path, optional
        Jika diberikan, gambar akan disimpan ke path tersebut.
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    classes = ['Not Canceled (0)', 'Canceled (1)']
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        title=title,
        ylabel='True Label',
        xlabel='Predicted Label',
    )

    # Tambahkan angka di setiap sel
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight='bold',
            )

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return fig


# ===========================================================================
#  3. STRATIFIED K-FOLD CROSS-VALIDATION
# ===========================================================================

def evaluate_cv(model_fn, X, y, n_splits=5, seed=SEED):
    """
    Lakukan Stratified K-Fold Cross-Validation dan laporkan metrik per fold serta rata-ratanya.

    Parameters
    ----------
    model_fn : callable
        Fungsi pembuat instance model baru, e.g. `lambda: C45Classifier(...)`.
    X : array-like atau pd.DataFrame
    y : array-like
    n_splits : int, default=5
    seed : int, default=SEED

    Returns
    -------
    pd.DataFrame : ringkasan metrik per fold dan baris Mean ± Std.
    """
    skf = get_stratified_kfold(n_splits=n_splits, shuffle=True, seed=seed)
    fold_metrics = []

    X_arr = X.values if hasattr(X, 'values') else np.asarray(X)
    y_arr = np.asarray(y)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_arr, y_arr), 1):
        X_tr, y_tr = X_arr[train_idx], y_arr[train_idx]
        X_va, y_va = X_arr[val_idx], y_arr[val_idx]

        # Konversi kembali ke DataFrame jika X aslinya adalah DataFrame (misal untuk DTL)
        if isinstance(X, pd.DataFrame):
            X_tr = pd.DataFrame(X_tr, columns=X.columns)
            X_va = pd.DataFrame(X_va, columns=X.columns)

        m = model_fn()
        t0 = time.time()
        m.fit(X_tr, y_tr)
        fit_time = time.time() - t0

        preds = m.predict(X_va)
        res = calculate_metrics(y_va, preds)
        res['fold'] = f'Fold {fold}'
        res['train_time_s'] = round(fit_time, 2)
        fold_metrics.append(res)

    df = pd.DataFrame(fold_metrics).set_index('fold')

    # Tambahkan baris rata-rata dan standar deviasi
    mean_row = df.mean(numeric_only=True)
    std_row = df.std(numeric_only=True)
    summary = pd.DataFrame([mean_row, std_row], index=['Mean', 'Std'])
    return pd.concat([df, summary])


# ===========================================================================
#  4. TABEL PERBANDINGAN: FROM SCRATCH vs SCIKIT-LEARN
# ===========================================================================

def compare_models(
    scratch_model,
    sklearn_model,
    X_train_scratch,
    y_train,
    X_val_scratch,
    y_val,
    X_train_sklearn=None,
    X_val_sklearn=None,
    model_name="Model",
):
    """
    Bandingkan performa model from scratch dengan model scikit-learn.

    Fungsi ini otomatis menghitung:
      - Waktu training (fit time dalam detik)
      - Waktu prediksi (predict time dalam detik)
      - Accuracy, Precision, Recall, F1-Score, dan Kaggle Metric

    Catatan khusus untuk DTL:
      scratch_model menerima data mentah (dengan kategori dan NaN),
      sedangkan sklearn_model menerima data preprocessed (X_train_sklearn).
      Jika X_train_sklearn tidak diberikan, data scratch akan dipakai untuk keduanya.

    Parameters
    ----------
    scratch_model : estimator object
        Model implementasi from scratch (memiliki .fit() dan .predict()).
    sklearn_model : estimator object
        Model dari scikit-learn (memiliki .fit() dan .predict()).
    X_train_scratch : array-like / DataFrame
        Data training untuk model from scratch.
    y_train : array-like
        Label training.
    X_val_scratch : array-like / DataFrame
        Data validation untuk model from scratch.
    y_val : array-like
        Label validation.
    X_train_sklearn : array-like / ndarray, optional
        Data training untuk model scikit-learn (jika berbeda dari scratch).
    X_val_sklearn : array-like / ndarray, optional
        Data validation untuk model scikit-learn (jika berbeda dari scratch).
    model_name : str, default="Model"
        Nama algoritma (misalnya 'DTL (C4.5)', 'KNN', 'Logistic Regression', dll.).

    Returns
    -------
    pd.DataFrame : Tabel perbandingan rapi berisi metrik dan waktu.
    """
    if X_train_sklearn is None:
        X_train_sklearn = X_train_scratch
    if X_val_sklearn is None:
        X_val_sklearn = X_val_scratch

    # 1. Evaluasi Model From Scratch
    t0 = time.time()
    scratch_model.fit(X_train_scratch, y_train)
    t_train_scratch = time.time() - t0

    t0 = time.time()
    y_pred_scratch = scratch_model.predict(X_val_scratch)
    t_pred_scratch = time.time() - t0

    m_scratch = calculate_metrics(y_val, y_pred_scratch)

    # 2. Evaluasi Model scikit-learn
    t0 = time.time()
    sklearn_model.fit(X_train_sklearn, y_train)
    t_train_sklearn = time.time() - t0

    t0 = time.time()
    y_pred_sklearn = sklearn_model.predict(X_val_sklearn)
    t_pred_sklearn = time.time() - t0

    m_sklearn = calculate_metrics(y_val, y_pred_sklearn)

    # 3. Bentuk tabel perbandingan
    rows = [
        {
            'Model': model_name,
            'Implementasi': 'From Scratch',
            'Accuracy': m_scratch['accuracy'],
            'Precision': m_scratch['precision'],
            'Recall': m_scratch['recall'],
            'F1-Score': m_scratch['f1'],
            'Kaggle Metric (F1)': m_scratch['kaggle_metric'],
            'Train Time (s)': round(t_train_scratch, 3),
            'Inference Time (s)': round(t_pred_scratch, 4),
        },
        {
            'Model': model_name,
            'Implementasi': 'scikit-learn',
            'Accuracy': m_sklearn['accuracy'],
            'Precision': m_sklearn['precision'],
            'Recall': m_sklearn['recall'],
            'F1-Score': m_sklearn['f1'],
            'Kaggle Metric (F1)': m_sklearn['kaggle_metric'],
            'Train Time (s)': round(t_train_sklearn, 3),
            'Inference Time (s)': round(t_pred_sklearn, 4),
        },
    ]

    df_comp = pd.DataFrame(rows)

    # Tampilkan juga format perbandingan metrik (delta)
    print(f"\n=======================================================")
    print(f"  TABEL PERBANDINGAN: {model_name.upper()}")
    print(f"=======================================================")
    print(df_comp.to_string(index=False))

    return df_comp


def format_comparison_table(results_df):
    """
    Ubah DataFrame perbandingan menjadi format Markdown table untuk memudahkan
    penyalinan langsung ke laporan tugas besar (.md / .tex / Word).

    Parameters
    ----------
    results_df : pd.DataFrame
        DataFrame output dari compare_models.

    Returns
    -------
    str : Representasi tabel dalam format Markdown.
    """
    return results_df.to_markdown(index=False)
