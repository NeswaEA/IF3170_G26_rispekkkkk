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


#  1. SPLIT DATA (Stratified Split & Stratified K-Fold)

def stratified_train_val_split(X, y, test_size=0.2, seed=SEED):
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )


def get_stratified_kfold(n_splits=5, shuffle=True, seed=SEED):
    return StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed)


#  2. METRIK EVALUASI

def kaggle_metric(y_true, y_pred):
    """Metrik resmi kompetisi Kaggle: Macro F1-Score."""
    return f1_score(y_true, y_pred, average='macro', zero_division=0)


def calculate_metrics(y_true, y_pred, y_prob=None):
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


#  3. STRATIFIED K-FOLD CROSS-VALIDATION


def evaluate_cv(model_fn, X, y, n_splits=5, seed=SEED):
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


#  4. TABEL PERBANDINGAN: FROM SCRATCH vs SCIKIT-LEARN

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
    return results_df.to_markdown(index=False)
