import pickle

import numpy as np

def _is_missing(col):
    return np.array([v is None or v != v for v in col], dtype=bool)

class NaiveBayes:
    """Naive Bayes (treated as categorical)

    Kolom di num_cols didiskretisasi lebih dulu menjadi n_bins bin kuantil yang batasnya dipelajari dari train.
    Peluang dihitung dari frekuensi dengan smoothing +alpha (base alpha = 1), 
     lalu kelas dipilih dengan maximum a posteriori (MAP). 
    Nilai kosong (None/NaN) dan kategori yang tidak ada di train dilewati (di-skip saat log-likelihood).
    """

    def __init__(self, num_cols=(), n_bins=10, alpha=1.0):
        self.num_cols = num_cols
        self.n_bins = n_bins
        self.alpha = alpha

    def fit(self, X, y):
        A = np.array(X, dtype=object)
        y = np.asarray(y)
        assert A.ndim == 2 and len(A) == len(y), 'X harus 2 dimensi dan sepanjang y'
        assert set(np.unique(y)) == {0, 1}, 'y harus berisi label biner 0 dan 1'
        y = y.astype(int)

        names = getattr(X, 'columns', None)
        self.feature_names_ = None if names is None else list(names)
        self.n_features_in_ = A.shape[1]
        for c in self.num_cols:
            assert (names is not None and c in self.feature_names_) or isinstance(c, (int, np.integer)), \
                f'kolom numerik tidak dikenal: {c}'
        self.num_idx_ = np.array([self.feature_names_.index(c) if names is not None and c in self.feature_names_
                                  else int(c) for c in self.num_cols], dtype=int)
        # batas bin = kuantil train; batas yang sama digabung
        quantiles = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.bin_edges_ = [np.unique(np.nanquantile(A[:, j].astype(float), quantiles)) for j in self.num_idx_]
        A = self.discretize(X)

        self.classes_ = np.array([0, 1])
        # P(V) = (#(V) + 1) / (k + 2), smoothing juga berlaku untuk variabel kelas (tanpa parent)
        self.class_log_prior_ = np.log((np.bincount(y, minlength=2) + self.alpha) / (len(y) + 2 * self.alpha))

        # P(v|c) = (N_cv + alpha) / (N_c + alpha*K), N_c = jumlah nilai tidak kosong di kelas c
        self.categories_, self.feature_log_prob_ = [], []
        for j in range(self.n_features_in_):
            col = A[:, j]
            seen = ~_is_missing(col)
            cats = np.unique(col[seen])
            lookup = {v: k for k, v in enumerate(cats)}
            codes, ys = np.array([lookup[v] for v in col[seen]], dtype=int), y[seen]
            counts = np.array([np.bincount(codes[ys == c], minlength=len(cats)) for c in self.classes_])
            self.categories_.append(cats)
            self.feature_log_prob_.append(np.log(counts + self.alpha)
                                          - np.log(counts.sum(1, keepdims=True) + self.alpha * len(cats)))
        return self

    def discretize(self, X):
        """Salinan X (array object) dengan kolom num_cols diganti nomor bin; nilai kosong tetap NaN."""
        A = np.array(X, dtype=object)
        assert A.ndim == 2 and A.shape[1] == self.n_features_in_, \
            f'X harus punya {self.n_features_in_} kolom seperti saat fit'
        names = getattr(X, 'columns', None)
        if names is not None and self.feature_names_ is not None:
            assert list(names) == self.feature_names_, 'nama atau urutan kolom X berbeda dengan saat fit'
        for j, edges in zip(self.num_idx_, self.bin_edges_):
            x = A[:, j].astype(float)
            # nilai di luar rentang train masuk ke bin pertama atau terakhir
            A[:, j] = np.where(np.isnan(x), np.nan, np.digitize(x, edges))
        return A

    def joint_log_likelihood(self, X):
        A = self.discretize(X)
        jll = np.tile(self.class_log_prior_, (len(A), 1))
        for j, (cats, log_prob) in enumerate(zip(self.categories_, self.feature_log_prob_)):
            lookup = {v: k for k, v in enumerate(cats)}
            codes = np.array([lookup.get(v, -1) for v in A[:, j]], dtype=int)
            seen = codes >= 0
            jll[seen] += log_prob[:, codes[seen]].T
        return jll

    def predict_proba(self, X):
        jll = self.joint_log_likelihood(X)
        # P(1|x) = exp(J1 - log(e^J0 + e^J1))
        return np.exp(jll[:, 1] - np.logaddexp(jll[:, 0], jll[:, 1]))

    def predict(self, X, threshold=0.5): 
        return (self.predict_proba(X) > threshold).astype(int)

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            return pickle.load(f)
