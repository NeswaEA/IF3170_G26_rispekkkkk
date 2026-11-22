import pickle

import numpy as np


class KNN:
    def __init__(self, k=5, metric='euclidean', p=2, weights='uniform', batch_size=500, feature_weights=None):
        assert metric in ('euclidean', 'manhattan', 'minkowski'), f'metric tidak dikenal: {metric}'
        assert weights in ('uniform', 'distance'), f'weights tidak dikenal: {weights}'
        self.k = k
        self.metric = metric
        self.p = p
        self.weights = weights
        self.batch_size = batch_size
        # pengali skala tiap fitur sebelum jarak dihitung; None berarti semua fitur berbobot 1
        self.feature_weights = feature_weights

    def _scale(self, X):
        X = np.asarray(X, dtype=float)
        assert not np.isnan(X).any(), 'X mengandung NaN, jalankan preprocessing dulu'
        if self.feature_weights is None:
            return X
        fw = np.asarray(self.feature_weights, dtype=float)
        assert fw.shape == (X.shape[1],) and (fw > 0).all(), 'feature_weights harus positif, satu per fitur'
        return X * fw

    def fit(self, X, y):
        y = np.asarray(y)
        assert set(np.unique(y)) <= {0, 1}, 'KNN hanya untuk label biner 0/1'
        self.X_ = self._scale(X)
        assert 1 <= self.k <= len(self.X_), f'k harus antara 1 dan {len(self.X_)}'
        self.y_ = y.astype(int)
        self.sq_norm_ = (self.X_ ** 2).sum(1)
        return self

    def _distances(self, Xb):
        if self.metric == 'euclidean':
            sq = (Xb ** 2).sum(1)[:, None] + self.sq_norm_[None, :] - 2 * Xb @ self.X_.T
            sq[sq < 1e-9] = 0
            return np.sqrt(sq)
        p = 1 if self.metric == 'manhattan' else self.p
        dist = np.zeros((len(Xb), len(self.X_)))
        diff = np.empty_like(dist)
        for j in range(Xb.shape[1]):
            np.subtract(Xb[:, j, None], self.X_[None, :, j], out=diff)
            np.abs(diff, out=diff)
            if p != 1:
                np.power(diff, p, out=diff)
            dist += diff
        return dist if p == 1 else dist ** (1 / p)

    def predict_proba(self, X):
        X = self._scale(X)
        proba = np.empty(len(X))
        for start in range(0, len(X), self.batch_size):
            dist = self._distances(X[start:start + self.batch_size])
            idx = np.argpartition(dist, self.k - 1, axis=1)[:, :self.k]
            near = np.take_along_axis(dist, idx, axis=1)
            if self.weights == 'distance':
                with np.errstate(divide='ignore'):
                    w = 1.0 / near
                exact = near == 0
                w = np.where(exact.any(1, keepdims=True), exact.astype(float), w)
            else:
                w = np.ones_like(near)
            proba[start:start + self.batch_size] = (w * self.y_[idx]).sum(1) / w.sum(1)
        return proba

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) > threshold).astype(int)

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            return pickle.load(f)