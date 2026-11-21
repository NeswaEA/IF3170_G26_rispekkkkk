import numpy as np


# sigmoid, z >= 0 sama z < 0 dipisah biar exp-nya ga overflow
def _sigmoid(z):
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class LogisticRegression:
    # batch_size=1 -> update per satu data, None -> full batch
    def __init__(self, lr=0.01, epochs=20, batch_size=1, random_state=42):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    # training pake gradient ascent, urutan data diacak tiap epoch
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        assert set(np.unique(y)) <= {0, 1}, 'label harus 0/1'
        assert not np.isnan(X).any(), 'X mengandung NaN, jalankan preprocessing dulu'
        y = y.astype(float)
        n, d = X.shape
        m = n if self.batch_size is None else self.batch_size
        rng = np.random.default_rng(self.random_state)

        self.coef_ = np.zeros(d)
        self.intercept_ = 0.0

        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, m):
                idx = order[start:start + m]
                Xb, yb = X[idx], y[idx]
                err = yb - _sigmoid(Xb @ self.coef_ + self.intercept_)

                self.intercept_ += self.lr * err.mean()
                self.coef_ += self.lr * Xb.T @ err / len(idx)

        return self

    # b^T x doang, belum disigmoid
    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_

    # peluang kelas 1 (batal)
    def predict_proba(self, X):
        return _sigmoid(self.decision_function(X))

    # p >= threshold dianggap kelas 1
    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
