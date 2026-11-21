import pickle

import numpy as np

# Referensi luar:
# [1] C. Elkan, "Maximum Likelihood, Logistic Regression, and Stochastic Gradient Training", 2014, bagian 5.
#     https://cseweb.ucsd.edu/~elkan/250B/logreg.pdf
# [2] J. Duchi & Y. Singer, "Efficient Online and Batch Learning Using Forward Backward Splitting", JMLR 10, 2009.
#     https://jmlr.org/papers/v10/duchi09a.html
# [3] H. Zou & T. Hastie, "Regularization and Variable Selection via the Elastic Net", JRSS-B 67(2), 2005.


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
    def __init__(self, penalty=None, lam=0.01, l1_ratio=0.5, lr=0.01, epochs=20, batch_size=1,
                 tol=None, record_history=False, random_state=42):
        assert penalty in (None, 'l1', 'l2', 'elasticnet'), f'penalty tidak dikenal: {penalty}'
        assert 0 <= l1_ratio <= 1, 'l1_ratio harus di antara 0 dan 1'
        self.penalty = penalty
        self.lam = lam
        self.l1_ratio = l1_ratio
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.tol = tol
        self.record_history = record_history
        self.random_state = random_state

    # porsi L1 di penalti (l2 = 0, l1 = 1, elasticnet = l1_ratio) [3]
    def _rho(self):
        return {'l1': 1.0, 'l2': 0.0, 'elasticnet': self.l1_ratio}[self.penalty]

    # log-loss rata-rata + penalti, buat ngecek konvergen sama early stop
    def _loss(self, X, y):
        z = X @ self.coef_ + self.intercept_
        loss = np.mean(np.logaddexp(0, z) - y * z)
        if self.penalty is not None:
            rho, w = self._rho(), self.coef_
            loss += self.lam * (rho * np.abs(w).sum() + (1 - rho) / 2 * (w @ w))
        return loss

    # nyimpen bobot & loss tiap epoch, buat bonus video kontur
    def _log(self, X, y):
        self.history_['coef'].append(self.coef_.copy())
        self.history_['intercept'].append(self.intercept_)
        self.history_['loss'].append(self._loss(X, y))

    # training pake gradient ascent, urutan data diacak tiap epoch
    # L2 = weight decay [1], L1 = soft-thresholding [2], bias ga kena penalti [1]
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
        self.history_ = {'coef': [], 'intercept': [], 'loss': []}
        if self.record_history:
            self._log(X, y)

        prev_loss = np.inf
        for epoch in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, m):
                idx = order[start:start + m]
                Xb, yb = X[idx], y[idx]
                err = yb - _sigmoid(Xb @ self.coef_ + self.intercept_)

                self.intercept_ += self.lr * err.mean()
                grad = Xb.T @ err / len(idx)
                if self.penalty is None:
                    self.coef_ += self.lr * grad
                    continue

                rho = self._rho()
                self.coef_ += self.lr * (grad - self.lam * (1 - rho) * self.coef_)
                if rho > 0:
                    shrink = self.lr * self.lam * rho
                    self.coef_ = np.sign(self.coef_) * np.maximum(np.abs(self.coef_) - shrink, 0)

            self.n_iter_ = epoch + 1
            if self.record_history:
                self._log(X, y)
            if self.tol is not None:
                loss = self._loss(X, y)
                if abs(prev_loss - loss) < self.tol:
                    break
                prev_loss = loss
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

    # save model pake pickle
    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    # load model dari file pickle
    @classmethod
    def load(cls, path):
        with open(path, 'rb') as f:
            return pickle.load(f)
