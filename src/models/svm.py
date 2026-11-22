import os
import pickle
import numpy as np


class SVM:
    def __init__(
        self,
        kernel="rbf",
        C=1.0,
        gamma="scale",
        degree=3,
        coef0=1.0,
        tol=1e-3,
        max_passes=10,
        max_iter=1000,
        max_samples=5000,
        batch_size=1024,
        random_state=42,
    ):
        self.kernel = "rbf" if kernel == "gaussian" else kernel
        self.C = float(C)
        self.gamma = gamma
        self.degree = int(degree)  
        self.coef0 = float(coef0)  
        self.tol = float(tol)
        self.max_passes = int(max_passes)
        self.max_iter = int(max_iter)
        self.max_samples = max_samples
        self.batch_size = int(batch_size)
        self.random_state = random_state

        self.alphas_ = None
        self.support_vectors_ = None
        self.support_vector_labels_ = None
        self.w_ = None  
        self.b_ = 0.0
        self._gamma_val = None

    def _resolve_gamma(self, X):
        n_features = X.shape[1]
        if isinstance(self.gamma, str):
            if self.gamma == "scale":
                var = np.var(X)
                return 1.0 / (n_features * var) if var > 0 else 1.0
            elif self.gamma == "auto":
                return 1.0 / n_features
            raise ValueError(f"Nilai gamma tidak valid: {self.gamma}")
        return float(self.gamma)

    def _kernel_function(self, X1, X2):
        if self.kernel == "linear":
            return X1 @ X2.T
        elif self.kernel == "poly":
            return (self._gamma_val * (X1 @ X2.T) + self.coef0) ** self.degree
        elif self.kernel == "rbf":
            X1_sq = np.sum(X1 ** 2, axis=1, keepdims=True)
            X2_sq = np.sum(X2 ** 2, axis=1, keepdims=True).T
            sq_dist = np.maximum(X1_sq + X2_sq - 2.0 * (X1 @ X2.T), 0.0)
            return np.exp(-self._gamma_val * sq_dist)
        raise ValueError(f"Kernel tidak didukung: {self.kernel}")

    def _stratified_subsample(self, X, y, rng):
        n_samples = X.shape[0]
        if self.max_samples is None or n_samples <= self.max_samples:
            return X, y

        classes, counts = np.unique(y, return_counts=True)
        chosen_idx = []
        for cls, cnt in zip(classes, counts):
            cls_idx = np.where(y == cls)[0]
            n_take = min(max(1, int(round(self.max_samples * (cnt / n_samples)))), len(cls_idx))
            chosen_idx.append(rng.choice(cls_idx, size=n_take, replace=False))

        idx = np.concatenate(chosen_idx)
        rng.shuffle(idx)
        return X[idx], y[idx]

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64).ravel()

        rng = np.random.default_rng(self.random_state)
        X, y = self._stratified_subsample(X, y, rng)

        y_signed = np.where(y <= 0, -1.0, 1.0)
        n_samples = X.shape[0]

        self._gamma_val = self._resolve_gamma(X)
        K = self._kernel_function(X, X)

        alphas = np.zeros(n_samples, dtype=np.float64)
        b = 0.0
        errors = -y_signed.copy() 

        passes = 0
        it = 0

        while passes < self.max_passes and it < self.max_iter:
            num_changed = 0
            it += 1

            for i in range(n_samples):
                E_i, y_i, alpha_i = errors[i], y_signed[i], alphas[i]

                if (y_i * E_i < -self.tol and alpha_i < self.C) or (
                    y_i * E_i > self.tol and alpha_i > 0.0
                ):
                    j = rng.integers(0, n_samples - 1)
                    if j >= i:
                        j += 1

                    E_j, y_j, alpha_j = errors[j], y_signed[j], alphas[j]
                    alpha_i_old, alpha_j_old = alpha_i, alpha_j

                    if y_i != y_j:
                        L = max(0.0, alpha_j - alpha_i)
                        H = min(self.C, self.C + alpha_j - alpha_i)
                    else:
                        L = max(0.0, alpha_i + alpha_j - self.C)
                        H = min(self.C, alpha_i + alpha_j)

                    if L == H:
                        continue

                    eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= 0.0:
                        continue

                    alpha_j_new = np.clip(alpha_j - (y_j * (E_i - E_j)) / eta, L, H)
                    if abs(alpha_j_new - alpha_j_old) < 1e-5:
                        continue

                    alpha_i_new = alpha_i + y_i * y_j * (alpha_j_old - alpha_j_new)

                    b1 = (
                        b - E_i
                        - y_i * (alpha_i_new - alpha_i_old) * K[i, i]
                        - y_j * (alpha_j_new - alpha_j_old) * K[i, j]
                    )
                    b2 = (
                        b - E_j
                        - y_i * (alpha_i_new - alpha_i_old) * K[i, j]
                        - y_j * (alpha_j_new - alpha_j_old) * K[j, j]
                    )

                    if 0.0 < alpha_i_new < self.C:
                        b_new = b1
                    elif 0.0 < alpha_j_new < self.C:
                        b_new = b2
                    else:
                        b_new = 0.5 * (b1 + b2)

                    errors += (
                        y_i * (alpha_i_new - alpha_i_old) * K[:, i]
                        + y_j * (alpha_j_new - alpha_j_old) * K[:, j]
                        + (b_new - b)
                    )
                    alphas[i], alphas[j], b = alpha_i_new, alpha_j_new, b_new
                    num_changed += 1

            passes = passes + 1 if num_changed == 0 else 0

        sv_mask = alphas > 1e-5
        self.alphas_ = alphas[sv_mask]
        self.support_vectors_ = X[sv_mask]
        self.support_vector_labels_ = y_signed[sv_mask]

        margin_mask = (self.alphas_ > 1e-5) & (self.alphas_ < self.C - 1e-5)
        if np.any(margin_mask):
            K_sv = K[sv_mask][:, sv_mask]
            b_vals = self.support_vector_labels_[margin_mask] - (
                (self.alphas_ * self.support_vector_labels_) @ K_sv[:, margin_mask]
            )
            self.b_ = float(np.mean(b_vals))
        else:
            self.b_ = float(b)

        if self.kernel == "linear":
            self.w_ = np.sum(
                (self.alphas_ * self.support_vector_labels_)[:, None] * self.support_vectors_,
                axis=0,
            )
        else:
            self.w_ = None

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.w_ is not None:
            return X @ self.w_ + self.b_

        n_samples = X.shape[0]
        scores = np.empty(n_samples, dtype=np.float64)
        weights = self.alphas_ * self.support_vector_labels_

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            K_batch = self._kernel_function(X[start:end], self.support_vectors_)
            scores[start:end] = K_batch @ weights + self.b_

        return scores

    def predict(self, X):
        return (self.decision_function(X) >= 0.0).astype(np.int64)

    def predict_proba(self, X):
        scores = np.clip(self.decision_function(X), -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-scores))

    def save(self, path):
        path_str = str(path)
        parent = os.path.dirname(path_str)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path_str, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(str(path), "rb") as f:
            return pickle.load(f)