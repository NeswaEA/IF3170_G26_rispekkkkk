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
        max_samples=None,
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
        """Menghitung fungsi kernel K(x_i, x_j) sesuai Slide 44."""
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