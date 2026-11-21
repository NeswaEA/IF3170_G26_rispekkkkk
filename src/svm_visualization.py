import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from models.svm import SVM


def _stratified_sample_2d(X, y, n_samples, random_state=42):
    """Mengambil subsample secara stratified agar proporsi kelas tetap terjaga di plot."""
    if len(X) <= n_samples:
        return X, y
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    chosen = []
    for cls, cnt in zip(classes, counts):
        idx = np.where(y == cls)[0]
        k = min(max(1, int(round(n_samples * (cnt / len(X))))), len(idx))
        chosen.append(rng.choice(idx, size=k, replace=False))
    sel = np.concatenate(chosen)
    rng.shuffle(sel)
    return X[sel], y[sel]


def plot_svm_kernels_2d(
    X,
    y,
    save_path="output/figures/svm_decision_boundaries.png",
    n_plot_samples=400,
    feature_indices=None,
    feature_names=None,
    C=1.0,
    degree=3,
    coef0=1.0,
    gamma="scale",
    random_state=42,
):

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64).ravel()

    X_sub, y_sub = _stratified_sample_2d(X, y, n_plot_samples, random_state=random_state)

    if feature_indices is not None:
        i, j = feature_indices
        X_2d = X_sub[:, [i, j]]
        xlabel = feature_names[0] if feature_names else f"Feature {i}"
        ylabel = feature_names[1] if feature_names else f"Feature {j}"
        suptitle = "SVM Decision Boundary, Margin, and Support Vectors (2 Selected Features)"
    else:
        pca = PCA(n_components=2, random_state=random_state)
        X_2d = pca.fit_transform(X_sub)
        var_ratio = pca.explained_variance_ratio_ * 100
        xlabel = f"PC 1 ({var_ratio[0]:.1f}% var)"
        ylabel = f"PC 2 ({var_ratio[1]:.1f}% var)"
        suptitle = "SVM Decision Boundary, Margin, and Support Vectors (PCA 2D)"

    configs = [
        ("Linear Kernel", {"kernel": "linear", "C": C}),
        (f"Polynomial Kernel (deg={degree})", {"kernel": "poly", "C": C, "degree": degree, "gamma": gamma, "coef0": coef0}),
        ("Gaussian (RBF) Kernel", {"kernel": "gaussian", "C": C, "gamma": gamma}),
    ]

    pad_x = (X_2d[:, 0].max() - X_2d[:, 0].min()) * 0.08 + 0.3
    pad_y = (X_2d[:, 1].max() - X_2d[:, 1].min()) * 0.08 + 0.3
    x_min, x_max = X_2d[:, 0].min() - pad_x, X_2d[:, 0].max() + pad_x
    y_min, y_max = X_2d[:, 1].min() - pad_y, X_2d[:, 1].max() + pad_y
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250), np.linspace(y_min, y_max, 250))
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)

    for ax, (title, params) in zip(axes, configs):
        clf = SVM(**params, max_passes=15, max_iter=1500, random_state=random_state)
        clf.fit(X_2d, y_sub)

        Z = clf.decision_function(grid).reshape(xx.shape)

        ax.contourf(xx, yy, Z >= 0, alpha=0.22, cmap=plt.cm.coolwarm)

        cs = ax.contour(
            xx, yy, Z,
            levels=[-1.0, 0.0, 1.0],
            colors=["#333333", "#000000", "#333333"],
            linestyles=["--", "-", "--"],
            linewidths=[1.2, 2.2, 1.2],
        )

        mask0 = y_sub == 0
        mask1 = y_sub == 1
        ax.scatter(X_2d[mask0, 0], X_2d[mask0, 1], c="#3b4cc0", s=26, edgecolors="white", linewidths=0.4, alpha=0.85, label="Not Canceled (0)")
        ax.scatter(X_2d[mask1, 0], X_2d[mask1, 1], c="#b40426", s=26, edgecolors="white", linewidths=0.4, alpha=0.85, label="Canceled (1)")

        sv = clf.support_vectors_
        ax.scatter(
            sv[:, 0], sv[:, 1],
            s=95, facecolors="none", edgecolors="#f5b800", linewidths=1.6,
            label=f"Support Vectors ({len(sv)})",
        )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
        ax.grid(alpha=0.2)

    plt.tight_layout()
    save_path_str = str(save_path)
    if os.path.dirname(save_path_str):
        os.makedirs(os.path.dirname(save_path_str), exist_ok=True)
    plt.savefig(save_path_str, dpi=150, bbox_inches="tight")
    plt.show()