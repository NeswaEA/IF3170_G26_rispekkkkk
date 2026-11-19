"""Decision Tree Learning — C4.5 from scratch.

Implementasi algoritma C4.5 (Quinlan, 1993) dari nol. Library yang dipakai
hanya NumPy untuk perhitungan matematis.

Fitur utama:
  - Information Gain Ratio untuk pemilihan atribut
  - Penanganan atribut numerik (binary split pada threshold terbaik)
  - Penanganan atribut kategorikal (multi-way split)
  - Penanganan missing values: saat training, instance dengan nilai kosong
    didistribusikan ke semua cabang secara proporsional (fractional instances).
    Saat prediksi, instance dengan nilai kosong dikirim ke semua cabang dan
    hasilnya diagregasi berdasarkan proporsi.
  - Pruning: post-pruning dengan cost-complexity (ccp_alpha) mirip sklearn

Referensi:
  [1] J. R. Quinlan, "C4.5: Programs for Machine Learning," Morgan Kaufmann, 1993.
  [2] N. U. Maulidevi, Video IF3270 DTL-01 s.d. DTL-05, YouTube, 2021.
"""

import json
import numpy as np
import pickle


# ---------------------------------------------------------------------------
#  Node: representasi internal pohon keputusan
# ---------------------------------------------------------------------------

class _LeafNode:
    """Daun: menyimpan label kelas mayoritas dan distribusi kelas."""

    __slots__ = ('label', 'counts', 'n_samples')

    def __init__(self, label, counts, n_samples):
        self.label = label          # int — label kelas prediksi
        self.counts = counts        # dict {label: weighted_count}
        self.n_samples = n_samples  # float — total weighted samples


class _InternalNode:
    """Node internal: menyimpan atribut split dan anak-anaknya."""

    __slots__ = ('feature', 'is_numeric', 'threshold', 'children',
                 'child_weights', 'default_label', 'counts', 'n_samples')

    def __init__(self, feature, is_numeric, threshold, children,
                 child_weights, default_label, counts, n_samples):
        self.feature = feature              # int — indeks kolom
        self.is_numeric = is_numeric        # bool
        self.threshold = threshold          # float | None
        self.children = children            # dict {value: node}
        self.child_weights = child_weights  # dict {value: float proportion}
        self.default_label = default_label  # int — label mayoritas node ini
        self.counts = counts                # dict {label: weighted_count}
        self.n_samples = n_samples          # float


# ---------------------------------------------------------------------------
#  Fungsi-fungsi utilitas entropy & information gain ratio
# ---------------------------------------------------------------------------

def _entropy(counts_arr):
    """Hitung entropy dari array jumlah per kelas (weighted)."""
    total = counts_arr.sum()
    if total == 0:
        return 0.0
    probs = counts_arr / total
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def _weighted_entropy(subsets_counts, weights):
    """Entropy rata-rata tertimbang dari beberapa subset."""
    total = weights.sum()
    if total == 0:
        return 0.0
    ent = 0.0
    for i in range(len(subsets_counts)):
        if weights[i] > 0:
            ent += (weights[i] / total) * _entropy(subsets_counts[i])
    return ent


def _split_info(weights):
    """Split Information untuk normalisasi gain ratio."""
    total = weights.sum()
    if total == 0:
        return 0.0
    si = 0.0
    for w in weights:
        if w > 0:
            ratio = w / total
            si -= ratio * np.log2(ratio)
    return si


# ---------------------------------------------------------------------------
#  C4.5 Decision Tree Classifier
# ---------------------------------------------------------------------------

class C45Classifier:
    """
    Decision Tree Classifier menggunakan algoritma C4.5.

    Parameters
    ----------
    max_depth : int or None
        Kedalaman maksimum pohon. None berarti tidak dibatasi.
    min_samples_split : int
        Jumlah minimum sampel agar sebuah node di-split.
    min_samples_leaf : int
        Jumlah minimum sampel di setiap daun setelah split.
    ccp_alpha : float
        Cost-complexity pruning parameter. 0.0 berarti tanpa pruning.
    categorical_features : list of int or None
        Indeks kolom yang bersifat kategorikal. Jika None, semua kolom
        dianggap numerik.
    """

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 ccp_alpha=0.0, class_weight=None, laplace_smoothing=False,
                 categorical_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.ccp_alpha = ccp_alpha
        self.class_weight = class_weight
        self.laplace_smoothing = laplace_smoothing
        self.categorical_features = categorical_features
        self.tree_ = None
        self.classes_ = None
        self.n_features_ = None
        self.feature_names_ = None

    # ------------------------------------------------------------------
    #  FIT
    # ------------------------------------------------------------------

    def fit(self, X, y, feature_names=None):
        """
        Bangun pohon keputusan dari data training.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Data fitur. Boleh berisi NaN (missing values) dan string
            (categorical).
        y : array-like of shape (n_samples,)
            Label target (integer 0/1).
        feature_names : list of str, optional
            Nama kolom fitur untuk visualisasi.
        """
        # Konversi ke numpy object array agar bisa menampung campuran tipe
        if hasattr(X, 'values'):
            X = X.values
        X = np.array(X, dtype=object)
        y = np.asarray(y, dtype=int)

        self.n_features_ = X.shape[1]
        self.classes_ = np.unique(y)
        self.feature_names_ = (feature_names if feature_names is not None
                               else [f'feature_{i}' for i in range(self.n_features_)])

        if self.categorical_features is None:
            self._cat_mask = np.zeros(self.n_features_, dtype=bool)
        else:
            self._cat_mask = np.zeros(self.n_features_, dtype=bool)
            for idx in self.categorical_features:
                self._cat_mask[idx] = True

        # Inisialisasi bobot instance (mendukung class_weight untuk imbalanced & cost-sensitive)
        if self.class_weight is None:
            weights = np.ones(len(y), dtype=float)
        elif self.class_weight == 'balanced':
            weights = np.ones(len(y), dtype=float)
            n_samples = len(y)
            n_classes = len(self.classes_)
            for cls in self.classes_:
                cls_count = np.sum(y == cls)
                if cls_count > 0:
                    cls_weight = n_samples / (n_classes * cls_count)
                    weights[y == cls] = cls_weight
        elif isinstance(self.class_weight, dict):
            weights = np.ones(len(y), dtype=float)
            for cls, w in self.class_weight.items():
                weights[y == cls] = float(w)
        else:
            weights = np.ones(len(y), dtype=float)

        # Bangun pohon secara rekursif
        self.tree_ = self._build_tree(X, y, weights, depth=0)

        # Post-pruning jika ccp_alpha > 0
        if self.ccp_alpha > 0 and self.tree_ is not None:
            self.tree_, _ = self._prune(self.tree_)

        return self

    # ------------------------------------------------------------------
    #  Membangun pohon secara rekursif
    # ------------------------------------------------------------------

    def _build_tree(self, X, y, weights, depth):
        """Bangun subtree secara rekursif."""
        n_samples = weights.sum()
        counts = self._class_counts(y, weights)
        majority_label = max(counts, key=counts.get)

        # --- Kondisi berhenti ---
        # 1. Semua sampel memiliki kelas yang sama
        unique_classes = np.unique(y)
        if len(unique_classes) == 1:
            return _LeafNode(unique_classes[0], counts, n_samples)

        # 2. Tidak ada fitur yang tersisa (atau semua fitur bernilai konstan
        #    pada sampel yang ada)
        # 3. Kedalaman maksimum tercapai
        if (self.max_depth is not None and depth >= self.max_depth):
            return _LeafNode(majority_label, counts, n_samples)

        # 4. Jumlah sampel kurang dari threshold
        if n_samples < self.min_samples_split:
            return _LeafNode(majority_label, counts, n_samples)

        # Cari split terbaik
        best = self._find_best_split(X, y, weights)

        if best is None:
            return _LeafNode(majority_label, counts, n_samples)

        feature_idx, is_numeric, threshold, partitions = best

        # Periksa min_samples_leaf
        valid = True
        for key, (mask, frac_weights) in partitions.items():
            leaf_weight = frac_weights.sum()
            if leaf_weight < self.min_samples_leaf:
                valid = False
                break
        if not valid:
            return _LeafNode(majority_label, counts, n_samples)

        # Bangun anak secara rekursif
        children = {}
        child_weights_map = {}
        for key, (mask, frac_weights) in partitions.items():
            child_w = frac_weights.sum()
            child_weights_map[key] = child_w
            children[key] = self._build_tree(X[mask], y[mask], frac_weights,
                                             depth + 1)

        return _InternalNode(
            feature=feature_idx,
            is_numeric=is_numeric,
            threshold=threshold,
            children=children,
            child_weights=child_weights_map,
            default_label=majority_label,
            counts=counts,
            n_samples=n_samples,
        )

    # ------------------------------------------------------------------
    #  Mencari split terbaik (gain ratio)
    # ------------------------------------------------------------------

    def _find_best_split(self, X, y, weights):
        """
        Cari atribut dan threshold yang menghasilkan gain ratio tertinggi.

        Returns
        -------
        (feature_idx, is_numeric, threshold, partitions) atau None
        """
        n_samples, n_features = X.shape
        total_weight = weights.sum()
        if total_weight == 0:
            return None

        # Entropy sebelum split
        parent_counts = self._class_counts_arr(y, weights)
        parent_entropy = _entropy(parent_counts)

        if parent_entropy == 0:
            return None

        best_gain_ratio = -1.0
        best_result = None

        # Hitung rata-rata gain untuk threshold gain ratio
        gains = []

        for feat_idx in range(n_features):
            col = X[:, feat_idx]

            # Identifikasi missing values
            missing_mask = self._is_missing(col)
            known_mask = ~missing_mask

            n_known = weights[known_mask].sum()
            if n_known == 0:
                continue

            fraction_known = n_known / total_weight

            if self._cat_mask[feat_idx]:
                # --- Atribut Kategorikal: multi-way split ---
                result = self._eval_categorical_split(
                    col, y, weights, known_mask, missing_mask,
                    parent_entropy, fraction_known, feat_idx
                )
            else:
                # --- Atribut Numerik: binary split ---
                result = self._eval_numeric_split(
                    col, y, weights, known_mask, missing_mask,
                    parent_entropy, fraction_known, feat_idx
                )

            if result is not None:
                gain_ratio, info = result
                gains.append(gain_ratio)
                if gain_ratio > best_gain_ratio:
                    best_gain_ratio = gain_ratio
                    best_result = info

        if best_result is None or best_gain_ratio <= 0:
            return None

        return best_result

    def _eval_categorical_split(self, col, y, weights, known_mask, missing_mask,
                                parent_entropy, fraction_known, feat_idx):
        """Evaluasi split kategorikal dan return (gain_ratio, info) atau None."""
        known_vals = col[known_mask]
        unique_vals = np.unique(known_vals)

        if len(unique_vals) <= 1:
            return None

        # Hitung subset counts dan weights per kategori
        subsets_counts = []
        subset_weights = []
        partitions_known = {}

        for val in unique_vals:
            val_mask = known_mask & (col == val)
            w = weights[val_mask].sum()
            subset_weights.append(w)
            subsets_counts.append(self._class_counts_arr(y[val_mask], weights[val_mask]))
            partitions_known[val] = val_mask

        subset_weights = np.array(subset_weights)
        subsets_counts = np.array(subsets_counts)

        # Information Gain (disesuaikan untuk fraction known)
        weighted_ent = _weighted_entropy(subsets_counts, subset_weights)
        gain = fraction_known * (parent_entropy - weighted_ent)

        if gain <= 0:
            return None

        # Split Info — termasuk proporsi missing sebagai cabang tersendiri
        si_weights = list(subset_weights)
        missing_weight = weights[missing_mask].sum()
        if missing_weight > 0:
            si_weights.append(missing_weight)
        split_info = _split_info(np.array(si_weights))

        if split_info == 0:
            return None

        gain_ratio = gain / split_info

        # Bangun partitions dengan distribusi missing values
        total_known_w = subset_weights.sum()
        partitions = {}
        for i, val in enumerate(unique_vals):
            known_indices = np.where(partitions_known[val])[0]
            missing_indices = np.where(missing_mask)[0]
            all_indices = np.concatenate([known_indices, missing_indices])

            # Weight: known instances tetap, missing instances terdistribusi
            new_weights = np.empty(len(all_indices), dtype=float)
            new_weights[:len(known_indices)] = weights[known_indices]
            if len(missing_indices) > 0 and total_known_w > 0:
                prop = subset_weights[i] / total_known_w
                new_weights[len(known_indices):] = weights[missing_indices] * prop
            elif len(missing_indices) > 0:
                new_weights[len(known_indices):] = 0.0

            # Mask ke seluruh array — gunakan indices
            combined_mask = np.zeros(len(col), dtype=bool)
            combined_mask[all_indices] = True

            partitions[val] = (combined_mask, self._reweight(weights, combined_mask,
                                                             known_indices, missing_indices,
                                                             subset_weights[i] / total_known_w if total_known_w > 0 else 0))

        info = (feat_idx, False, None, partitions)
        return gain_ratio, info

    def _eval_numeric_split(self, col, y, weights, known_mask, missing_mask,
                            parent_entropy, fraction_known, feat_idx):
        """Evaluasi split numerik (binary) dan return (gain_ratio, info) atau None."""
        known_indices = np.where(known_mask)[0]
        if len(known_indices) < 2:
            return None

        # Konversi ke float
        vals = col[known_indices].astype(float)
        w = weights[known_indices]
        labels = y[known_indices]

        # Sortir berdasarkan nilai
        sort_idx = np.argsort(vals)
        sorted_vals = vals[sort_idx]
        sorted_labels = labels[sort_idx]
        sorted_weights = w[sort_idx]

        # Cari semua threshold kandidat (titik tengah antara nilai berbeda
        # berturut-turut dengan label berbeda — optimisasi C4.5)
        best_threshold = None
        best_gain = -1.0
        best_left_w = 0.0
        best_right_w = 0.0

        # Kumulatif counts per kelas di kiri
        n_classes = len(self.classes_)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        left_counts = np.zeros(n_classes, dtype=float)
        total_counts = np.zeros(n_classes, dtype=float)
        for i in range(len(sorted_labels)):
            total_counts[class_to_idx[sorted_labels[i]]] += sorted_weights[i]

        total_known_w = sorted_weights.sum()
        left_w = 0.0

        for i in range(len(sorted_vals) - 1):
            ci = class_to_idx[sorted_labels[i]]
            left_counts[ci] += sorted_weights[i]
            left_w += sorted_weights[i]

            # Hanya evaluasi di batas nilai berbeda
            if sorted_vals[i] == sorted_vals[i + 1]:
                continue

            right_counts = total_counts - left_counts
            right_w = total_known_w - left_w

            if left_w < self.min_samples_leaf or right_w < self.min_samples_leaf:
                continue

            # Gain
            left_ent = _entropy(left_counts)
            right_ent = _entropy(right_counts)
            w_ent = (left_w * left_ent + right_w * right_ent) / total_known_w
            gain = fraction_known * (parent_entropy - w_ent)

            if gain > best_gain:
                best_gain = gain
                best_threshold = (sorted_vals[i] + sorted_vals[i + 1]) / 2.0
                best_left_w = left_w
                best_right_w = right_w

        if best_threshold is None or best_gain <= 0:
            return None

        # Split Info
        missing_weight = weights[missing_mask].sum()
        si_arr = [best_left_w, best_right_w]
        if missing_weight > 0:
            si_arr.append(missing_weight)
        split_info = _split_info(np.array(si_arr))

        if split_info == 0:
            return None

        gain_ratio = best_gain / split_info

        # Bangun partitions
        threshold = best_threshold
        left_known = known_mask & (col.astype(float) <= threshold)
        right_known = known_mask & (col.astype(float) > threshold)
        missing_indices = np.where(missing_mask)[0]
        left_known_indices = np.where(left_known)[0]
        right_known_indices = np.where(right_known)[0]

        total_known_w = best_left_w + best_right_w
        left_prop = best_left_w / total_known_w if total_known_w > 0 else 0.5
        right_prop = best_right_w / total_known_w if total_known_w > 0 else 0.5

        # Left partition
        left_all = np.zeros(len(col), dtype=bool)
        left_all[left_known_indices] = True
        left_all[missing_indices] = True
        left_new_w = self._reweight(weights, left_all,
                                    left_known_indices, missing_indices, left_prop)

        # Right partition
        right_all = np.zeros(len(col), dtype=bool)
        right_all[right_known_indices] = True
        right_all[missing_indices] = True
        right_new_w = self._reweight(weights, right_all,
                                     right_known_indices, missing_indices, right_prop)

        partitions = {
            '<=': (left_all, left_new_w),
            '>': (right_all, right_new_w),
        }

        info = (feat_idx, True, threshold, partitions)
        return gain_ratio, info

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------

    def _reweight(self, weights, combined_mask, known_indices, missing_indices, proportion):
        """Buat array weight baru: known tetap, missing dikali proporsi."""
        indices = np.where(combined_mask)[0]
        new_w = np.empty(len(indices), dtype=float)

        known_set = set(known_indices)
        for i, idx in enumerate(indices):
            if idx in known_set:
                new_w[i] = weights[idx]
            else:
                new_w[i] = weights[idx] * proportion
        return new_w

    def _class_counts(self, y, weights):
        """Return dict {label: weighted_count}."""
        counts = {}
        for label in self.classes_:
            mask = y == label
            counts[label] = weights[mask].sum()
        return counts

    def _class_counts_arr(self, y, weights):
        """Return numpy array of weighted counts per class."""
        arr = np.zeros(len(self.classes_), dtype=float)
        for i, label in enumerate(self.classes_):
            mask = y == label
            arr[i] = weights[mask].sum()
        return arr

    def _is_missing(self, col):
        """Cek apakah nilai dalam kolom adalah missing (None, NaN, atau 'nan')."""
        mask = np.zeros(len(col), dtype=bool)
        for i, val in enumerate(col):
            if val is None:
                mask[i] = True
            elif isinstance(val, float) and np.isnan(val):
                mask[i] = True
            elif isinstance(val, str) and val.lower() == 'nan':
                mask[i] = True
        return mask

    # ------------------------------------------------------------------
    #  Post-pruning (Cost-Complexity / Minimal Cost-Complexity Pruning)
    # ------------------------------------------------------------------

    def _prune(self, node):
        """Minimal cost-complexity pruning with ccp_alpha. Returns (pruned_node, cost)."""
        if isinstance(node, _LeafNode):
            return node, self._leaf_cost(node)

        # Prune children first
        subtree_cost = 0.0
        for key in list(node.children.keys()):
            pruned_child, child_cost = self._prune(node.children[key])
            node.children[key] = pruned_child
            subtree_cost += child_cost

        # Cost of replacing this subtree with a leaf
        leaf_cost = self._leaf_cost(node)

        # Effective alpha
        n_leaves = self._count_leaves(node)
        if n_leaves <= 1:
            return node, subtree_cost

        alpha_eff = (leaf_cost - subtree_cost) / (n_leaves - 1)

        if alpha_eff <= self.ccp_alpha:
            # Replace subtree with leaf
            majority = max(node.counts, key=node.counts.get)
            new_leaf = _LeafNode(majority, node.counts, node.n_samples)
            return new_leaf, leaf_cost

        return node, subtree_cost

    def _leaf_cost(self, node):
        """Misclassification cost of a leaf (weighted)."""
        if node.n_samples == 0:
            return 0.0
        majority_count = max(node.counts.values())
        return (node.n_samples - majority_count) / node.n_samples * node.n_samples

    def _count_leaves(self, node):
        """Hitung jumlah daun di subtree."""
        if isinstance(node, _LeafNode):
            return 1
        total = 0
        for child in node.children.values():
            total += self._count_leaves(child)
        return total

    # ------------------------------------------------------------------
    #  PREDICT
    # ------------------------------------------------------------------

    def predict(self, X):
        """
        Prediksi label kelas untuk data X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)

        Returns
        -------
        predictions : np.ndarray of shape (n_samples,)
        """
        if hasattr(X, 'values'):
            X = X.values
        X = np.array(X, dtype=object)

        predictions = np.empty(X.shape[0], dtype=int)
        for i in range(X.shape[0]):
            predictions[i] = self._predict_one(X[i], self.tree_)
        return predictions

    def predict_proba(self, X):
        """
        Prediksi probabilitas kelas untuk data X.

        Returns
        -------
        proba : np.ndarray of shape (n_samples, n_classes)
        """
        if hasattr(X, 'values'):
            X = X.values
        X = np.array(X, dtype=object)

        proba = np.empty((X.shape[0], len(self.classes_)), dtype=float)
        for i in range(X.shape[0]):
            counts = self._predict_one_proba(X[i], self.tree_, weight=1.0)
            total = sum(counts.values())
            if total > 0:
                for j, cls in enumerate(self.classes_):
                    proba[i, j] = counts.get(cls, 0.0) / total
            else:
                proba[i] = 1.0 / len(self.classes_)
        return proba

    def _predict_one(self, x, node):
        """Prediksi satu instance. Missing values dikirim ke semua cabang."""
        if isinstance(node, _LeafNode):
            return node.label

        feat_val = x[node.feature]
        is_missing = (feat_val is None or
                      (isinstance(feat_val, float) and np.isnan(feat_val)))

        if is_missing:
            # Distribusikan ke semua cabang, agregasi berdasarkan weight
            counts = {}
            total_w = sum(node.child_weights.values())
            for key, child in node.children.items():
                prop = node.child_weights[key] / total_w if total_w > 0 else 0
                label = self._predict_one(x, child)
                counts[label] = counts.get(label, 0) + prop
            return max(counts, key=counts.get)

        if node.is_numeric:
            try:
                val = float(feat_val)
            except (ValueError, TypeError):
                return node.default_label
            if val <= node.threshold:
                return self._predict_one(x, node.children['<='])
            else:
                return self._predict_one(x, node.children['>'])
        else:
            if feat_val in node.children:
                return self._predict_one(x, node.children[feat_val])
            else:
                # Kategori tak dikenal: kembalikan label mayoritas
                return node.default_label

    def _predict_one_proba(self, x, node, weight):
        """Prediksi probabilitas satu instance dengan fractional routing."""
        if isinstance(node, _LeafNode):
            total = sum(node.counts.values())
            n_classes = len(self.classes_)
            if self.laplace_smoothing:
                # Laplace correction (m=1 per class): P = (count + 1) / (total + K)
                denom = total + n_classes
                return {cls: weight * ((node.counts.get(cls, 0.0) + 1.0) / denom)
                        for cls in self.classes_}
            else:
                if total == 0:
                    return {cls: weight / n_classes for cls in self.classes_}
                return {cls: weight * (node.counts.get(cls, 0.0) / total) for cls in self.classes_}

        feat_val = x[node.feature]
        is_missing = (feat_val is None or
                      (isinstance(feat_val, float) and np.isnan(feat_val)))

        if is_missing:
            # Distribusikan ke semua cabang
            total_w = sum(node.child_weights.values())
            combined = {}
            for key, child in node.children.items():
                prop = node.child_weights[key] / total_w if total_w > 0 else 0
                child_proba = self._predict_one_proba(x, child, weight * prop)
                for cls, p in child_proba.items():
                    combined[cls] = combined.get(cls, 0) + p
            return combined

        if node.is_numeric:
            try:
                val = float(feat_val)
            except (ValueError, TypeError):
                total = sum(node.counts.values())
                return {cls: weight * (node.counts.get(cls, 0) / total)
                        for cls in self.classes_} if total > 0 else {cls: weight / len(self.classes_) for cls in self.classes_}
            if val <= node.threshold:
                return self._predict_one_proba(x, node.children['<='], weight)
            else:
                return self._predict_one_proba(x, node.children['>'], weight)
        else:
            if feat_val in node.children:
                return self._predict_one_proba(x, node.children[feat_val], weight)
            else:
                total = sum(node.counts.values())
                if total > 0:
                    return {cls: weight * (node.counts.get(cls, 0) / total)
                            for cls in self.classes_}
                return {cls: weight / len(self.classes_) for cls in self.classes_}

    # ------------------------------------------------------------------
    #  SCORE
    # ------------------------------------------------------------------

    def score(self, X, y):
        """Akurasi prediksi."""
        preds = self.predict(X)
        y = np.asarray(y, dtype=int)
        return np.mean(preds == y)

    # ------------------------------------------------------------------
    #  SAVE / LOAD
    # ------------------------------------------------------------------

    def save(self, filepath):
        """Simpan model ke file menggunakan pickle."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath):
        """Muat model dari file pickle."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)

    # ------------------------------------------------------------------
    #  VISUALISASI (representasi teks dan grafik)
    # ------------------------------------------------------------------

    def print_tree(self, max_depth=None):
        """Cetak pohon keputusan dalam format teks hierarkis di terminal/stdout."""
        self._print_node(self.tree_, indent=0, max_depth=max_depth)

    def _print_node(self, node, indent, max_depth):
        prefix = "  " * indent
        if isinstance(node, _LeafNode):
            print(f"{prefix}→ class={node.label}  (n={node.n_samples:.1f}, counts={node.counts})")
            return

        if max_depth is not None and indent >= max_depth:
            print(f"{prefix}→ class={node.default_label}  [pruned] (n={node.n_samples:.1f})")
            return

        fname = self.feature_names_[node.feature] if self.feature_names_ else f"X[{node.feature}]"
        for key, child in node.children.items():
            if node.is_numeric:
                print(f"{prefix}[{fname} {key} {node.threshold:.4f}]  (n={node.child_weights.get(key, 0):.1f})")
            else:
                print(f"{prefix}[{fname} == {key}]  (n={node.child_weights.get(key, 0):.1f})")
            self._print_node(child, indent + 1, max_depth)

    def plot_tree(self, max_depth=3, figsize=(16, 9), save_path=None):
        """
        Visualisasikan gambar diagram percabangan pohon keputusan menggunakan Matplotlib.
        Memenuhi spesifikasi Bonus 2 DTL (parameter top-N percabangan).

        Parameters
        ----------
        max_depth : int, default=3
            Jumlah kedalaman (top-N) percabangan yang ditampilkan pada gambar.
        figsize : tuple, default=(16, 9)
            Ukuran figur diagram.
        save_path : str or Path, optional
            Path berkas gambar tujuan (misal 'output/figures/dtl_tree.png').

        Returns
        -------
        fig : matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt
        from pathlib import Path

        if self.tree_ is None:
            raise ValueError("Model belum di-fit!")

        fig, ax = plt.subplots(figsize=figsize)
        ax.axis('off')

        def _get_width(node, d):
            if isinstance(node, _LeafNode) or d >= max_depth:
                return 1
            w = sum(_get_width(child, d + 1) for child in node.children.values())
            return max(w, 1)

        def _draw(node, d, x_left, x_right, y, parent_pt=None, edge_label=None):
            x = (x_left + x_right) / 2.0
            
            # Hubungkan garis dari parent ke child
            if parent_pt is not None:
                px, py = parent_pt
                ax.plot([px, x], [py, y], color='#607D8B', lw=1.5, zorder=1)
                if edge_label is not None:
                    mid_x = (px + x) / 2.0
                    mid_y = (py + y) / 2.0
                    ax.text(mid_x, mid_y, str(edge_label),
                            fontsize=8, ha='center', va='center',
                            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#CFD8DC', lw=0.8),
                            zorder=3)

            is_leaf = isinstance(node, _LeafNode)
            reached_depth = (d >= max_depth)

            if is_leaf or reached_depth:
                if is_leaf:
                    label = node.label
                    cls_name = "Not Canceled" if label == 0 else "Canceled"
                    fc = '#E8F5E9' if label == 0 else '#FFEBEE'
                    ec = '#2E7D32' if label == 0 else '#C62828'
                    text = f"Daun: {cls_name} ({label})\nn = {node.n_samples:.0f}"
                else:
                    maj = node.default_label
                    cls_name = "Not Canceled" if maj == 0 else "Canceled"
                    fc = '#FFF9C4'
                    ec = '#FBC02D'
                    text = f"Subtree [depth > {max_depth}]\nMayoritas: {cls_name} ({maj})\nn = {node.n_samples:.0f}"

                ax.text(x, y, text, fontsize=9, ha='center', va='center',
                        bbox=dict(boxstyle='round,pad=0.4', facecolor=fc, edgecolor=ec, lw=1.5),
                        zorder=2)
                return

            fname = self.feature_names_[node.feature] if self.feature_names_ else f"X[{node.feature}]"
            fc = '#E1F5FE'
            ec = '#0288D1'
            text = f"[{fname}]\nn = {node.n_samples:.0f}"
            ax.text(x, y, text, fontsize=9, fontweight='bold', ha='center', va='center',
                    bbox=dict(boxstyle='square,pad=0.5', facecolor=fc, edgecolor=ec, lw=1.5),
                    zorder=2)

            children_keys = list(node.children.keys())
            widths = [_get_width(node.children[k], d + 1) for k in children_keys]
            sum_w = sum(widths)
            curr_left = x_left
            y_next = y - (1.0 / (max_depth + 1))

            for k, w in zip(children_keys, widths):
                span = (x_right - x_left) * (w / sum_w)
                child_right = curr_left + span
                
                if node.is_numeric:
                    branch_str = f"{k} {node.threshold:.1f}"
                else:
                    branch_str = f"== {k}"
                
                _draw(node.children[k], d + 1, curr_left, child_right, y_next,
                      parent_pt=(x, y), edge_label=branch_str)
                curr_left = child_right

        _draw(self.tree_, 0, 0.02, 0.98, 0.95)
        ax.set_title(f"Visualisasi Percabangan Pohon Keputusan C4.5 (Top-{max_depth} Levels)",
                     fontsize=13, fontweight='bold', pad=15)

        fig.tight_layout()
        if save_path:
            p = Path(save_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(p, dpi=150, bbox_inches='tight')

        return fig

    # ------------------------------------------------------------------
    #  GET PARAMS (kompatibilitas)
    # ------------------------------------------------------------------

    def get_params(self, deep=True):
        return {
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'min_samples_leaf': self.min_samples_leaf,
            'ccp_alpha': self.ccp_alpha,
            'class_weight': self.class_weight,
            'laplace_smoothing': self.laplace_smoothing,
            'categorical_features': self.categorical_features,
        }

    def set_params(self, **params):
        for key, val in params.items():
            setattr(self, key, val)
        return self
