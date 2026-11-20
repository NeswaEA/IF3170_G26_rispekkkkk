import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = 'is_canceled'
CAT_COLS = ['meal_package', 'room_category', 'booking_channel']
BIN_COLS = ['needs_parking', 'is_returning_guest']
NUM_COLS = ['num_adults', 'num_children', 'weekend_nights', 'weekday_nights', 'days_before_arrival',
            'arrival_year', 'arrival_month', 'arrival_day', 'prior_cancellations',
            'prior_completed_bookings', 'nightly_rate_idr', 'special_requests']
FEATURES = NUM_COLS + BIN_COLS + CAT_COLS


def remove_duplicates(df):
    return df.drop_duplicates(subset=FEATURES + [TARGET]).reset_index(drop=True)


def split_xy(df):
    y = df[TARGET].to_numpy() if TARGET in df else None
    return df[FEATURES].copy(), y


def resample(X, y, method='over', seed=42):
    assert method in ('over', 'under'), f'method tidak dikenal: {method}'
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    target = counts.max() if method == 'over' else counts.min()
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), target, replace=method == 'over' and n < target)
                          for c, n in zip(classes, counts)])
    rng.shuffle(idx)
    X_res = X.iloc[idx].reset_index(drop=True) if hasattr(X, 'iloc') else np.asarray(X)[idx]
    return X_res, y[idx]


class ClipUpper(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    def __init__(self, value=None, q=None):
        self.value = value
        self.q = q

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.upper_ = np.full(X.shape[1], self.value, dtype=float) if self.value is not None \
            else np.nanquantile(X, self.q, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.upper_)


def build_preprocessor():
    plain_num = [c for c in NUM_COLS if c not in ('num_children', 'nightly_rate_idr')]
    return ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), plain_num),
        ('children', make_pipeline(SimpleImputer(strategy='median'), ClipUpper(value=3), StandardScaler()),
         ['num_children']),
        ('rate', make_pipeline(SimpleImputer(strategy='median'), ClipUpper(q=0.99), StandardScaler()),
         ['nightly_rate_idr']),
        ('requests_missing', MissingIndicator(features='all'), ['special_requests']),
        ('bin', SimpleImputer(strategy='most_frequent'), BIN_COLS),
        ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'),
                              OneHotEncoder(handle_unknown='ignore', sparse_output=False)), CAT_COLS),
    ], verbose_feature_names_out=False)
