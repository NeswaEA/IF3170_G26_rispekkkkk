"""Pipeline preprocessing data pemesanan penginapan.

Alasan tiap langkah ada di tabel Ringkasan Keputusan pada main.ipynb.
Semua statistik dipelajari dari train lewat fit(), lalu dipakai untuk validation dan test lewat transform().

    X_train, y_train = split_xy(train_set)
    preprocessor = build_preprocessor().fit(X_train)
    X_val_prep = preprocessor.transform(X_val)   # np.ndarray float, tanpa NaN

DTL memakai X dari split_xy() langsung, tanpa imputasi dan encoding.
"""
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

ENGINEERED_COLS = [
    'total_nights', 'total_guests', 'is_alone', 'has_children',
    'total_prior_bookings', 'cancellation_ratio', 'special_requests_isna',
    'lead_time_per_night'
]
ALL_FEATURES = FEATURES + ENGINEERED_COLS


def engineer_features(df):
    """
    Turunkan fitur interaksi dan domain untuk memperkaya representasi data
    dan mengatasi keterbatasan axis-aligned split pada Decision Tree:
      - total_nights: total malam menginap (weekend + weekday)
      - total_guests: total tamu (dewasa + anak)
      - is_alone: tamu solo (1 tamu)
      - has_children: tamu membawa anak (> 0)
      - total_prior_bookings: total riwayat pemesanan masa lalu
      - cancellation_ratio: rasio pembatalan riwayat pemesanan
      - special_requests_isna: indikator ketiadaan data special_requests
      - lead_time_per_night: rasio waktu pemesanan sebelum kedatangan per malam menginap
    """
    df = df.copy()
    w_night = df['weekend_nights'].fillna(0)
    d_night = df['weekday_nights'].fillna(0)
    df['total_nights'] = w_night + d_night

    adults = df['num_adults'].fillna(2)
    children = df['num_children'].fillna(0)
    df['total_guests'] = adults + children
    df['is_alone'] = (df['total_guests'] == 1).astype(int)
    df['has_children'] = (children > 0).astype(int)

    p_canc = df['prior_cancellations'].fillna(0)
    p_comp = df['prior_completed_bookings'].fillna(0)
    df['total_prior_bookings'] = p_canc + p_comp
    df['cancellation_ratio'] = p_canc / (df['total_prior_bookings'] + 1)

    df['special_requests_isna'] = df['special_requests'].isna().astype(int)
    lead = df['days_before_arrival'].fillna(58)
    df['lead_time_per_night'] = lead / (df['total_nights'] + 1)

    return df


def remove_duplicates(df):
    """Hapus baris yang fitur dan targetnya identik (kolom id diabaikan). Hanya untuk data train."""
    return df.drop_duplicates(subset=FEATURES + [TARGET]).reset_index(drop=True)


def split_xy(df, with_engineered=False):
    """Pisahkan fitur dan target. Untuk test.csv (tanpa target), y bernilai None."""
    y = df[TARGET].to_numpy() if TARGET in df else None
    cols = ALL_FEATURES if with_engineered else FEATURES
    return df[cols].copy(), y


class ClipUpper(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Potong nilai di atas batas: angka tetap (value) atau kuantil train (q)."""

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
    """Pipeline untuk model yang butuh input numerik lengkap (KNN, Logistic Regression, SVM)."""
    plain_num = [c for c in NUM_COLS if c not in ('num_children', 'nightly_rate_idr')]
    return ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), plain_num),
        ('children', make_pipeline(SimpleImputer(strategy='median'), ClipUpper(value=3), StandardScaler()),
         ['num_children']),
        ('rate', make_pipeline(SimpleImputer(strategy='median'), ClipUpper(q=0.99), StandardScaler()),
         ['nightly_rate_idr']),
        # kekosongan special_requests berasosiasi dengan pembatalan, jadi disimpan sebagai kolom 0/1
        ('requests_missing', MissingIndicator(features='all'), ['special_requests']),
        ('bin', SimpleImputer(strategy='most_frequent'), BIN_COLS),
        ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'),
                              OneHotEncoder(handle_unknown='ignore', sparse_output=False)), CAT_COLS),
    ], verbose_feature_names_out=False)
