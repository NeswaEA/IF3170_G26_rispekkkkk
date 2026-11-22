"""Konfigurasi global proyek: SEED dan direktori data/output."""

from pathlib import Path

# Seed global untuk reproducibility
SEED = 42

# Root directory proyek (relatif terhadap letak file ini di folder src/)
ROOT_DIR = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == 'src' else Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / 'data'
OUTPUT_DIR = ROOT_DIR / 'output'
FIG_DIR = OUTPUT_DIR / 'figures'
MODELS_DIR = OUTPUT_DIR / 'models'

# Pastikan folder output ada
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
