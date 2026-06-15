"""Shared utility functions for Apple Health analysis."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("health_analysis")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


log = setup_logging()


# ---------------------------------------------------------------------------
# Date / time helpers
# ---------------------------------------------------------------------------

def to_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=False, errors="coerce").dt.date


def to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=False, errors="coerce")


def minutes_to_hours(minutes: float | pd.Series) -> float | pd.Series:
    return minutes / 60.0


def hours_to_minutes(hours: float | pd.Series) -> float | pd.Series:
    return hours * 60.0


def time_to_decimal_hour(t: pd.Timestamp) -> float:
    """Convert a timestamp to decimal hour of day (0–24)."""
    return t.hour + t.minute / 60.0 + t.second / 3600.0


def circular_mean_hours(hours: pd.Series) -> float:
    """Circular mean for hours (handles midnight wraparound)."""
    angles = 2 * np.pi * hours / 24.0
    sin_mean = np.nanmean(np.sin(angles))
    cos_mean = np.nanmean(np.cos(angles))
    mean_angle = np.arctan2(sin_mean, cos_mean)
    mean_hour = (mean_angle * 24.0 / (2 * np.pi)) % 24.0
    return mean_hour


def circular_std_hours(hours: pd.Series) -> float:
    """Circular standard deviation for hours."""
    angles = 2 * np.pi * hours / 24.0
    R = np.sqrt(np.nanmean(np.sin(angles)) ** 2 + np.nanmean(np.cos(angles)) ** 2)
    R = min(R, 1.0 - 1e-10)
    std_angle = np.sqrt(-2 * np.log(R))
    return std_angle * 24.0 / (2 * np.pi)


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def safe_corr(x: pd.Series, y: pd.Series, method: str = "pearson") -> float:
    mask = x.notna() & y.notna()
    if mask.sum() < 10:
        return np.nan
    if method == "pearson":
        return x[mask].corr(y[mask], method="pearson")
    return x[mask].corr(y[mask], method="spearman")


def rolling_mean(series: pd.Series, window: int = 7, min_periods: int = 3) -> pd.Series:
    return series.rolling(window=window, min_periods=min_periods).mean()


def bootstrap_ci(
    data: np.ndarray,
    func=np.mean,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    data = np.array(data)
    if data.ndim == 1:
        clean = data[~np.isnan(data)]
        if len(clean) < 5:
            return (np.nan, np.nan)
        boots = [func(rng.choice(clean, size=len(clean), replace=True)) for _ in range(n_boot)]
    else:
        if len(data) < 5:
            return (np.nan, np.nan)
        boots = [func(data[rng.choice(len(data), size=len(data), replace=True)]) for _ in range(n_boot)]
    boots = [b for b in boots if b is not None and not np.isnan(b)]
    if not boots:
        return (np.nan, np.nan)
    lo = np.percentile(boots, (1 - ci) / 2 * 100)
    hi = np.percentile(boots, (1 + ci) / 2 * 100)
    return (lo, hi)


def winsorize(series: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lower=lo, upper=hi)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_csv(df: pd.DataFrame, path: Path, index: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    log.info(f"Saved {len(df):,} rows → {path}")


def load_csv(path: Path, **kwargs) -> pd.DataFrame | None:
    if not path.exists():
        log.warning(f"File not found: {path}")
        return None
    return pd.read_csv(path, **kwargs)
