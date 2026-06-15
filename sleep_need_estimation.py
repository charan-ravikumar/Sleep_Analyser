"""
sleep_need_estimation.py
------------------------
Estimates personal sleep requirements from historical Apple Health data
WITHOUT using population averages. Uses:
  - Individual response curves (LOESS)
  - Plateau / changepoint detection
  - Quantile analysis
  - Bootstrap confidence intervals
  - Recovery and performance marker optimization
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit
from scipy.signal import argrelextrema
from sklearn.preprocessing import StandardScaler
from statsmodels.nonparametric.smoothers_lowess import lowess

try:
    import ruptures as rpt
    HAS_RUPTURES = True
except ImportError:
    HAS_RUPTURES = False
    warnings.warn("ruptures not installed; changepoint detection will use fallback method.")

from utils import bootstrap_ci, log, winsorize

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

OUTCOME_METRICS = {
    "hrv_sdnn_value_num_mean": "maximize",
    "resting_heart_rate_value_num_mean": "minimize",
    "recovery_score": "maximize",
    "vo2max_value_num_mean": "maximize",
    "total_workout_minutes": "maximize",
}

MIN_DATA_POINTS = 15
SLEEP_RANGE = (3.0, 12.0)  # hours considered plausible
SLEEP_GRID = np.arange(3.0, 12.1, 0.1)


def _sigmoid(x, L, k, x0, b):
    """Logistic-like curve for fitting response curves."""
    return L / (1 + np.exp(-k * (x - x0))) + b


def _quadratic(x, a, b, c):
    return a * x ** 2 + b * x + c


# ---------------------------------------------------------------------------
# LOESS response curves
# ---------------------------------------------------------------------------

def _loess_curve(x: np.ndarray, y: np.ndarray, frac: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    smoothed = lowess(ys, xs, frac=frac, return_sorted=True)
    return smoothed[:, 0], smoothed[:, 1]


def response_curve_for_metric(
    recovery_df: pd.DataFrame,
    sleep_col: str = "night_sleep_hours",
    outcome_col: str = "hrv_sdnn_value_num_mean",
    frac: float = 0.45,
) -> dict:
    """Compute LOESS response curve and identify plateau / optimum."""
    df = recovery_df[[sleep_col, outcome_col]].dropna()
    if len(df) < MIN_DATA_POINTS:
        return {"outcome": outcome_col, "status": "insufficient_data"}

    # Winsorize to remove extreme outliers
    df = df.copy()
    df[sleep_col] = winsorize(df[sleep_col], 0.02, 0.98)
    df[outcome_col] = winsorize(df[outcome_col], 0.02, 0.98)

    x = df[sleep_col].values
    y = df[outcome_col].values

    xs, ys = _loess_curve(x, y, frac=frac)

    # Interpolate onto uniform grid
    grid_mask = (SLEEP_GRID >= xs.min()) & (SLEEP_GRID <= xs.max())
    grid_x = SLEEP_GRID[grid_mask]

    if len(grid_x) == 0:
        return {"outcome": outcome_col, "status": "insufficient_range"}

    grid_y = np.interp(grid_x, xs, ys)

    valid = np.isfinite(grid_y)
    if valid.sum() == 0:
        return {"outcome": outcome_col, "status": "all_nan"}
    grid_x = grid_x[valid]
    grid_y = grid_y[valid]

    direction = OUTCOME_METRICS.get(outcome_col, "maximize")
    optimum_idx = np.argmax(grid_y) if direction == "maximize" else np.argmin(grid_y)
    optimum_sleep = float(grid_x[optimum_idx])
    optimum_value = float(grid_y[optimum_idx])

    # Plateau detection: find where gradient drops below 5% of max gradient
    gradient = np.gradient(grid_y, grid_x)
    max_grad = np.abs(gradient).max()
    if max_grad > 0:
        plateau_candidates = np.where(np.abs(gradient) < 0.05 * max_grad)[0]
        plateau_sleep = float(grid_x[plateau_candidates[0]]) if len(plateau_candidates) > 0 else optimum_sleep
    else:
        plateau_sleep = optimum_sleep

    # Bootstrap CI on optimum
    def _boot_optimum(data):
        bx = data[:, 0]
        by = data[:, 1]
        if len(bx) < 10:
            return np.nan
        _xs, _ys = _loess_curve(bx, by, frac=frac)
        gx = SLEEP_GRID[(SLEEP_GRID >= _xs.min()) & (SLEEP_GRID <= _xs.max())]
        if len(gx) == 0:
            return np.nan
        gy = np.interp(gx, _xs, _ys)
        idx = np.argmax(gy) if direction == "maximize" else np.argmin(gy)
        return float(gx[idx])

    data_mat = np.column_stack([x, y])
    ci_lo, ci_hi = bootstrap_ci(data_mat, func=_boot_optimum, n_boot=300)

    return {
        "outcome": outcome_col,
        "direction": direction,
        "n": int(len(df)),
        "optimum_sleep_hours": optimum_sleep,
        "optimum_value": optimum_value,
        "plateau_sleep_hours": plateau_sleep,
        "ci_lo": float(ci_lo) if not np.isnan(ci_lo) else None,
        "ci_hi": float(ci_hi) if not np.isnan(ci_hi) else None,
        "loess_x": grid_x.tolist(),
        "loess_y": grid_y.tolist(),
        "status": "ok",
    }


# ---------------------------------------------------------------------------
# Changepoint detection for sleep trends
# ---------------------------------------------------------------------------

def detect_sleep_changepoints(daily_sleep: pd.DataFrame, n_bkps: int = 3) -> list[dict]:
    """Detect structural breaks in nighttime sleep series."""
    df = daily_sleep.dropna(subset=["night_sleep_hours"]).sort_values("date").copy()
    if len(df) < 30:
        return []

    signal = df["night_sleep_hours"].values

    if HAS_RUPTURES:
        algo = rpt.Pelt(model="rbf").fit(signal)
        bkp_indices = algo.predict(pen=10)
    else:
        # Fallback: crude sliding-window variance change detection
        n = len(signal)
        window = n // (n_bkps + 1)
        bkp_indices = [window * i for i in range(1, n_bkps + 1)] + [n]

    bkps = []
    prev = 0
    for bkp in bkp_indices[:-1]:
        segment = signal[prev:bkp]
        bkps.append(
            {
                "date": str(df["date"].iloc[bkp - 1].date()),
                "segment_mean": float(np.mean(segment)),
                "segment_std": float(np.std(segment)),
                "segment_start": str(df["date"].iloc[prev].date()),
                "segment_end": str(df["date"].iloc[bkp - 1].date()),
            }
        )
        prev = bkp

    # Last segment
    segment = signal[prev:]
    bkps.append(
        {
            "date": "end",
            "segment_mean": float(np.mean(segment)),
            "segment_std": float(np.std(segment)),
            "segment_start": str(df["date"].iloc[prev].date()),
            "segment_end": str(df["date"].iloc[-1].date()),
        }
    )
    return bkps


# ---------------------------------------------------------------------------
# Quantile analysis
# ---------------------------------------------------------------------------

def quantile_analysis(recovery_df: pd.DataFrame, sleep_col: str = "night_sleep_hours") -> pd.DataFrame:
    """
    Bin sleep into deciles and compute mean recovery/performance per bin.
    """
    df = recovery_df.dropna(subset=[sleep_col]).copy()
    if len(df) < 20:
        return pd.DataFrame()

    df["sleep_decile"] = pd.qcut(df[sleep_col], q=10, labels=False, duplicates="drop")

    outcome_cols = [c for c in OUTCOME_METRICS if c in df.columns]
    agg = {"sleep_hours_mean": (sleep_col, "mean")}
    for c in outcome_cols:
        agg[f"{c}_mean"] = (c, "mean")
        agg[f"{c}_std"] = (c, "std")

    result = df.groupby("sleep_decile").agg(**agg).reset_index()
    return result


# ---------------------------------------------------------------------------
# Consolidated personal sleep need estimate
# ---------------------------------------------------------------------------

def estimate_sleep_need(recovery_df: pd.DataFrame, daily_sleep: pd.DataFrame) -> dict:
    """
    Master function: estimates personal sleep requirements across 5 tiers.
    """
    log.info("Estimating personal sleep need …")
    results = {}

    sleep_col = "night_sleep_hours"
    df = recovery_df.copy()

    # --- Raw distribution stats ---
    sleep_vals = df[sleep_col].dropna()

# Remove invalid sleep nights
sleep_vals = sleep_vals[
    (sleep_vals >= 2)
    & (sleep_vals <= 14)
]
    if len(sleep_vals) < 14:
        log.warning("Insufficient sleep data for need estimation.")
        return results

    results["data_distribution"] = {
        "mean": float(sleep_vals.mean()),
        "median": float(sleep_vals.median()),
        "std": float(sleep_vals.std()),
        "p10": float(sleep_vals.quantile(0.10)),
        "p25": float(sleep_vals.quantile(0.25)),
        "p75": float(sleep_vals.quantile(0.75)),
        "p90": float(sleep_vals.quantile(0.90)),
        "n_nights": int(len(sleep_vals)),
    }

    # --- Response curves for each outcome ---
    curve_results = {}
    for outcome_col in OUTCOME_METRICS:
        if outcome_col not in df.columns:
            continue
        res = response_curve_for_metric(df, sleep_col, outcome_col)
        if res.get("status") == "ok":
            curve_results[outcome_col] = res

    results["response_curves"] = curve_results

    # --- Derive tier estimates ---
    optimums = [v["optimum_sleep_hours"] for v in curve_results.values() if "optimum_sleep_hours" in v]
    plateaus = [v["plateau_sleep_hours"] for v in curve_results.values() if "plateau_sleep_hours" in v]

    if not optimums:
        log.warning("No response curves computed; falling back to distribution-based estimates.")
        mean_s = float(sleep_vals.mean())
        results["tiers"] = {
            "absolute_minimum": float(sleep_vals.quantile(0.10)),
            "functional_minimum": float(sleep_vals.quantile(0.25)),
            "optimal": mean_s,
            "peak_recovery": mean_s + 0.5,
            "peak_performance": mean_s + 0.5,
        }
    else:
        mean_opt = float(np.mean(optimums))
        min_plateau = float(np.min(plateaus)) if plateaus else mean_opt - 0.5

        results["tiers"] = {
            "absolute_minimum": float(max(sleep_vals.quantile(0.10), min_plateau - 1.5)),
            "functional_minimum": float(min_plateau - 0.5),
            "optimal": float(mean_opt),
            "peak_recovery": float(
                curve_results.get("hrv_sdnn_value_num_mean", {}).get("optimum_sleep_hours", mean_opt)
            ),
            "peak_performance": float(
                curve_results.get("vo2max_value_num_mean", {}).get("optimum_sleep_hours", mean_opt)
            ),
        }

    # Bootstrap CI on mean sleep
    ci_lo, ci_hi = bootstrap_ci(sleep_vals.values, func=np.mean, n_boot=1000)
    results["mean_sleep_ci"] = {"lo": float(ci_lo), "hi": float(ci_hi)}

    # --- Current sleep debt assessment ---
    recent = df.sort_values("date").tail(30)
    recent_mean = recent[sleep_col].mean()
    optimal = results["tiers"]["optimal"]
    results["current_status"] = {
        "recent_30d_mean": float(recent_mean),
        "vs_optimal": float(recent_mean - optimal),
        "is_sleep_deprived": bool(recent_mean < results["tiers"]["functional_minimum"]),
        "weekly_deficit_hours": float(max(0, (optimal - recent_mean) * 7)),
    }

    # --- Changepoints ---
    results["changepoints"] = detect_sleep_changepoints(daily_sleep)

    # --- Quantile table ---
    q_table = quantile_analysis(df, sleep_col)
    results["quantile_table"] = q_table.to_dict(orient="records") if not q_table.empty else []

    log.info(
        f"Sleep need estimated: optimal={results['tiers']['optimal']:.2f}h, "
        f"functional_min={results['tiers']['functional_minimum']:.2f}h"
    )
    return results
