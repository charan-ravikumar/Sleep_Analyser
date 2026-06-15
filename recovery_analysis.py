"""
recovery_analysis.py
--------------------
Analyses relationships between sleep and recovery/performance markers:
HRV, resting HR, VO2 max, activity, energy, and workout performance.
Computes composite recovery scores and lag-correlation analyses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.nonparametric.smoothers_lowess import lowess

from utils import bootstrap_ci, log, rolling_mean, safe_corr, winsorize

# ---------------------------------------------------------------------------
# Recovery score construction
# ---------------------------------------------------------------------------

RECOVERY_COLS = {
    "hrv_sdnn_value_num_mean": 1,           # higher = better
    "resting_heart_rate_value_num_mean": -1, # lower = better
    "blood_oxygen_value_num_mean": 1,
    "respiratory_rate_value_num_mean": -1,
}


def build_recovery_score(daily: pd.DataFrame) -> pd.DataFrame:
    """Build a composite recovery score from available markers (z-score based)."""
    df = daily.copy()
    score_parts = []

    for col, direction in RECOVERY_COLS.items():
        if col not in df.columns:
            continue
        s = df[col].copy()
        if s.notna().sum() < 10:
            continue
        z = (s - s.mean()) / s.std()
        score_parts.append(z * direction)

    if not score_parts:
        log.warning("Not enough recovery markers to build composite score.")
        df["recovery_score"] = np.nan
        return df

    score_df = pd.concat(score_parts, axis=1)
    df["recovery_score"] = score_df.mean(axis=1)

    # Normalise to 0-100 scale
    mn, mx = df["recovery_score"].min(), df["recovery_score"].max()
    if mx > mn:
        df["recovery_score"] = 100 * (df["recovery_score"] - mn) / (mx - mn)

    log.info(f"Recovery score built from {len(score_parts)} markers.")
    return df


# ---------------------------------------------------------------------------
# Correlation analysis
# ---------------------------------------------------------------------------

SLEEP_COLS_FOR_CORR = [
    "night_sleep_hours",
    "total_sleep_hours",
    "deep_minutes",
    "rem_minutes",
    "sleep_efficiency",
    "sleep_debt_7d",
    "bedtime_hour",
    "wake_hour",
    "sleep_midpoint_hour",
]

OUTCOME_COLS = [
    "hrv_sdnn_value_num_mean",
    "resting_heart_rate_value_num_mean",
    "heart_rate_value_num_mean",
    "respiratory_rate_value_num_mean",
    "blood_oxygen_value_num_mean",
    "vo2max_value_num_mean",
    "active_energy_value_num_sum",
    "basal_energy_value_num_sum",
    "steps_value_num_sum",
    "walking_running_distance_value_num_sum",
    "recovery_score",
]


def compute_correlations(merged: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Pearson and Spearman correlations between sleep variables
    and outcome / recovery variables.
    """
    rows = []
    for sleep_col in SLEEP_COLS_FOR_CORR:
        if sleep_col not in merged.columns:
            continue
        for out_col in OUTCOME_COLS:
            if out_col not in merged.columns:
                continue
            mask = merged[sleep_col].notna() & merged[out_col].notna()
            n = mask.sum()
            if n < 10:
                continue
            x = merged.loc[mask, sleep_col]
            y = merged.loc[mask, out_col]
            if x.std() == 0 or y.std() == 0:
                continue  # skip constant inputs — correlation is undefined
            pearson_r, pearson_p = stats.pearsonr(x, y)
            spearman_r, spearman_p = stats.spearmanr(x, y)
            rows.append(
                dict(
                    sleep_variable=sleep_col,
                    outcome_variable=out_col,
                    n=n,
                    pearson_r=pearson_r,
                    pearson_p=pearson_p,
                    spearman_r=spearman_r,
                    spearman_p=spearman_p,
                    pearson_sig=pearson_p < 0.05,
                    spearman_sig=spearman_p < 0.05,
                )
            )

    corr_df = pd.DataFrame(rows)
    if not corr_df.empty:
        corr_df = corr_df.sort_values("pearson_r", key=abs, ascending=False)
    return corr_df


# ---------------------------------------------------------------------------
# Lag analysis: how does last night's sleep predict today's markers?
# ---------------------------------------------------------------------------

def lag_correlation_analysis(merged: pd.DataFrame, max_lag: int = 3) -> pd.DataFrame:
    """Compute cross-lagged correlations: sleep[t-lag] vs outcome[t]."""
    rows = []
    df = merged.sort_values("date").copy()

    for lag in range(0, max_lag + 1):
        for sleep_col in ["night_sleep_hours", "sleep_debt_7d"]:
            if sleep_col not in df.columns:
                continue
            for out_col in OUTCOME_COLS:
                if out_col not in df.columns:
                    continue
                x = df[sleep_col].shift(lag)
                y = df[out_col]
                mask = x.notna() & y.notna()
                if mask.sum() < 10:
                    continue
                r, p = stats.pearsonr(x[mask], y[mask])
                rows.append(
                    dict(
                        sleep_variable=sleep_col,
                        outcome_variable=out_col,
                        lag_days=lag,
                        pearson_r=r,
                        p_value=p,
                    )
                )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Linear regression: sleep → outcome
# ---------------------------------------------------------------------------

def regression_sleep_vs_outcome(merged: pd.DataFrame, sleep_col: str, outcome_col: str) -> dict:
    """Simple OLS regression with bootstrap CIs."""
    df = merged[[sleep_col, outcome_col]].dropna()
    if len(df) < 20:
        return {}

    x = df[sleep_col].values
    y = df[outcome_col].values

    slope, intercept, r, p, se = stats.linregress(x, y)

    ci_slope = bootstrap_ci(
        np.column_stack([x, y]),
        func=lambda a: stats.linregress(a[:, 0], a[:, 1])[0],
        n_boot=500,
    )

    return {
        "sleep_col": sleep_col,
        "outcome_col": outcome_col,
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r ** 2),
        "p_value": float(p),
        "slope_ci_lo": float(ci_slope[0]),
        "slope_ci_hi": float(ci_slope[1]),
        "n": int(len(df)),
    }


# ---------------------------------------------------------------------------
# LOESS smoothed response curves
# ---------------------------------------------------------------------------

def loess_response_curve(
    merged: pd.DataFrame, sleep_col: str, outcome_col: str, frac: float = 0.4
) -> pd.DataFrame:
    """Return a LOESS-smoothed curve of outcome ~ sleep duration."""
    df = merged[[sleep_col, outcome_col]].dropna()
    if len(df) < 20:
        return pd.DataFrame()

    x = df[sleep_col].values
    y = df[outcome_col].values

    order = np.argsort(x)
    xs, ys = x[order], y[order]

    smoothed = lowess(ys, xs, frac=frac, return_sorted=True)
    return pd.DataFrame({"sleep_hours": smoothed[:, 0], f"{outcome_col}_smoothed": smoothed[:, 1]})


# ---------------------------------------------------------------------------
# Workout performance integration
# ---------------------------------------------------------------------------

def workout_performance_daily(workouts_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate workout data to daily level."""
    if workouts_df.empty:
        return pd.DataFrame()

    df = workouts_df.copy()
    daily = df.groupby("date").agg(
        workout_count=("activity_type", "count"),
        total_workout_minutes=("duration_minutes", "sum"),
        total_workout_energy=("total_energy_kcal", "sum"),
        total_workout_distance=("total_distance_km", "sum"),
    ).reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


# ---------------------------------------------------------------------------
# Full recovery analysis pipeline
# ---------------------------------------------------------------------------

def build_recovery_analysis(
    daily_sleep: pd.DataFrame,
    daily_metrics: pd.DataFrame,
    workouts_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge all daily sources into a single recovery DataFrame."""
    # Ensure date column is datetime
    daily_sleep = daily_sleep.copy()
    daily_sleep["date"] = pd.to_datetime(daily_sleep["date"])

    daily_metrics = daily_metrics.copy()
    daily_metrics["date"] = pd.to_datetime(daily_metrics["date"])

    merged = pd.merge(daily_sleep, daily_metrics, on="date", how="outer")

    if not workouts_df.empty:
        workout_daily = workout_performance_daily(workouts_df)
        merged = pd.merge(merged, workout_daily, on="date", how="outer")

    merged = build_recovery_score(merged)
    merged = merged.sort_values("date").reset_index(drop=True)
    log.info(f"Recovery analysis DataFrame: {len(merged):,} rows, {len(merged.columns)} cols")
    return merged
