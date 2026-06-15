"""
circadian_analysis.py
---------------------
Estimates chronotype, natural sleep/wake times, circadian consistency,
and whether the user's actual schedule aligns with their biology.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from utils import circular_mean_hours, circular_std_hours, log

# ---------------------------------------------------------------------------
# Chronotype estimation
# ---------------------------------------------------------------------------

CHRONOTYPE_MIDPOINTS = {
    "Definite Morning": (1.0, 3.5),
    "Moderate Morning": (3.5, 4.5),
    "Intermediate": (4.5, 5.5),
    "Moderate Evening": (5.5, 6.5),
    "Definite Evening": (6.5, 9.0),
}


def classify_chronotype(sleep_midpoint_hour: float) -> str:
    """Map mean sleep midpoint (AM hours) to chronotype label."""
    # Typical midpoints in biological night: midnight to 6 AM
    # Shift to 0-12 reference: midpoint of 2 = very morning, midpoint of 6 = very evening
    mp = sleep_midpoint_hour % 12  # fold 12-24 back
    for label, (lo, hi) in CHRONOTYPE_MIDPOINTS.items():
        if lo <= mp < hi:
            return label
    return "Definite Evening" if mp >= 6.5 else "Definite Morning"


def estimate_chronotype(daily_sleep: pd.DataFrame) -> dict:
    """Estimate chronotype from midpoint distribution."""
    df = daily_sleep.dropna(subset=["sleep_midpoint_hour"]).copy()
    if df.empty:
        return {}

    midpoints = df["sleep_midpoint_hour"]
    mean_mid = circular_mean_hours(midpoints)
    std_mid = circular_std_hours(midpoints)

    # Use weekdays only (less social jet-lag)
    if "dow" in df.columns:
        wd = df[df["dow"] < 5]["sleep_midpoint_hour"]
        we = df[df["dow"] >= 5]["sleep_midpoint_hour"]
        weekday_mid = circular_mean_hours(wd) if len(wd) > 5 else np.nan
        weekend_mid = circular_mean_hours(we) if len(we) > 5 else np.nan
        social_jet_lag = abs(weekend_mid - weekday_mid) if not np.isnan(weekday_mid) else np.nan
    else:
        weekday_mid = weekend_mid = social_jet_lag = np.nan

    chronotype = classify_chronotype(mean_mid)

    return {
        "mean_sleep_midpoint": float(mean_mid),
        "std_sleep_midpoint": float(std_mid),
        "weekday_midpoint": float(weekday_mid) if not np.isnan(weekday_mid) else None,
        "weekend_midpoint": float(weekend_mid) if not np.isnan(weekend_mid) else None,
        "social_jet_lag_hours": float(social_jet_lag) if not np.isnan(social_jet_lag) else None,
        "chronotype": chronotype,
    }


# ---------------------------------------------------------------------------
# Natural sleep and wake times
# ---------------------------------------------------------------------------

def estimate_natural_times(daily_sleep: pd.DataFrame) -> dict:
    """
    Estimate natural (biological) bedtime and wake time.
    Uses free-day data (weekends, days without early appointments)
    or lowest-social-pressure quintile.
    """
    df = daily_sleep.dropna(subset=["bedtime_hour", "wake_hour"]).copy()
    if df.empty:
        return {}

    # Use weekend nights as free-day proxy
    if "dow" in df.columns:
        free = df[df["dow"].isin([4, 5])]  # Friday & Saturday nights
        if len(free) < 10:
            free = df
    else:
        free = df

    natural_bedtime = circular_mean_hours(free["bedtime_hour"])
    natural_wake = circular_mean_hours(free["wake_hour"])
    bedtime_std = circular_std_hours(free["bedtime_hour"])
    wake_std = circular_std_hours(free["wake_hour"])

    # Overall means
    overall_bedtime = circular_mean_hours(df["bedtime_hour"])
    overall_wake = circular_mean_hours(df["wake_hour"])

    return {
        "natural_bedtime": float(natural_bedtime),
        "natural_wake_time": float(natural_wake),
        "natural_bedtime_std": float(bedtime_std),
        "natural_wake_time_std": float(wake_std),
        "actual_mean_bedtime": float(overall_bedtime),
        "actual_mean_wake_time": float(overall_wake),
        "bedtime_alignment_gap_hours": float(_circular_diff(overall_bedtime, natural_bedtime)),
        "wake_alignment_gap_hours": float(_circular_diff(overall_wake, natural_wake)),
    }


def _circular_diff(a: float, b: float) -> float:
    """Signed difference between two hour values, accounting for midnight."""
    diff = a - b
    if diff > 12:
        diff -= 24
    elif diff < -12:
        diff += 24
    return diff


# ---------------------------------------------------------------------------
# Circadian consistency score
# ---------------------------------------------------------------------------

def circadian_consistency_score(daily_sleep: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rolling 14-day circadian consistency score.
    Higher = more consistent sleep/wake timing.
    Score = 100 - (bedtime_std + wake_std) * 10, clamped [0, 100].
    """
    df = daily_sleep.copy().sort_values("date")

    bedtime_std = df["bedtime_hour"].rolling(14, min_periods=5).apply(
        lambda x: circular_std_hours(pd.Series(x)), raw=False
    )
    wake_std = df["wake_hour"].rolling(14, min_periods=5).apply(
        lambda x: circular_std_hours(pd.Series(x)), raw=False
    )

    df["circadian_consistency"] = (100 - (bedtime_std + wake_std) * 10).clip(0, 100)
    return df


# ---------------------------------------------------------------------------
# Full circadian report
# ---------------------------------------------------------------------------

def build_circadian_analysis(daily_sleep: pd.DataFrame) -> dict:
    chronotype = estimate_chronotype(daily_sleep)
    natural = estimate_natural_times(daily_sleep)
    return {**chronotype, **natural}
