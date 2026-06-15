"""
sleep_analysis.py
-----------------
Extracts and analyses all sleep data from Apple Health records.
Separates nighttime sleep from naps, computes durations, consistency,
debt, rolling averages, weekly/seasonal patterns and more.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from utils import (
    circular_mean_hours,
    circular_std_hours,
    log,
    rolling_mean,
    time_to_decimal_hour,
    winsorize,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Apple Watch sleep stages present in newer watchOS
SLEEP_STAGES = {"core", "deep", "rem"}
AWAKE_STAGES = {"awake"}
ASLEEP_STAGES = {"asleep", "core", "deep", "rem", "in_bed"}  # all count as sleep

# Sessions starting after this hour (next day morning) are likely a continuation
# of the night sleep — threshold for nap vs night-sleep split
NAP_MAX_DURATION_HOURS = 3.0   # naps ≤ 3 h
NIGHT_SLEEP_START_HOUR_FLOOR = 18  # sleep starting before 6 PM is unusual
NIGHT_SLEEP_START_HOUR_CEIL = 6    # sleep starting after 6 AM next day is a nap candidate


# ---------------------------------------------------------------------------
# Build sleep DataFrame from raw records
# ---------------------------------------------------------------------------

def extract_sleep_records(records_df: pd.DataFrame) -> pd.DataFrame:
    """Filter and enrich raw sleep records, deduplicating overlapping segments."""
    if records_df.empty:
        return pd.DataFrame()

    sleep = records_df[records_df["metric"] == "sleep"].copy()
    if sleep.empty:
        log.warning("No sleep records found.")
        return pd.DataFrame()

    sleep["duration_min"] = (sleep["end"] - sleep["start"]).dt.total_seconds() / 60
    sleep = sleep[sleep["duration_min"] > 0].copy()
    sleep["stage"] = sleep["value"].str.lower().str.strip()

    # If detailed stages (core/deep/rem) exist, drop generic in_bed and asleep records
    # that overlap with them — they cover the same time window redundantly
    detailed = sleep[sleep["stage"].isin({"core", "deep", "rem", "awake"})]
    generic = sleep[sleep["stage"].isin({"in_bed", "asleep"})]

    if not detailed.empty:
        log.info("Detailed sleep stages found — dropping redundant in_bed/asleep records.")
        sleep = detailed.copy()
    else:
        # No stages: fall back to generic, prefer 'asleep' over 'in_bed'
        asleep_only = generic[generic["stage"] == "asleep"]
        sleep = asleep_only if not asleep_only.empty else generic

    sleep["is_asleep"] = sleep["stage"].isin({"asleep", "core", "deep", "rem"})
    sleep["is_in_bed"] = sleep["is_asleep"] | (sleep["stage"] == "in_bed")

    log.info(f"Sleep records: {len(sleep):,} segments, stages: {sleep['stage'].unique().tolist()}")
    return sleep


# ---------------------------------------------------------------------------
# Session assembly
# ---------------------------------------------------------------------------

def _group_into_sessions(sleep_df: pd.DataFrame, gap_threshold_min: float = 60.0) -> pd.DataFrame:
    """
    Merge contiguous sleep segments (from the same source) into sessions.
    A gap > gap_threshold_min minutes breaks a session.
    """
    if sleep_df.empty:
        return pd.DataFrame()

    df = sleep_df.sort_values("start").copy()
    session_id = 0
    session_ids = []
    prev_end = None

    for _, row in df.iterrows():
        if prev_end is None or (row["start"] - prev_end).total_seconds() / 60 > gap_threshold_min:
            session_id += 1
        session_ids.append(session_id)
        prev_end = max(row["end"], prev_end) if prev_end else row["end"]

    df["session_id"] = session_ids
    return df


def build_sleep_sessions(sleep_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build one row per sleep session with aggregate stats.
    """
    if sleep_df.empty:
        return pd.DataFrame()

    df = _group_into_sessions(sleep_df)

    rows = []
    for sid, grp in df.groupby("session_id"):
        session_start = grp["start"].min()
        session_end = grp["end"].max()
        total_min = (session_end - session_start).total_seconds() / 60

        asleep = grp[grp["stage"].isin({"asleep", "core", "deep", "rem"})]
        asleep_min = asleep["duration_min"].sum()

        in_bed_min = grp[grp["is_in_bed"]]["duration_min"].sum()

        deep_min = grp[grp["stage"] == "deep"]["duration_min"].sum()
        rem_min = grp[grp["stage"] == "rem"]["duration_min"].sum()
        core_min = grp[grp["stage"] == "core"]["duration_min"].sum()
        awake_min = grp[grp["stage"] == "awake"]["duration_min"].sum()

        efficiency = asleep_min / in_bed_min if in_bed_min > 0 else np.nan

        rows.append(
            dict(
                session_id=sid,
                start=session_start,
                end=session_end,
                total_minutes=total_min,
                asleep_minutes=asleep_min,
                in_bed_minutes=in_bed_min,
                awake_in_bed_minutes=awake_min,
                deep_minutes=deep_min,
                rem_minutes=rem_min,
                core_minutes=core_min,
                sleep_efficiency=efficiency,
                start_hour=time_to_decimal_hour(session_start),
                end_hour=time_to_decimal_hour(session_end),
                source=grp["source"].iloc[0],
            )
        )

    sessions = pd.DataFrame(rows)
    sessions = sessions.sort_values("start").reset_index(drop=True)
    return sessions


# ---------------------------------------------------------------------------
# Night sleep vs nap classification
# ---------------------------------------------------------------------------

def classify_sessions(sessions: pd.DataFrame) -> pd.DataFrame:
    """Label each session as 'night' or 'nap'."""
    if sessions.empty:
        return sessions

    df = sessions.copy()

    def _is_nap(row):
        # Short duration → nap
        if row["asleep_minutes"] < NAP_MAX_DURATION_HOURS * 60:
            # Also check start time: if it starts between 9 AM and 9 PM it's more likely a nap
            start_h = row["start_hour"]
            if 9 <= start_h < 21:
                return True
        return False

    df["session_type"] = df.apply(lambda r: "nap" if _is_nap(r) else "night", axis=1)

    # Assign calendar date: night sleep is attributed to the morning it ends
    df["date"] = df.apply(
        lambda r: r["end"].date() if r["session_type"] == "night" else r["start"].date(),
        axis=1,
    )
    df["date"] = pd.to_datetime(df["date"])
    log.info(
        f"Sessions classified: night={( df['session_type']=='night').sum()}, "
        f"nap={(df['session_type']=='nap').sum()}"
    )
    return df


# ---------------------------------------------------------------------------
# Daily sleep aggregation
# ---------------------------------------------------------------------------

def build_daily_sleep(sessions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sessions to one row per calendar date."""
    if sessions.empty:
        return pd.DataFrame()

    night = sessions[sessions["session_type"] == "night"].copy()
    naps = sessions[sessions["session_type"] == "nap"].copy()

    night_daily = night.groupby("date").agg(
        night_sleep_minutes=("asleep_minutes", "sum"),
        night_in_bed_minutes=("in_bed_minutes", "sum"),
        night_sessions=("session_id", "count"),
        bedtime_hour=("start_hour", "first"),
        wake_hour=("end_hour", "last"),
        sleep_efficiency=("sleep_efficiency", "mean"),
        deep_minutes=("deep_minutes", "sum"),
        rem_minutes=("rem_minutes", "sum"),
        core_minutes=("core_minutes", "sum"),
        awake_in_bed_minutes=("awake_in_bed_minutes", "sum"),
    ).reset_index()

    nap_daily = naps.groupby("date").agg(
        nap_minutes=("asleep_minutes", "sum"),
        nap_count=("session_id", "count"),
    ).reset_index()

    daily = pd.merge(night_daily, nap_daily, on="date", how="outer")
    daily = daily.sort_values("date").reset_index(drop=True)

    daily["total_sleep_minutes"] = daily["night_sleep_minutes"].fillna(0) + daily["nap_minutes"].fillna(0)
    daily["night_sleep_hours"] = daily["night_sleep_minutes"] / 60
    daily["nap_hours"] = daily["nap_minutes"].fillna(0) / 60
    daily["total_sleep_hours"] = daily["total_sleep_minutes"] / 60

    # Sleep midpoint
    daily["sleep_midpoint_hour"] = daily.apply(_compute_midpoint, axis=1)

    # Derived fields
    daily["deep_pct"] = daily["deep_minutes"] / daily["night_sleep_minutes"]
    daily["rem_pct"] = daily["rem_minutes"] / daily["night_sleep_minutes"]
    daily["core_pct"] = daily["core_minutes"] / daily["night_sleep_minutes"]

    log.info(f"Daily sleep: {len(daily):,} days, "
             f"mean night sleep {daily['night_sleep_hours'].mean():.2f} h")
    return daily


def _compute_midpoint(row) -> float:
    try:
        bh = row["bedtime_hour"]
        wh = row["wake_hour"]
        if pd.isna(bh) or pd.isna(wh):
            return np.nan
        # Handle midnight crossover
        if wh < bh:
            wh += 24
        return ((bh + wh) / 2) % 24
    except Exception:
        return np.nan


# ---------------------------------------------------------------------------
# Consistency and pattern metrics
# ---------------------------------------------------------------------------

def compute_consistency_metrics(daily: pd.DataFrame) -> pd.DataFrame:
    """Add consistency, rolling averages, debt, and pattern columns."""
    df = daily.copy().sort_values("date").reset_index(drop=True)

    # 7-day rolling averages
    df["sleep_7d_avg"] = rolling_mean(df["night_sleep_hours"], 7)
    df["sleep_14d_avg"] = rolling_mean(df["night_sleep_hours"], 14)
    df["sleep_28d_avg"] = rolling_mean(df["night_sleep_hours"], 28)

    # Bedtime / wake-time rolling circular std (consistency ↓ std = better)
    df["bedtime_std_7d"] = (
        df["bedtime_hour"]
        .rolling(7, min_periods=3)
        .apply(lambda x: circular_std_hours(pd.Series(x)), raw=False)
    )
    df["wake_std_7d"] = (
        df["wake_hour"]
        .rolling(7, min_periods=3)
        .apply(lambda x: circular_std_hours(pd.Series(x)), raw=False)
    )

    # Day of week
    df["dow"] = df["date"].dt.dayofweek  # 0=Mon
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    df["season"] = df["month"].map(_month_to_season)

    # Sleep debt (rolling deficit vs. 8 h benchmark, user can override with estimated need)
    BENCHMARK = 8.0
    df["nightly_deficit"] = BENCHMARK - df["night_sleep_hours"].fillna(0)
    df["sleep_debt_7d"] = df["nightly_deficit"].rolling(7, min_periods=1).sum().clip(lower=0)

    # Catch-up sleep flag: weekend sleep > weekday average by > 1 h
    weekday_avg = df[df["dow"] < 5]["night_sleep_hours"].mean()
    df["catch_up_sleep"] = (
        (df["dow"] >= 5) & (df["night_sleep_hours"] > weekday_avg + 1.0)
    ).astype(int)

    # Has nap flag
    df["has_nap"] = (df["nap_minutes"].fillna(0) > 0).astype(int)

    log.info("Consistency and debt metrics computed.")
    return df


def _month_to_season(m: int) -> str:
    if m in (12, 1, 2):
        return "Winter"
    elif m in (3, 4, 5):
        return "Spring"
    elif m in (6, 7, 8):
        return "Summer"
    return "Autumn"


# ---------------------------------------------------------------------------
# Nap impact analysis
# ---------------------------------------------------------------------------

def nap_impact_analysis(daily: pd.DataFrame, recovery_df: pd.DataFrame | None = None) -> dict:
    """Assess whether naps improve recovery, compensate for sleep deficit, etc."""
    df = daily.copy()

    nap_days = df[df["has_nap"] == 1]
    no_nap_days = df[df["has_nap"] == 0]

    results = {
        "nap_days_count": int(len(nap_days)),
        "no_nap_days_count": int(len(no_nap_days)),
        "avg_night_sleep_nap_days": float(nap_days["night_sleep_hours"].mean()),
        "avg_night_sleep_no_nap_days": float(no_nap_days["night_sleep_hours"].mean()),
        "avg_nap_duration_hours": float(nap_days["nap_hours"].mean()),
        "nap_compensation_correlation": float(
            df["nap_hours"].corr(df["nightly_deficit"])
        ),  # +ve → naps when deficit is high
    }

    if recovery_df is not None and not recovery_df.empty:
        merged = pd.merge(df[["date", "has_nap", "nap_hours"]], recovery_df, on="date", how="inner")
        if "recovery_score" in merged.columns and "has_nap" in merged.columns:
            r_nap = merged[merged["has_nap"] == 1]["recovery_score"].mean()
            r_no = merged[merged["has_nap"] == 0]["recovery_score"].mean()
            results["avg_recovery_nap_days"] = float(r_nap)
            results["avg_recovery_no_nap_days"] = float(r_no)

    return results


# ---------------------------------------------------------------------------
# Weekly and seasonal patterns
# ---------------------------------------------------------------------------

def weekly_pattern(daily: pd.DataFrame) -> pd.DataFrame:
    """Average sleep by day of week."""
    dow_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    grp = daily.groupby("dow").agg(
        mean_night_hours=("night_sleep_hours", "mean"),
        std_night_hours=("night_sleep_hours", "std"),
        mean_bedtime=("bedtime_hour", lambda x: circular_mean_hours(x)),
        mean_wake=("wake_hour", lambda x: circular_mean_hours(x)),
        n=("night_sleep_hours", "count"),
    ).reset_index()
    grp["day_name"] = grp["dow"].map(lambda i: dow_names[i])
    return grp


def seasonal_pattern(daily: pd.DataFrame) -> pd.DataFrame:
    """Average sleep by season."""
    grp = daily.groupby("season").agg(
        mean_night_hours=("night_sleep_hours", "mean"),
        std_night_hours=("night_sleep_hours", "std"),
        mean_bedtime=("bedtime_hour", lambda x: circular_mean_hours(x)),
        mean_wake=("wake_hour", lambda x: circular_mean_hours(x)),
        n=("night_sleep_hours", "count"),
    ).reset_index()
    return grp


# ---------------------------------------------------------------------------
# Long-term trend
# ---------------------------------------------------------------------------

def sleep_trend(daily: pd.DataFrame) -> dict:
    """Linear trend in nighttime sleep hours over the whole dataset."""
    df = daily.dropna(subset=["night_sleep_hours"]).copy()
    if len(df) < 14:
        return {}

    x = (df["date"] - df["date"].min()).dt.days.values.astype(float)
    y = df["night_sleep_hours"].values
    slope, intercept, r, p, se = stats.linregress(x, y)

    return {
        "slope_hours_per_year": float(slope * 365),
        "intercept": float(intercept),
        "r_squared": float(r ** 2),
        "p_value": float(p),
        "n_days": int(len(df)),
        "date_range_years": float(x.max() / 365),
    }
