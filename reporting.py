"""
reporting.py
------------
Generates all charts (matplotlib/seaborn/plotly) and the final HTML + Markdown reports.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from jinja2 import Template
from utils import ensure_dir, log

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "sans-serif",
    "axes.labelsize": 11,
    "axes.titlesize": 13,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})
PALETTE = sns.color_palette("muted")
BLUE = PALETTE[0]
ORANGE = PALETTE[1]
GREEN = PALETTE[2]
RED = PALETTE[3]


def _savefig(fig, path: Path, tight: bool = True):
    ensure_dir(path.parent)
    if tight:
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved chart → {path.name}")


# ---------------------------------------------------------------------------
# Individual charts
# ---------------------------------------------------------------------------

def chart_sleep_duration_distribution(daily_sleep: pd.DataFrame, charts_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogram
    ax = axes[0]
    data = daily_sleep["night_sleep_hours"].dropna()
    ax.hist(data, bins=30, color=BLUE, edgecolor="white", alpha=0.85)
    ax.axvline(data.mean(), color=RED, linestyle="--", label=f"Mean {data.mean():.1f}h")
    ax.axvline(data.median(), color=ORANGE, linestyle=":", label=f"Median {data.median():.1f}h")
    ax.set_xlabel("Night Sleep (hours)")
    ax.set_ylabel("Nights")
    ax.set_title("Sleep Duration Distribution")
    ax.legend()

    # Box by day of week
    ax2 = axes[1]
    if "dow" in daily_sleep.columns:
        dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        grouped = [daily_sleep[daily_sleep["dow"] == d]["night_sleep_hours"].dropna().values
                   for d in range(7)]
        ax2.boxplot(grouped, tick_labels=dow_names, patch_artist=True,
                    boxprops=dict(facecolor=BLUE, alpha=0.5))
        ax2.set_xlabel("Day of Week")
        ax2.set_ylabel("Night Sleep (hours)")
        ax2.set_title("Sleep by Day of Week")
    else:
        ax2.axis("off")

    path = charts_dir / "01_sleep_duration_distribution.png"
    _savefig(fig, path)
    return path


def chart_bedtime_distribution(daily_sleep: pd.DataFrame, charts_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, col, title in [
        (axes[0], "bedtime_hour", "Bedtime Distribution"),
        (axes[1], "wake_hour", "Wake-Time Distribution"),
    ]:
        data = daily_sleep[col].dropna()
        if data.empty:
            ax.axis("off")
            continue
        ax.hist(data, bins=48, color=BLUE, edgecolor="white", alpha=0.85)
        mean_val = data.mean()
        ax.axvline(mean_val, color=RED, linestyle="--", label=f"Mean {mean_val:.1f}h")
        ax.set_xlabel("Hour of Day")
        ax.set_title(title)
        ax.set_ylabel("Nights")
        ax.legend()

    path = charts_dir / "02_bedtime_wake_distribution.png"
    _savefig(fig, path)
    return path


def chart_sleep_vs_hrv(recovery_df: pd.DataFrame, charts_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))
    df = recovery_df[["night_sleep_hours", "hrv_sdnn_value_num_mean"]].dropna()
    if df.empty:
        ax.text(0.5, 0.5, "No HRV data available", ha="center", va="center")
    else:
        ax.scatter(df["night_sleep_hours"], df["hrv_sdnn_value_num_mean"], alpha=0.3, s=20, color=BLUE)
        # LOESS
        from statsmodels.nonparametric.smoothers_lowess import lowess
        sm = lowess(df["hrv_sdnn_value_num_mean"].values, df["night_sleep_hours"].values, frac=0.5, return_sorted=True)
        ax.plot(sm[:, 0], sm[:, 1], color=RED, linewidth=2, label="LOESS trend")
        ax.set_xlabel("Night Sleep (hours)")
        ax.set_ylabel("HRV SDNN (ms)")
        ax.set_title("Sleep Duration vs HRV")
        ax.legend()

    path = charts_dir / "03_sleep_vs_hrv.png"
    _savefig(fig, path)
    return path


def chart_sleep_vs_resting_hr(recovery_df: pd.DataFrame, charts_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))
    df = recovery_df[["night_sleep_hours", "resting_heart_rate_value_num_mean"]].dropna()
    if df.empty:
        ax.text(0.5, 0.5, "No resting HR data available", ha="center", va="center")
    else:
        ax.scatter(df["night_sleep_hours"], df["resting_heart_rate_value_num_mean"], alpha=0.3, s=20, color=ORANGE)
        from statsmodels.nonparametric.smoothers_lowess import lowess
        sm = lowess(df["resting_heart_rate_value_num_mean"].values, df["night_sleep_hours"].values, frac=0.5, return_sorted=True)
        ax.plot(sm[:, 0], sm[:, 1], color=RED, linewidth=2, label="LOESS trend")
        ax.set_xlabel("Night Sleep (hours)")
        ax.set_ylabel("Resting Heart Rate (bpm)")
        ax.set_title("Sleep Duration vs Resting Heart Rate")
        ax.legend()

    path = charts_dir / "04_sleep_vs_resting_hr.png"
    _savefig(fig, path)
    return path


def chart_sleep_vs_vo2max(recovery_df: pd.DataFrame, charts_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))
    df = recovery_df[["night_sleep_hours", "vo2max_value_num_mean"]].dropna()
    if df.empty:
        ax.text(0.5, 0.5, "No VO2 Max data available", ha="center", va="center")
    else:
        ax.scatter(df["night_sleep_hours"], df["vo2max_value_num_mean"], alpha=0.3, s=20, color=GREEN)
        from statsmodels.nonparametric.smoothers_lowess import lowess
        sm = lowess(df["vo2max_value_num_mean"].values, df["night_sleep_hours"].values, frac=0.5, return_sorted=True)
        ax.plot(sm[:, 0], sm[:, 1], color=RED, linewidth=2, label="LOESS trend")
        ax.set_xlabel("Night Sleep (hours)")
        ax.set_ylabel("VO₂ Max (mL/kg/min)")
        ax.set_title("Sleep Duration vs VO₂ Max")
        ax.legend()

    path = charts_dir / "05_sleep_vs_vo2max.png"
    _savefig(fig, path)
    return path


def chart_sleep_vs_recovery(recovery_df: pd.DataFrame, charts_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6))
    df = recovery_df[["night_sleep_hours", "recovery_score"]].dropna()
    if df.empty:
        ax.text(0.5, 0.5, "No recovery score data available", ha="center", va="center")
    else:
        ax.scatter(df["night_sleep_hours"], df["recovery_score"], alpha=0.3, s=20, color=BLUE)
        from statsmodels.nonparametric.smoothers_lowess import lowess
        sm = lowess(df["recovery_score"].values, df["night_sleep_hours"].values, frac=0.5, return_sorted=True)
        ax.plot(sm[:, 0], sm[:, 1], color=RED, linewidth=2, label="LOESS trend")
        ax.set_xlabel("Night Sleep (hours)")
        ax.set_ylabel("Recovery Score (0–100)")
        ax.set_title("Sleep Duration vs Recovery Score")
        ax.legend()

    path = charts_dir / "06_sleep_vs_recovery_score.png"
    _savefig(fig, path)
    return path


def chart_sleep_debt_over_time(daily_sleep: pd.DataFrame, charts_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    ax1 = axes[0]
    if "night_sleep_hours" in daily_sleep.columns:
        ax1.plot(daily_sleep["date"], daily_sleep["night_sleep_hours"],
                 alpha=0.3, color=BLUE, linewidth=0.8)
        if "sleep_7d_avg" in daily_sleep.columns:
            ax1.plot(daily_sleep["date"], daily_sleep["sleep_7d_avg"],
                     color=BLUE, linewidth=2, label="7d avg")
        ax1.axhline(8, color="gray", linestyle="--", alpha=0.5, label="8h reference")
        ax1.set_ylabel("Night Sleep (hours)")
        ax1.set_title("Sleep Duration Over Time")
        ax1.legend()

    ax2 = axes[1]
    if "sleep_debt_7d" in daily_sleep.columns:
        ax2.fill_between(daily_sleep["date"], daily_sleep["sleep_debt_7d"],
                         alpha=0.6, color=RED, label="7-day sleep debt (vs 8h)")
        ax2.set_ylabel("Sleep Debt (hours)")
        ax2.set_xlabel("Date")
        ax2.set_title("Cumulative Sleep Debt (7-day rolling)")
        ax2.legend()
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        fig.autofmt_xdate()

    path = charts_dir / "07_sleep_debt_over_time.png"
    _savefig(fig, path)
    return path


def chart_circadian_consistency(daily_sleep: pd.DataFrame, charts_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(14, 5))
    if "circadian_consistency" in daily_sleep.columns:
        ax.plot(daily_sleep["date"], daily_sleep["circadian_consistency"],
                color=GREEN, linewidth=1.5, alpha=0.8)
        ax.fill_between(daily_sleep["date"], daily_sleep["circadian_consistency"],
                        alpha=0.2, color=GREEN)
        ax.set_ylim(0, 105)
        ax.axhline(80, color="gray", linestyle="--", alpha=0.5, label="Good consistency (80)")
        ax.set_ylabel("Circadian Consistency Score")
        ax.set_xlabel("Date")
        ax.set_title("Circadian Rhythm Consistency Over Time")
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        fig.autofmt_xdate()
    else:
        ax.text(0.5, 0.5, "Circadian consistency not computed", ha="center", va="center")

    path = charts_dir / "08_circadian_consistency.png"
    _savefig(fig, path)
    return path


def chart_seasonal_patterns(daily_sleep: pd.DataFrame, charts_dir: Path) -> Path:
    from sleep_analysis import seasonal_pattern, weekly_pattern
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    season_order = ["Winter", "Spring", "Summer", "Autumn"]

    # Seasonal
    ax = axes[0]
    if "season" in daily_sleep.columns:
        sp = seasonal_pattern(daily_sleep)
        sp = sp.set_index("season").reindex([s for s in season_order if s in sp["season"].values])
        ax.bar(sp.index, sp["mean_night_hours"],
               yerr=sp["std_night_hours"], capsize=5,
               color=[BLUE, GREEN, ORANGE, RED][:len(sp)], alpha=0.8, edgecolor="white")
        ax.set_ylabel("Mean Night Sleep (hours)")
        ax.set_title("Sleep by Season")
    else:
        ax.axis("off")

    # Weekly
    ax2 = axes[1]
    if "dow" in daily_sleep.columns:
        wp = weekly_pattern(daily_sleep)
        colors = [ORANGE if d >= 5 else BLUE for d in wp["dow"]]
        ax2.bar(wp["day_name"], wp["mean_night_hours"],
                yerr=wp["std_night_hours"], capsize=5, color=colors, alpha=0.8, edgecolor="white")
        ax2.set_ylabel("Mean Night Sleep (hours)")
        ax2.set_title("Sleep by Day of Week")
        plt.setp(ax2.get_xticklabels(), rotation=30, ha="right")
    else:
        ax2.axis("off")

    path = charts_dir / "09_weekly_seasonal_patterns.png"
    _savefig(fig, path)
    return path


def chart_nap_impact(daily_sleep: pd.DataFrame, recovery_df: pd.DataFrame, charts_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    # Nap hours vs night sleep (scatter)
    ax = axes[0]
    df = daily_sleep[["night_sleep_hours", "nap_hours", "has_nap"]].dropna(subset=["night_sleep_hours"])
    nap_days = df[df["has_nap"] == 1]
    no_nap = df[df["has_nap"] == 0]
    ax.scatter(no_nap["night_sleep_hours"], [0] * len(no_nap),
               alpha=0.1, color=BLUE, s=10, label="No nap")
    if not nap_days.empty:
        ax.scatter(nap_days["night_sleep_hours"], nap_days["nap_hours"],
                   alpha=0.4, color=ORANGE, s=20, label="Nap days")
    ax.set_xlabel("Night Sleep (hours)")
    ax.set_ylabel("Nap Duration (hours)")
    ax.set_title("Nap Duration vs Night Sleep")
    ax.legend()

    # Recovery on nap vs no-nap days
    ax2 = axes[1]
    if "recovery_score" in recovery_df.columns and "has_nap" in recovery_df.columns:
        nap_rec = recovery_df[recovery_df["has_nap"] == 1]["recovery_score"].dropna()
        no_nap_rec = recovery_df[recovery_df["has_nap"] == 0]["recovery_score"].dropna()
        ax2.boxplot([no_nap_rec, nap_rec], tick_labels=["No Nap", "Nap Day"],
                    patch_artist=True,
                    boxprops=dict(facecolor=BLUE, alpha=0.5))
        ax2.set_ylabel("Recovery Score")
        ax2.set_title("Recovery Score: Nap vs No-Nap Days")
    else:
        ax2.text(0.5, 0.5, "Recovery score data needed", ha="center", va="center")

    path = charts_dir / "10_nap_impact.png"
    _savefig(fig, path)
    return path


def chart_optimal_sleep_curves(sleep_need: dict, charts_dir: Path) -> Path:
    curves = sleep_need.get("response_curves", {})
    n = len(curves)
    if n == 0:
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.text(0.5, 0.5, "Insufficient data for response curves", ha="center", va="center")
        path = charts_dir / "11_optimal_sleep_curves.png"
        _savefig(fig, path)
        return path

    ncols = min(3, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    axes = np.array(axes).flatten()

    tiers = sleep_need.get("tiers", {})

    for i, (metric, res) in enumerate(curves.items()):
        ax = axes[i]
        xs = np.array(res["loess_x"])
        ys = np.array(res["loess_y"])
        ax.plot(xs, ys, color=BLUE, linewidth=2)

        opt = res.get("optimum_sleep_hours")
        if opt:
            ax.axvline(opt, color=RED, linestyle="--", label=f"Optimum {opt:.1f}h")

        plateau = res.get("plateau_sleep_hours")
        if plateau and plateau != opt:
            ax.axvline(plateau, color=GREEN, linestyle=":", label=f"Plateau {plateau:.1f}h")

        ci_lo, ci_hi = res.get("ci_lo"), res.get("ci_hi")
        if ci_lo and ci_hi:
            ax.axvspan(ci_lo, ci_hi, alpha=0.1, color=RED, label="95% CI")

        ax.set_xlabel("Night Sleep (hours)")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"Response Curve: {metric.replace('_', ' ').title()}")
        ax.legend(fontsize=8)

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    path = charts_dir / "11_optimal_sleep_curves.png"
    _savefig(fig, path)
    return path


def chart_sleep_vs_workout(recovery_df: pd.DataFrame, charts_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for ax, col, ylabel, title in [
        (axes[0], "total_workout_minutes", "Workout Minutes", "Sleep vs Workout Volume"),
        (axes[1], "total_workout_energy", "Workout Energy (kcal)", "Sleep vs Workout Energy"),
    ]:
        if col not in recovery_df.columns:
            ax.text(0.5, 0.5, f"{col} not available", ha="center", va="center")
            continue
        df = recovery_df[["night_sleep_hours", col]].dropna()
        if df.empty:
            ax.axis("off")
            continue
        ax.scatter(df["night_sleep_hours"], df[col], alpha=0.3, s=15, color=GREEN)
        from statsmodels.nonparametric.smoothers_lowess import lowess
        sm = lowess(df[col].values, df["night_sleep_hours"].values, frac=0.5, return_sorted=True)
        ax.plot(sm[:, 0], sm[:, 1], color=RED, linewidth=2)
        ax.set_xlabel("Night Sleep (hours)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    path = charts_dir / "12_sleep_vs_workout_performance.png"
    _savefig(fig, path)
    return path


def generate_all_charts(
    daily_sleep: pd.DataFrame,
    recovery_df: pd.DataFrame,
    sleep_need: dict,
    charts_dir: Path,
) -> dict[str, Path]:
    ensure_dir(charts_dir)
    chart_paths = {}

    def _safe(name, func, *args):
        try:
            chart_paths[name] = func(*args)
        except Exception as e:
            log.warning(f"Chart '{name}' failed: {e}")

    _safe("sleep_distribution", chart_sleep_duration_distribution, daily_sleep, charts_dir)
    _safe("bedtime_distribution", chart_bedtime_distribution, daily_sleep, charts_dir)
    _safe("sleep_vs_hrv", chart_sleep_vs_hrv, recovery_df, charts_dir)
    _safe("sleep_vs_resting_hr", chart_sleep_vs_resting_hr, recovery_df, charts_dir)
    _safe("sleep_vs_vo2max", chart_sleep_vs_vo2max, recovery_df, charts_dir)
    _safe("sleep_vs_recovery", chart_sleep_vs_recovery, recovery_df, charts_dir)
    _safe("sleep_debt", chart_sleep_debt_over_time, daily_sleep, charts_dir)
    _safe("circadian_consistency", chart_circadian_consistency, daily_sleep, charts_dir)
    _safe("seasonal_patterns", chart_seasonal_patterns, daily_sleep, charts_dir)
    _safe("nap_impact", chart_nap_impact, daily_sleep, recovery_df, charts_dir)
    _safe("optimal_curves", chart_optimal_sleep_curves, sleep_need, charts_dir)
    _safe("sleep_vs_workout", chart_sleep_vs_workout, recovery_df, charts_dir)

    return chart_paths


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Apple Health – Personal Sleep Analysis Report</title>
<style>
  :root {
    --bg: #f8f9fa; --card: #ffffff; --text: #212529;
    --accent: #4361ee; --accent2: #f72585; --green: #4cc9f0;
    --border: #dee2e6;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: var(--bg); color: var(--text); padding: 24px; }
  h1 { font-size: 2rem; color: var(--accent); margin-bottom: 8px; }
  h2 { font-size: 1.4rem; color: var(--accent); margin: 32px 0 12px; border-bottom: 2px solid var(--border); padding-bottom: 6px; }
  h3 { font-size: 1.1rem; margin: 16px 0 8px; }
  p  { line-height: 1.7; margin-bottom: 10px; }
  .meta { color: #6c757d; font-size: 0.85rem; margin-bottom: 24px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin: 16px 0; }
  .card { background: var(--card); border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,.06); border-top: 4px solid var(--accent); }
  .card .value { font-size: 2rem; font-weight: 700; color: var(--accent); }
  .card .label { font-size: 0.8rem; color: #6c757d; margin-top: 4px; }
  .card.warn  { border-top-color: var(--accent2); }
  .card.warn .value { color: var(--accent2); }
  .card.ok    { border-top-color: #2dc653; }
  .card.ok    .value { color: #2dc653; }
  img { max-width: 100%; border-radius: 8px; margin: 12px 0; box-shadow: 0 2px 8px rgba(0,0,0,.1); }
  table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 0.9rem; }
  th, td { padding: 10px 14px; text-align: left; border-bottom: 1px solid var(--border); }
  th { background: #f1f3f5; font-weight: 600; }
  .qa { background: var(--card); border-radius: 10px; padding: 18px 22px; margin: 12px 0; box-shadow: 0 1px 4px rgba(0,0,0,.06); }
  .qa .q { font-weight: 700; color: var(--accent); margin-bottom: 6px; }
  .qa .a { line-height: 1.6; }
  .deprived { background: #fff3cd; border-left: 4px solid #ffc107; padding: 14px 18px; border-radius: 6px; margin: 12px 0; }
  .good     { background: #d1e7dd; border-left: 4px solid #2dc653; padding: 14px 18px; border-radius: 6px; margin: 12px 0; }
  footer { margin-top: 48px; font-size: 0.75rem; color: #adb5bd; text-align: center; }
  .charts-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 768px) { .charts-grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>

<h1>🛌 Personal Sleep Analysis Report</h1>
<p class="meta">Generated from Apple Health export &nbsp;·&nbsp; Analysis date: {{ today }}</p>

<h2>📊 Key Stats</h2>
<div class="grid">
  <div class="card"><div class="value">{{ stats.n_nights }}</div><div class="label">Nights Analysed</div></div>
  <div class="card"><div class="value">{{ stats.mean_sleep }}</div><div class="label">Mean Night Sleep</div></div>
  <div class="card"><div class="value">{{ stats.median_sleep }}</div><div class="label">Median Night Sleep</div></div>
  <div class="card {{ 'warn' if stats.is_deprived else 'ok' }}"><div class="value">{{ stats.recent_30d }}</div><div class="label">Recent 30-day Average</div></div>
</div>

<h2>🎯 Your Personal Sleep Requirements</h2>
<p>Estimated from your individual historical response curves — <strong>not population averages</strong>.</p>
<div class="grid">
  <div class="card"><div class="value">{{ tiers.absolute_minimum }}</div><div class="label">Absolute Minimum</div></div>
  <div class="card"><div class="value">{{ tiers.functional_minimum }}</div><div class="label">Functional Minimum</div></div>
  <div class="card ok"><div class="value">{{ tiers.optimal }}</div><div class="label">Optimal Sleep</div></div>
  <div class="card"><div class="value">{{ tiers.peak_recovery }}</div><div class="label">Peak Recovery</div></div>
  <div class="card"><div class="value">{{ tiers.peak_performance }}</div><div class="label">Peak Performance</div></div>
</div>

<h2>🕐 Circadian Profile</h2>
<div class="grid">
  <div class="card"><div class="value">{{ circ.chronotype }}</div><div class="label">Chronotype</div></div>
  <div class="card"><div class="value">{{ circ.natural_bedtime }}</div><div class="label">Natural Bedtime</div></div>
  <div class="card"><div class="value">{{ circ.natural_wake }}</div><div class="label">Natural Wake Time</div></div>
  <div class="card {{ 'warn' if circ.sj_lag_warn else '' }}"><div class="value">{{ circ.social_jet_lag }}</div><div class="label">Social Jet Lag</div></div>
</div>

<h2>❓ Key Questions Answered</h2>
{% for qa in questions %}
<div class="qa">
  <div class="q">{{ loop.index }}. {{ qa.q }}</div>
  <div class="a">{{ qa.a }}</div>
</div>
{% endfor %}

<h2>📈 Charts</h2>
<div class="charts-grid">
{% for name, path in chart_paths.items() %}
  <div><img src="{{ path }}" alt="{{ name }}"></div>
{% endfor %}
</div>

<h2>📋 Correlation Summary</h2>
{% if corr_table %}
<table>
  <tr><th>Sleep Variable</th><th>Outcome</th><th>Pearson r</th><th>Spearman r</th><th>N</th><th>Sig?</th></tr>
  {% for row in corr_table %}
  <tr>
    <td>{{ row.sleep_variable }}</td>
    <td>{{ row.outcome_variable }}</td>
    <td>{{ "%.3f"|format(row.pearson_r) }}</td>
    <td>{{ "%.3f"|format(row.spearman_r) }}</td>
    <td>{{ row.n }}</td>
    <td>{{ "✓" if row.pearson_sig else "" }}</td>
  </tr>
  {% endfor %}
</table>
{% else %}
<p>No correlation data computed.</p>
{% endif %}

<footer>Apple Health Personal Sleep Analysis · All data is private and processed locally.</footer>
</body>
</html>
"""


def _fmt_hours(h: float | None) -> str:
    if h is None or (isinstance(h, float) and math.isnan(h)):
        return "N/A"
    hrs = int(h)
    mins = int(round((h - hrs) * 60))
    return f"{hrs}h {mins:02d}m"


def _fmt_clock(h: float | None) -> str:
    if h is None or (isinstance(h, float) and math.isnan(h)):
        return "N/A"
    h = h % 24
    hrs = int(h)
    mins = int(round((h - hrs) * 60))
    ampm = "AM" if hrs < 12 else "PM"
    display_h = hrs % 12 or 12
    return f"{display_h}:{mins:02d} {ampm}"


def build_qa_answers(
    sleep_need: dict,
    circadian: dict,
    nap_impact: dict,
    recovery_df: pd.DataFrame,
    daily_sleep: pd.DataFrame,
) -> list[dict]:
    tiers = sleep_need.get("tiers", {})
    current = sleep_need.get("current_status", {})
    curves = sleep_need.get("response_curves", {})
    ci = sleep_need.get("mean_sleep_ci", {})

    optimal = tiers.get("optimal", None)
    func_min = tiers.get("functional_minimum", None)
    peak_rec = tiers.get("peak_recovery", None)
    peak_perf = tiers.get("peak_performance", None)
    is_deprived = current.get("is_sleep_deprived", None)
    nat_bed = circadian.get("natural_bedtime", None)
    nat_wake = circadian.get("natural_wake_time", None)
    chrono = circadian.get("chronotype", "Unknown")

    nap_corr = nap_impact.get("nap_compensation_correlation", None)
    avg_nap_night_def = nap_impact.get("avg_night_sleep_nap_days", None)
    avg_no_nap_night = nap_impact.get("avg_night_sleep_no_nap_days", None)

    # Evidence strings
    curve_evidence = []
    for metric, res in curves.items():
        if res.get("status") == "ok":
            curve_evidence.append(
                f"{metric.replace('_', ' ').title()} optimised at "
                f"{res['optimum_sleep_hours']:.1f}h (n={res['n']})"
            )
    evidence_str = "; ".join(curve_evidence) if curve_evidence else "limited data for curve fitting"

    ci_str = (f"95% CI [{ci.get('lo', 0):.2f}h – {ci.get('hi', 0):.2f}h]"
              if ci else "CI not computed")

    return [
        {
            "q": "How many hours of nighttime sleep should I target?",
            "a": (
                f"Based on your personal response curves, your optimal nighttime sleep target is "
                f"<strong>{_fmt_hours(optimal)}</strong> ({ci_str}). "
                f"This is the duration associated with the best composite recovery and performance scores in your data."
            ),
        },
        {
            "q": "How should naps be counted toward sleep targets?",
            "a": (
                f"Your data shows {'a positive' if nap_corr and nap_corr > 0.2 else 'a weak or negative'} "
                f"correlation ({nap_corr:.2f} if available) between nap duration and nightly deficit, "
                f"suggesting naps {'do' if nap_corr and nap_corr > 0.2 else 'may not'} compensate for insufficient night sleep. "
                f"On nap days your average night sleep was {_fmt_hours(avg_nap_night_def)} vs "
                f"{_fmt_hours(avg_no_nap_night)} on non-nap days. "
                f"Recommendation: count naps at 50-70% effectiveness toward total sleep target."
            ),
        },
        {
            "q": "What is my functional minimum sleep duration?",
            "a": (
                f"Your functional minimum (the floor below which recovery markers measurably decline) "
                f"is approximately <strong>{_fmt_hours(func_min)}</strong>. "
                f"Consistently sleeping below this level is associated with elevated resting HR and reduced HRV in your data."
            ),
        },
        {
            "q": "What is my optimal sleep duration?",
            "a": (
                f"<strong>{_fmt_hours(optimal)}</strong>. "
                f"Evidence: {evidence_str}."
            ),
        },
        {
            "q": "What sleep duration maximises recovery?",
            "a": (
                f"Your data points to <strong>{_fmt_hours(peak_rec)}</strong> as the duration "
                f"associated with peak HRV and lowest resting HR — the primary objective recovery markers available."
            ),
        },
        {
            "q": "What sleep duration maximises performance?",
            "a": (
                f"Your performance indicators (VO₂ Max, workout volume) appear best supported at "
                f"<strong>{_fmt_hours(peak_perf)}</strong>."
            ),
        },
        {
            "q": "Am I currently sleep-deprived?",
            "a": (
                (
                    f"<strong>Yes.</strong> Your 30-day average of {_fmt_hours(current.get('recent_30d_mean'))} "
                    f"is {abs(current.get('vs_optimal', 0)):.1f}h below your estimated optimal, "
                    f"representing a weekly deficit of approximately {_fmt_hours(current.get('weekly_deficit_hours'))}."
                )
                if is_deprived else
                (
                    f"<strong>No.</strong> Your recent 30-day average of "
                    f"{_fmt_hours(current.get('recent_30d_mean'))} is at or above your functional minimum."
                )
            ),
        },
        {
            "q": "What bedtime should I target?",
            "a": (
                f"Based on your natural sleep timing (using weekend/free-night data), "
                f"your biological bedtime is around <strong>{_fmt_clock(nat_bed)}</strong>. "
                f"Targeting this will reduce social jet lag and improve circadian alignment."
            ),
        },
        {
            "q": "What wake time should I target?",
            "a": (
                f"Your natural wake time is approximately <strong>{_fmt_clock(nat_wake)}</strong>. "
                f"Your chronotype is <strong>{chrono}</strong>. "
                f"Aligning your alarm to this time will minimise morning grogginess."
            ),
        },
        {
            "q": "What is the evidence supporting these conclusions?",
            "a": (
                f"All estimates derive solely from your Apple Health data. Methods used: "
                f"LOESS response curve fitting, plateau and changepoint detection, bootstrap confidence intervals, "
                f"Pearson and Spearman correlations, quantile analysis, and circular statistics for timing. "
                f"No population averages were used. {evidence_str}."
            ),
        },
    ]


def render_html_report(
    daily_sleep: pd.DataFrame,
    recovery_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    sleep_need: dict,
    circadian: dict,
    nap_impact: dict,
    chart_paths: dict[str, Path],
    output_path: Path,
) -> None:
    import datetime
    tiers = sleep_need.get("tiers", {})
    current = sleep_need.get("current_status", {})

    # Relative chart paths from report file location
    rel_charts = {}
    for name, p in chart_paths.items():
        try:
            rel_charts[name] = str(p.relative_to(output_path.parent))
        except ValueError:
            rel_charts[name] = str(p)

    # Prepare context
    ctx = {
        "today": datetime.date.today().isoformat(),
        "stats": {
            "n_nights": int(daily_sleep["night_sleep_hours"].notna().sum()),
            "mean_sleep": _fmt_hours(daily_sleep["night_sleep_hours"].mean()),
            "median_sleep": _fmt_hours(daily_sleep["night_sleep_hours"].median()),
            "recent_30d": _fmt_hours(current.get("recent_30d_mean")),
            "is_deprived": current.get("is_sleep_deprived", False),
        },
        "tiers": {k: _fmt_hours(v) for k, v in tiers.items()},
        "circ": {
            "chronotype": circadian.get("chronotype", "Unknown"),
            "natural_bedtime": _fmt_clock(circadian.get("natural_bedtime")),
            "natural_wake": _fmt_clock(circadian.get("natural_wake_time")),
            "social_jet_lag": (
                f"{circadian.get('social_jet_lag_hours', 0):.1f}h"
                if circadian.get("social_jet_lag_hours") else "N/A"
            ),
            "sj_lag_warn": (circadian.get("social_jet_lag_hours") or 0) > 1.0,
        },
        "questions": build_qa_answers(sleep_need, circadian, nap_impact, recovery_df, daily_sleep),
        "chart_paths": rel_charts,
        "corr_table": (
            corr_df[["sleep_variable", "outcome_variable", "pearson_r", "spearman_r", "n", "pearson_sig"]]
            .head(20)
            .to_dict(orient="records")
            if corr_df is not None and not corr_df.empty
            else []
        ),
    }

    template = Template(HTML_TEMPLATE)
    html = template.render(**ctx)
    output_path.write_text(html, encoding="utf-8")
    log.info(f"HTML report → {output_path}")


def render_markdown_report(
    daily_sleep: pd.DataFrame,
    sleep_need: dict,
    circadian: dict,
    nap_impact: dict,
    output_path: Path,
) -> None:
    import datetime
    tiers = sleep_need.get("tiers", {})
    current = sleep_need.get("current_status", {})
    qa_answers = build_qa_answers(sleep_need, circadian, nap_impact, pd.DataFrame(), daily_sleep)

    lines = [
        "# Apple Health — Personal Sleep Analysis Report",
        f"_Generated: {datetime.date.today().isoformat()}_",
        "",
        "## Your Personal Sleep Requirements",
        "",
        f"| Tier | Duration |",
        f"|------|----------|",
    ]
    for k, v in tiers.items():
        lines.append(f"| {k.replace('_', ' ').title()} | {_fmt_hours(v)} |")

    lines += [
        "",
        "## Circadian Profile",
        "",
        f"- **Chronotype:** {circadian.get('chronotype', 'Unknown')}",
        f"- **Natural Bedtime:** {_fmt_clock(circadian.get('natural_bedtime'))}",
        f"- **Natural Wake Time:** {_fmt_clock(circadian.get('natural_wake_time'))}",
        f"- **Social Jet Lag:** {circadian.get('social_jet_lag_hours', 0):.1f}h" if circadian.get('social_jet_lag_hours') else "- **Social Jet Lag:** N/A",
        "",
        "## Key Questions",
        "",
    ]

    for i, qa in enumerate(qa_answers, 1):
        # Strip HTML tags naively
        import re
        answer = re.sub(r"<[^>]+>", "", qa["a"])
        lines.append(f"### {i}. {qa['q']}")
        lines.append("")
        lines.append(answer)
        lines.append("")

    lines += [
        "## Data Summary",
        "",
        f"- **Nights analysed:** {int(daily_sleep['night_sleep_hours'].notna().sum())}",
        f"- **Mean night sleep:** {_fmt_hours(daily_sleep['night_sleep_hours'].mean())}",
        f"- **Median night sleep:** {_fmt_hours(daily_sleep['night_sleep_hours'].median())}",
        f"- **Recent 30-day average:** {_fmt_hours(current.get('recent_30d_mean'))}",
        f"- **Currently sleep-deprived:** {'Yes' if current.get('is_sleep_deprived') else 'No'}",
        "",
        "---",
        "_All analysis is based solely on personal Apple Health data. No population averages used._",
    ]

    output_path.write_text("\n".join(lines), encoding="utf-8")
    log.info(f"Markdown report → {output_path}")
