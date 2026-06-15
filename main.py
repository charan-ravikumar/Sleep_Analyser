"""
main.py
-------
Orchestrates the full Apple Health analysis pipeline.

Usage:
    python main.py --input /path/to/export.zip [--output /path/to/output]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from utils import log, save_csv

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apple Health Export Analyser – personal sleep need estimation"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to Apple Health export ZIP (or export.xml)",
    )
    parser.add_argument(
        "--output",
        default="./health_output",
        help="Output directory (default: ./health_output)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    t0 = time.time()

    input_path = Path(args.input)
    if not input_path.exists():
        log.error(f"Input file not found: {input_path}")
        sys.exit(1)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = output_dir / "charts"

    log.info("=" * 60)
    log.info("Apple Health Analysis Pipeline")
    log.info(f"  Input:  {input_path}")
    log.info(f"  Output: {output_dir}")
    log.info("=" * 60)

    # ------------------------------------------------------------------
    # 1. Parse XML
    # ------------------------------------------------------------------
    log.info("\n[1/7] Parsing Apple Health export …")
    from parser import HealthExportParser, build_daily_metrics

    parser = HealthExportParser(input_path)
    parser.parse()

    records_df = parser.records_df()
    workouts_df = parser.workouts_df()
    activity_df = parser.activity_summary_df()

    log.info(f"Records: {len(records_df):,} | Workouts: {len(workouts_df):,} | "
             f"Activity summaries: {len(activity_df):,}")

    if records_df.empty:
        log.error("No records found in the export. Exiting.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Build daily metrics
    # ------------------------------------------------------------------
    log.info("\n[2/7] Building daily metrics …")
    daily_metrics = build_daily_metrics(records_df)

    if not activity_df.empty:
        import pandas as pd
        activity_df["date"] = pd.to_datetime(activity_df["date"])
        daily_metrics = pd.merge(
            daily_metrics, activity_df, on="date", how="outer"
        ) if not daily_metrics.empty else activity_df

    save_csv(daily_metrics, output_dir / "daily_metrics.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Sleep analysis
    # ------------------------------------------------------------------
    log.info("\n[3/7] Sleep analysis …")
    from sleep_analysis import (
        build_daily_sleep,
        build_sleep_sessions,
        classify_sessions,
        compute_consistency_metrics,
        extract_sleep_records,
        nap_impact_analysis,
        sleep_trend,
        weekly_pattern,
        seasonal_pattern,
    )
    from circadian_analysis import build_circadian_analysis, circadian_consistency_score

    sleep_records = extract_sleep_records(records_df)
    sessions = build_sleep_sessions(sleep_records)
    sessions = classify_sessions(sessions)
    daily_sleep = build_daily_sleep(sessions)
    daily_sleep = compute_consistency_metrics(daily_sleep)
    daily_sleep = circadian_consistency_score(daily_sleep)

    save_csv(daily_sleep, output_dir / "sleep_analysis.csv", index=False)

    log.info(f"Sleep data: {len(daily_sleep):,} days analysed")

    # Circadian analysis
    circadian = build_circadian_analysis(daily_sleep)
    log.info(f"Chronotype: {circadian.get('chronotype', 'unknown')}")

    # ------------------------------------------------------------------
    # 4. Recovery analysis
    # ------------------------------------------------------------------
    log.info("\n[4/7] Recovery analysis …")
    from recovery_analysis import (
        build_recovery_analysis,
        compute_correlations,
        lag_correlation_analysis,
        regression_sleep_vs_outcome,
        loess_response_curve,
    )

    recovery_df = build_recovery_analysis(daily_sleep, daily_metrics, workouts_df)
    save_csv(recovery_df, output_dir / "recovery_analysis.csv", index=False)

    corr_df = compute_correlations(recovery_df)
    lag_df = lag_correlation_analysis(recovery_df)

    # ------------------------------------------------------------------
    # 5. Sleep need estimation
    # ------------------------------------------------------------------
    log.info("\n[5/7] Estimating personal sleep need …")
    from sleep_need_estimation import estimate_sleep_need

    sleep_need = estimate_sleep_need(recovery_df, daily_sleep)

    # Save sleep need to CSV
    import pandas as pd
    tiers = sleep_need.get("tiers", {})
    ci = sleep_need.get("mean_sleep_ci", {})
    current = sleep_need.get("current_status", {})
    dist = sleep_need.get("data_distribution", {})

    need_rows = []
    for tier, val in tiers.items():
        need_rows.append({"category": "tier", "metric": tier, "value_hours": val})
    for k, v in current.items():
        need_rows.append({"category": "current_status", "metric": k, "value_hours": v})
    for k, v in dist.items():
        need_rows.append({"category": "distribution", "metric": k, "value_hours": v})
    need_rows.append({"category": "ci", "metric": "mean_ci_lo", "value_hours": ci.get("lo")})
    need_rows.append({"category": "ci", "metric": "mean_ci_hi", "value_hours": ci.get("hi")})
    # Response curve optima
    for outcome, res in sleep_need.get("response_curves", {}).items():
        if res.get("status") == "ok":
            need_rows.append({
                "category": "response_curve_optimum",
                "metric": outcome,
                "value_hours": res.get("optimum_sleep_hours"),
            })

    need_df = pd.DataFrame(need_rows)
    save_csv(need_df, output_dir / "sleep_need_estimation.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Charts
    # ------------------------------------------------------------------
    log.info("\n[6/7] Generating charts …")
    from reporting import generate_all_charts

    chart_paths = generate_all_charts(daily_sleep, recovery_df, sleep_need, charts_dir)
    log.info(f"Generated {len(chart_paths)} charts.")

    # ------------------------------------------------------------------
    # 7. Reports
    # ------------------------------------------------------------------
    log.info("\n[7/7] Rendering reports …")
    from reporting import render_html_report, render_markdown_report

    nap_impact = nap_impact_analysis(daily_sleep, recovery_df)

    render_html_report(
        daily_sleep=daily_sleep,
        recovery_df=recovery_df,
        corr_df=corr_df,
        sleep_need=sleep_need,
        circadian=circadian,
        nap_impact=nap_impact,
        chart_paths=chart_paths,
        output_path=output_dir / "final_report.html",
    )

    render_markdown_report(
        daily_sleep=daily_sleep,
        sleep_need=sleep_need,
        circadian=circadian,
        nap_impact=nap_impact,
        output_path=output_dir / "final_report.md",
    )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = time.time() - t0
    log.info("\n" + "=" * 60)
    log.info(f"Pipeline complete in {elapsed:.1f}s")
    log.info(f"Outputs written to: {output_dir.resolve()}")
    log.info("\nFiles generated:")
    for f in sorted(output_dir.rglob("*")):
        if f.is_file():
            size = f.stat().st_size
            log.info(f"  {f.relative_to(output_dir)}  ({size:,} bytes)")
    log.info("=" * 60)

    # Print top-line answers
    tiers = sleep_need.get("tiers", {})
    current = sleep_need.get("current_status", {})

    def _fmt(h):
        if h is None:
            return "N/A"
        import math
        if isinstance(h, float) and math.isnan(h):
            return "N/A"
        return f"{h:.2f}h"

    def _fmt_clock(h):
        if h is None:
            return "N/A"
        import math
        if isinstance(h, float) and math.isnan(h):
            return "N/A"
        h = h % 24
        hrs = int(h)
        mins = int(round((h - hrs) * 60))
        ampm = "AM" if hrs < 12 else "PM"
        display_h = hrs % 12 or 12
        return f"{display_h}:{mins:02d} {ampm}"

    log.info("\n📊 TOP-LINE RESULTS:")
    log.info(f"  Optimal sleep:          {_fmt(tiers.get('optimal'))}")
    log.info(f"  Functional minimum:     {_fmt(tiers.get('functional_minimum'))}")
    log.info(f"  Peak recovery sleep:    {_fmt(tiers.get('peak_recovery'))}")
    log.info(f"  Recent 30d average:     {_fmt(current.get('recent_30d_mean'))}")
    log.info(f"  Currently deprived:     {current.get('is_sleep_deprived', '?')}")
    log.info(f"  Chronotype:             {circadian.get('chronotype', 'Unknown')}")
    log.info(f"  Natural bedtime:        {_fmt_clock(circadian.get('natural_bedtime'))}")
    log.info(f"  Natural wake time:      {_fmt_clock(circadian.get('natural_wake_time'))}")


if __name__ == "__main__":
    main()
