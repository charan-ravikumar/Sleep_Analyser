# Apple Health Personal Sleep Analysis

A complete Python project that parses your Apple Health export, analyses every available metric, and estimates your **personal** sleep requirements — without using population averages.

---

## Requirements

- Python 3.11 or newer
- macOS / Linux / Windows (WSL recommended on Windows)

---

## Installation

```bash
# 1. Clone / copy this project folder
cd apple_health_analysis

# 2. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate.bat       # Windows CMD

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## How to Export Your Apple Health Data

1. Open the **Health** app on your iPhone.
2. Tap your profile picture → **Export All Health Data**.
3. Share / AirDrop the resulting ZIP to your computer.

---

## Running the Analysis

```bash
python main.py --input /path/to/export.zip --output ./health_output
```

Replace `/path/to/export.zip` with the actual path to your Apple Health export ZIP file.

The script also accepts an unzipped `export.xml` directly:

```bash
python main.py --input /path/to/export.xml --output ./health_output
```

---

## Expected Outputs

```
health_output/
├── daily_metrics.csv          # All metrics aggregated to daily level
├── sleep_analysis.csv         # Full sleep analysis per day
├── recovery_analysis.csv      # Recovery markers merged with sleep
├── sleep_need_estimation.csv  # Personal sleep requirement tiers + evidence
├── final_report.html          # Interactive HTML report (open in browser)
├── final_report.md            # Markdown report
└── charts/
    ├── 01_sleep_duration_distribution.png
    ├── 02_bedtime_wake_distribution.png
    ├── 03_sleep_vs_hrv.png
    ├── 04_sleep_vs_resting_hr.png
    ├── 05_sleep_vs_vo2max.png
    ├── 06_sleep_vs_recovery_score.png
    ├── 07_sleep_debt_over_time.png
    ├── 08_circadian_consistency.png
    ├── 09_weekly_seasonal_patterns.png
    ├── 10_nap_impact.png
    ├── 11_optimal_sleep_curves.png
    └── 12_sleep_vs_workout_performance.png
```

---

## Report Contents

The `final_report.html` explicitly answers:

1. How many hours of nighttime sleep should I target?
2. How should naps be counted?
3. What is my functional minimum sleep duration?
4. What is my optimal sleep duration?
5. What sleep duration maximises recovery?
6. What sleep duration maximises performance?
7. Am I currently sleep-deprived?
8. What bedtime should I target?
9. What wake time should I target?
10. What is the evidence supporting these conclusions?

---

## Notes

- **Privacy:** all processing is 100% local; no data leaves your machine.
- **Data requirements:** the more sleep + health data you have, the better the estimates. At least 60–90 days of Apple Watch sleep tracking is recommended for reliable response curve fitting.
- **Sleep stages** (Core, Deep, REM) require an Apple Watch running watchOS 9+ with sleep tracking enabled.
- If certain metrics (HRV, VO₂ Max, etc.) are sparse, some response curves will report "insufficient data" — this is expected.

---

## Project Structure

| File | Purpose |
|------|---------|
| `main.py` | Orchestrates the full pipeline |
| `parser.py` | Streams and parses export.xml |
| `sleep_analysis.py` | Sleep session extraction, classification, daily aggregation |
| `recovery_analysis.py` | Recovery score, correlations, regression |
| `circadian_analysis.py` | Chronotype, natural timing, consistency |
| `sleep_need_estimation.py` | Personal sleep need tiers via LOESS + changepoint |
| `reporting.py` | Charts (matplotlib/seaborn) + HTML/MD reports |
| `utils.py` | Shared utilities |
