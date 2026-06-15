"""
parser.py
---------
Parses Apple Health export.xml (inside the export ZIP) and returns
tidy DataFrames for every metric type found.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from lxml import etree

from utils import log, to_datetime

# ---------------------------------------------------------------------------
# Apple Health type → friendly name mapping
# ---------------------------------------------------------------------------

RECORD_TYPE_MAP: dict[str, str] = {
    # Sleep
    "HKCategoryTypeIdentifierSleepAnalysis": "sleep",
    # Heart
    "HKQuantityTypeIdentifierHeartRate": "heart_rate",
    "HKQuantityTypeIdentifierRestingHeartRate": "resting_heart_rate",
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": "hrv_sdnn",
    "HKQuantityTypeIdentifierWalkingHeartRateAverage": "walking_heart_rate",
    # Respiratory
    "HKQuantityTypeIdentifierRespiratoryRate": "respiratory_rate",
    "HKQuantityTypeIdentifierOxygenSaturation": "blood_oxygen",
    # Fitness
    "HKQuantityTypeIdentifierVO2Max": "vo2max",
    "HKQuantityTypeIdentifierActiveEnergyBurned": "active_energy",
    "HKQuantityTypeIdentifierBasalEnergyBurned": "basal_energy",
    "HKQuantityTypeIdentifierStepCount": "steps",
    "HKQuantityTypeIdentifierDistanceWalkingRunning": "walking_running_distance",
    "HKQuantityTypeIdentifierDistanceCycling": "cycling_distance",
    "HKQuantityTypeIdentifierFlightsClimbed": "flights_climbed",
    # Body
    "HKQuantityTypeIdentifierBodyMass": "weight",
    "HKQuantityTypeIdentifierBodyFatPercentage": "body_fat",
    "HKQuantityTypeIdentifierBodyMassIndex": "bmi",
    "HKQuantityTypeIdentifierLeanBodyMass": "lean_body_mass",
    # Mindfulness
    "HKCategoryTypeIdentifierMindfulSession": "mindfulness",
    # Nutrition
    "HKQuantityTypeIdentifierDietaryEnergyConsumed": "dietary_energy",
    "HKQuantityTypeIdentifierDietaryCarbohydrates": "dietary_carbs",
    "HKQuantityTypeIdentifierDietaryProtein": "dietary_protein",
    "HKQuantityTypeIdentifierDietaryFatTotal": "dietary_fat",
    "HKQuantityTypeIdentifierDietaryWater": "dietary_water",
    # Stand / move
    "HKCategoryTypeIdentifierAppleStandHour": "stand_hour",
    "HKQuantityTypeIdentifierAppleExerciseTime": "exercise_time",
    # Blood pressure
    "HKQuantityTypeIdentifierBloodPressureSystolic": "bp_systolic",
    "HKQuantityTypeIdentifierBloodPressureDiastolic": "bp_diastolic",
    # Blood glucose
    "HKQuantityTypeIdentifierBloodGlucose": "blood_glucose",
}

SLEEP_VALUE_MAP: dict[str, str] = {
    "HKCategoryValueSleepAnalysisInBed": "in_bed",
    "HKCategoryValueSleepAnalysisAsleep": "asleep",
    "HKCategoryValueSleepAnalysisAwake": "awake",
    "HKCategoryValueSleepAnalysisAsleepUnspecified": "asleep",
    "HKCategoryValueSleepAnalysisAsleepCore": "core",
    "HKCategoryValueSleepAnalysisAsleepDeep": "deep",
    "HKCategoryValueSleepAnalysisAsleepREM": "rem",
}

WORKOUT_TYPE_MAP: dict[str, str] = {
    "HKWorkoutActivityTypeRunning": "Running",
    "HKWorkoutActivityTypeCycling": "Cycling",
    "HKWorkoutActivityTypeWalking": "Walking",
    "HKWorkoutActivityTypeSwimming": "Swimming",
    "HKWorkoutActivityTypeYoga": "Yoga",
    "HKWorkoutActivityTypeStrengthTraining": "Strength Training",
    "HKWorkoutActivityTypeFunctionalStrengthTraining": "Functional Strength",
    "HKWorkoutActivityTypeHighIntensityIntervalTraining": "HIIT",
    "HKWorkoutActivityTypeElliptical": "Elliptical",
    "HKWorkoutActivityTypeRowing": "Rowing",
    "HKWorkoutActivityTypePilates": "Pilates",
    "HKWorkoutActivityTypeDance": "Dance",
    "HKWorkoutActivityTypeHiking": "Hiking",
    "HKWorkoutActivityTypeMindAndBody": "Mind & Body",
    "HKWorkoutActivityTypeCoreTraining": "Core Training",
    "HKWorkoutActivityTypeCrossTraining": "Cross Training",
    "HKWorkoutActivityTypeMixedCardio": "Mixed Cardio",
    "HKWorkoutActivityTypeSoccer": "Soccer",
    "HKWorkoutActivityTypeBasketball": "Basketball",
    "HKWorkoutActivityTypeTennis": "Tennis",
    "HKWorkoutActivityTypeBadminton": "Badminton",
    "HKWorkoutActivityTypeOther": "Other",
}


# ---------------------------------------------------------------------------
# XML streaming parser
# ---------------------------------------------------------------------------

def _iter_elements(source) -> Iterator[etree._Element]:
    """Stream-parse XML, yielding Record, Workout, and ActivitySummary elements."""
    context = etree.iterparse(source, events=("end",), tag=("Record", "Workout", "ActivitySummary"))
    for _event, elem in context:
        yield elem
        elem.clear()


def _open_xml(zip_path: str | Path) -> io.BufferedReader | io.BytesIO:
    zip_path = Path(zip_path)
    if zip_path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(zip_path)
        names = zf.namelist()
        xml_name = next((n for n in names if n.endswith("export.xml")), None)
        if xml_name is None:
            raise FileNotFoundError("export.xml not found inside the ZIP archive.")
        log.info(f"Reading {xml_name} from ZIP …")
        return zf.open(xml_name)
    elif zip_path.suffix.lower() == ".xml":
        log.info(f"Reading XML file: {zip_path}")
        return open(zip_path, "rb")
    else:
        raise ValueError(f"Unsupported file type: {zip_path.suffix}")


# ---------------------------------------------------------------------------
# Main parse function
# ---------------------------------------------------------------------------

class HealthExportParser:
    def __init__(self, source_path: str | Path):
        self.source_path = Path(source_path)
        self._records: list[dict] = []
        self._workouts: list[dict] = []
        self._activity_summaries: list[dict] = []

    # ------------------------------------------------------------------
    def parse(self) -> "HealthExportParser":
        log.info("Starting XML parse …")
        fh = _open_xml(self.source_path)
        n = 0
        try:
            for elem in _iter_elements(fh):
                tag = elem.tag
                if tag == "Record":
                    self._parse_record(elem)
                elif tag == "Workout":
                    self._parse_workout(elem)
                elif tag == "ActivitySummary":
                    self._parse_activity_summary(elem)
                n += 1
                if n % 200_000 == 0:
                    log.info(f"  … processed {n:,} elements")
        finally:
            fh.close()
        log.info(f"Parse complete: {n:,} elements, {len(self._records):,} records, "
                 f"{len(self._workouts):,} workouts")
        return self

    # ------------------------------------------------------------------
    def _parse_record(self, elem: etree._Element) -> None:
        type_id = elem.get("type", "")
        metric = RECORD_TYPE_MAP.get(type_id)
        if metric is None:
            # Still capture unknown types for completeness
            metric = type_id.replace("HKQuantityTypeIdentifier", "").replace(
                "HKCategoryTypeIdentifier", ""
            )

        start = elem.get("startDate", "")
        end = elem.get("endDate", "")
        value = elem.get("value", "")
        unit = elem.get("unit", "")
        source = elem.get("sourceName", "")
        source_version = elem.get("sourceVersion", "")
        device = elem.get("device", "")

        # Sleep value
        if type_id == "HKCategoryTypeIdentifierSleepAnalysis":
            value = SLEEP_VALUE_MAP.get(value, value)

        self._records.append(
            dict(
                metric=metric,
                type_id=type_id,
                start=start,
                end=end,
                value=value,
                unit=unit,
                source=source,
                source_version=source_version,
                device=device,
            )
        )

    # ------------------------------------------------------------------
    def _parse_workout(self, elem: etree._Element) -> None:
        activity = elem.get("workoutActivityType", "")
        friendly = WORKOUT_TYPE_MAP.get(activity, activity.replace("HKWorkoutActivityType", ""))
        start = elem.get("startDate", "")
        end = elem.get("endDate", "")
        duration = elem.get("duration", np.nan)
        duration_unit = elem.get("durationUnit", "min")
        total_energy = elem.get("totalEnergyBurned", np.nan)
        total_distance = elem.get("totalDistance", np.nan)
        source = elem.get("sourceName", "")
        source_version = elem.get("sourceVersion", "")

        self._workouts.append(
            dict(
                activity_type=friendly,
                activity_type_id=activity,
                start=start,
                end=end,
                duration_minutes=float(duration) if duration else np.nan,
                total_energy_kcal=float(total_energy) if total_energy else np.nan,
                total_distance_km=float(total_distance) if total_distance else np.nan,
                source=source,
                source_version=source_version,
            )
        )

    # ------------------------------------------------------------------
    def _parse_activity_summary(self, elem: etree._Element) -> None:
        self._activity_summaries.append(
            dict(
                date=elem.get("dateComponents", ""),
                active_energy_burned=elem.get("activeEnergyBurned", np.nan),
                active_energy_goal=elem.get("activeEnergyBurnedGoal", np.nan),
                exercise_time=elem.get("appleExerciseTime", np.nan),
                exercise_goal=elem.get("appleExerciseTimeGoal", np.nan),
                stand_hours=elem.get("appleStandHours", np.nan),
                stand_goal=elem.get("appleStandHoursGoal", np.nan),
            )
        )

    # ------------------------------------------------------------------
    def records_df(self) -> pd.DataFrame:
        if not self._records:
            return pd.DataFrame()
        df = pd.DataFrame(self._records)
        df["start"] = to_datetime(df["start"])
        df["end"] = to_datetime(df["end"])
        # Convert numeric values
        numeric_mask = ~df["metric"].isin(["sleep", "mindfulness", "stand_hour"])
        df.loc[numeric_mask, "value_num"] = pd.to_numeric(
            df.loc[numeric_mask, "value"], errors="coerce"
        )
        return df

    def workouts_df(self) -> pd.DataFrame:
        if not self._workouts:
            return pd.DataFrame()
        df = pd.DataFrame(self._workouts)
        df["start"] = to_datetime(df["start"])
        df["end"] = to_datetime(df["end"])
        df["date"] = df["start"].dt.date
        for col in ["duration_minutes", "total_energy_kcal", "total_distance_km"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    def activity_summary_df(self) -> pd.DataFrame:
        if not self._activity_summaries:
            return pd.DataFrame()
        df = pd.DataFrame(self._activity_summaries)
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
        for col in ["active_energy_burned", "active_energy_goal", "exercise_time",
                    "exercise_goal", "stand_hours", "stand_goal"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        return df


# ---------------------------------------------------------------------------
# Daily aggregation helpers
# ---------------------------------------------------------------------------

def build_daily_metrics(records_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate all non-sleep records to daily level."""
    if records_df.empty:
        return pd.DataFrame()

    log.info("Building daily metrics …")

    DAILY_AGGS: dict[str, dict] = {
        "heart_rate": {"value_num": ["mean", "min", "max", "std", "count"]},
        "resting_heart_rate": {"value_num": ["mean", "min"]},
        "hrv_sdnn": {"value_num": ["mean", "max"]},
        "respiratory_rate": {"value_num": ["mean"]},
        "blood_oxygen": {"value_num": ["mean", "min"]},
        "vo2max": {"value_num": ["mean", "max"]},
        "active_energy": {"value_num": ["sum"]},
        "basal_energy": {"value_num": ["sum"]},
        "steps": {"value_num": ["sum"]},
        "walking_running_distance": {"value_num": ["sum"]},
        "cycling_distance": {"value_num": ["sum"]},
        "flights_climbed": {"value_num": ["sum"]},
        "weight": {"value_num": ["mean", "min"]},
        "body_fat": {"value_num": ["mean"]},
        "bmi": {"value_num": ["mean"]},
        "lean_body_mass": {"value_num": ["mean"]},
        "exercise_time": {"value_num": ["sum"]},
        "dietary_energy": {"value_num": ["sum"]},
        "dietary_protein": {"value_num": ["sum"]},
        "dietary_carbs": {"value_num": ["sum"]},
        "dietary_fat": {"value_num": ["sum"]},
        "dietary_water": {"value_num": ["sum"]},
        "bp_systolic": {"value_num": ["mean"]},
        "bp_diastolic": {"value_num": ["mean"]},
        "blood_glucose": {"value_num": ["mean", "max"]},
        "walking_heart_rate": {"value_num": ["mean"]},
    }

    df = records_df.copy()
    df["date"] = df["start"].dt.date

    parts: list[pd.DataFrame] = []
    for metric, agg in DAILY_AGGS.items():
        sub = df[df["metric"] == metric].copy()
        if sub.empty:
            continue
        grouped = sub.groupby("date").agg(agg)
        grouped.columns = [f"{metric}_{'_'.join(a) if isinstance(a, tuple) else a}"
                           for a in grouped.columns]
        parts.append(grouped)

    # Mindfulness: count and total minutes
    mind = df[df["metric"] == "mindfulness"]
    if not mind.empty:
        mind = mind.copy()
        mind["duration_min"] = (mind["end"] - mind["start"]).dt.total_seconds() / 60
        m_daily = mind.groupby("date").agg(
            mindfulness_sessions=("duration_min", "count"),
            mindfulness_minutes=("duration_min", "sum"),
        )
        parts.append(m_daily)

    if not parts:
        return pd.DataFrame()

    daily = parts[0]
    for p in parts[1:]:
        daily = daily.join(p, how="outer")

    daily = daily.reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date").reset_index(drop=True)
    log.info(f"Daily metrics: {len(daily):,} days, {len(daily.columns)} columns")
    return daily
