from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from datax_analysis.pipeline import run_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ai_job_replacement_2020_2026_clean.csv"
SUMMARY_PATH = PROJECT_ROOT / "data" / "processed" / "analysis_summary.json"
MODEL_DIAGNOSTIC_CHART_PATH = PROJECT_ROOT / "charts" / "predicted_vs_actual.png"
RISK_ORDER = ["Low", "Medium", "High"]


def ensure_dashboard_artifacts() -> None:
    if PROCESSED_DATA_PATH.exists() and SUMMARY_PATH.exists() and MODEL_DIAGNOSTIC_CHART_PATH.exists():
        return
    run_pipeline()


def load_dashboard_bundle() -> tuple[pd.DataFrame, dict]:
    ensure_dashboard_artifacts()
    df = pd.read_csv(PROCESSED_DATA_PATH)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return df, summary


def refresh_dashboard_bundle() -> tuple[pd.DataFrame, dict]:
    run_pipeline()
    df = pd.read_csv(PROCESSED_DATA_PATH)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return df, summary


def apply_filters(
    df: pd.DataFrame,
    *,
    years: list[int] | None = None,
    countries: list[str] | None = None,
    industries: list[str] | None = None,
    roles: list[str] | None = None,
    risk_categories: list[str] | None = None,
) -> pd.DataFrame:
    filtered = df.copy()

    if years:
        filtered = filtered[filtered["year"].isin(years)]
    if countries:
        filtered = filtered[filtered["country"].isin(countries)]
    if industries:
        filtered = filtered[filtered["industry"].isin(industries)]
    if roles:
        filtered = filtered[filtered["job_role"].isin(roles)]
    if risk_categories:
        filtered = filtered[filtered["automation_risk_category"].isin(risk_categories)]

    return filtered


def correlation_frame(df: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = [
        "automation_risk_percent",
        "salary_change_percent",
        "wage_volatility_index",
        "skill_gap_index",
        "ai_adoption_level",
        "reskilling_urgency_score",
        "ai_disruption_intensity",
    ]
    return df[numeric_columns].corr(numeric_only=True).round(3)
