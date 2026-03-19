from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from datax_analysis.artifacts import NOTEBOOK_PATH, REPORT_PATH, SUMMARY_PATH
from datax_analysis.artifacts import write_notebook, write_readme, write_report, write_summary
from datax_analysis.data_source import FILE_NAME as SOURCE_FILE_NAME
from datax_analysis.data_source import load_source_dataframe, resolve_cached_csv_path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHARTS_DIR = PROJECT_ROOT / "charts"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
RAW_FILE_NAME = SOURCE_FILE_NAME
PROCESSED_FILE_NAME = "ai_job_replacement_2020_2026_clean.csv"

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid", palette="deep")


def ensure_directories() -> None:
    for directory in [RAW_DIR, PROCESSED_DIR, CHARTS_DIR, NOTEBOOKS_DIR, PROJECT_ROOT / ".mplconfig"]:
        directory.mkdir(parents=True, exist_ok=True)


def fetch_dataset() -> Path:
    target_path = RAW_DIR / RAW_FILE_NAME
    if target_path.exists():
        return target_path

    cached_source = resolve_cached_csv_path()
    if cached_source.exists():
        shutil.copy2(cached_source, target_path)
        return target_path

    df = load_source_dataframe()
    df.to_csv(target_path, index=False)
    return target_path


def load_dataset(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    cleaned = df.copy()
    text_columns = ["job_role", "industry", "country", "automation_risk_category"]
    for column in text_columns:
        cleaned[column] = cleaned[column].astype(str).str.strip()

    cleaned["year"] = cleaned["year"].astype(int)
    cleaned["education_requirement_level"] = cleaned["education_requirement_level"].astype(int)

    original_salary_change = cleaned["salary_change_percent"].copy()
    recalculated_salary_change = (
        (cleaned["salary_after_usd"] - cleaned["salary_before_usd"])
        / cleaned["salary_before_usd"]
        * 100
    ).round(2)
    salary_change_corrections = int((original_salary_change.round(2) != recalculated_salary_change).sum())
    cleaned["salary_change_percent"] = recalculated_salary_change

    original_categories = cleaned["automation_risk_category"].copy()
    cleaned["automation_risk_category"] = pd.cut(
        cleaned["automation_risk_percent"],
        bins=[0, 30, 60, 100],
        labels=["Low", "Medium", "High"],
        right=False,
        include_lowest=True,
    ).astype(str)
    category_corrections = int((original_categories != cleaned["automation_risk_category"]).sum())

    numeric_columns = cleaned.select_dtypes(include=["number"]).columns.tolist()
    outlier_counts = {}
    for column in numeric_columns:
        q1 = cleaned[column].quantile(0.25)
        q3 = cleaned[column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_counts[column] = int(((cleaned[column] < lower_bound) | (cleaned[column] > upper_bound)).sum())

    quality = {
        "rows": int(cleaned.shape[0]),
        "columns": int(cleaned.shape[1]),
        "missing_values": {column: int(value) for column, value in cleaned.isna().sum().items()},
        "duplicates": int(cleaned.duplicated().sum()),
        "salary_change_corrections": salary_change_corrections,
        "risk_category_corrections": category_corrections,
        "outlier_counts": outlier_counts,
    }
    return cleaned, quality


def build_summary(df: pd.DataFrame, quality: dict, metrics: dict, coefficients: dict) -> dict:
    numeric_summary = df.describe().round(2)
    top_roles_by_risk = (
        df.groupby("job_role", as_index=False)["automation_risk_percent"]
        .mean()
        .sort_values("automation_risk_percent", ascending=False)
        .head(5)
    )
    top_roles_by_urgency = (
        df.groupby("job_role", as_index=False)["reskilling_urgency_score"]
        .mean()
        .sort_values("reskilling_urgency_score", ascending=False)
        .head(5)
    )
    countries_by_urgency = (
        df.groupby("country", as_index=False)["reskilling_urgency_score"]
        .mean()
        .sort_values("reskilling_urgency_score", ascending=False)
    )
    industries_by_wage_volatility = (
        df.groupby("industry", as_index=False)["wage_volatility_index"]
        .mean()
        .sort_values("wage_volatility_index", ascending=False)
    )
    industries_by_disruption = (
        df.groupby("industry", as_index=False)["ai_disruption_intensity"]
        .mean()
        .sort_values("ai_disruption_intensity", ascending=False)
    )
    yearly_summary = (
        df.groupby("year", as_index=False)[["ai_adoption_level", "ai_disruption_intensity", "reskilling_urgency_score"]]
        .mean()
        .sort_values("year")
    )
    risk_category_summary = (
        df.groupby("automation_risk_category", as_index=False)[
            ["automation_risk_percent", "salary_change_percent", "wage_volatility_index", "reskilling_urgency_score"]
        ]
        .mean()
        .round(2)
    )
    urgency_correlations = (
        df.select_dtypes(include=["number"])
        .corr(numeric_only=True)["reskilling_urgency_score"]
        .sort_values(ascending=False)
        .round(3)
    )

    return {
        "dataset_name": RAW_FILE_NAME,
        "theme": "Patrones simulados sobre como la IA reconfigura riesgo de automatizacion, salarios y urgencia de reskilling entre 2020 y 2026.",
        "quality": quality,
        "numeric_summary": numeric_summary.to_dict(),
        "top_roles_by_risk": top_roles_by_risk.to_dict(orient="records"),
        "top_roles_by_urgency": top_roles_by_urgency.round(2).to_dict(orient="records"),
        "countries_by_urgency": countries_by_urgency.round(2).to_dict(orient="records"),
        "industries_by_wage_volatility": industries_by_wage_volatility.round(2).to_dict(orient="records"),
        "industries_by_disruption": industries_by_disruption.round(2).to_dict(orient="records"),
        "yearly_summary": yearly_summary.round(2).to_dict(orient="records"),
        "risk_category_summary": risk_category_summary.to_dict(orient="records"),
        "urgency_correlations": urgency_correlations.to_dict(),
        "key_correlations": {
            "adoption_vs_disruption": round(float(df["ai_adoption_level"].corr(df["ai_disruption_intensity"])), 3),
            "adoption_vs_urgency": round(float(df["ai_adoption_level"].corr(df["reskilling_urgency_score"])), 3),
            "skill_gap_vs_urgency": round(float(df["skill_gap_index"].corr(df["reskilling_urgency_score"])), 3),
        },
        "model_metrics": metrics,
        "model_coefficients": coefficients,
    }


def create_charts(df: pd.DataFrame) -> dict:
    chart_paths = {}

    plt.figure(figsize=(8, 5))
    order = ["Low", "Medium", "High"]
    sns.countplot(
        data=df,
        x="automation_risk_category",
        order=order,
        hue="automation_risk_category",
        palette=["#5B8E7D", "#E9C46A", "#D62828"],
        legend=False,
    )
    plt.title("Distribucion de categorias de riesgo de automatizacion")
    plt.xlabel("Categoria de riesgo")
    plt.ylabel("Numero de registros")
    plt.tight_layout()
    chart_paths["risk_category_distribution"] = CHARTS_DIR / "risk_category_distribution.png"
    plt.savefig(chart_paths["risk_category_distribution"], dpi=150)
    plt.close()

    top_roles = (
        df.groupby("job_role", as_index=False)["automation_risk_percent"]
        .mean()
        .sort_values("automation_risk_percent", ascending=False)
    )
    plt.figure(figsize=(9, 6))
    sns.barplot(data=top_roles, y="job_role", x="automation_risk_percent", color="#457B9D")
    plt.title("Riesgo promedio de automatizacion por rol")
    plt.xlabel("Riesgo promedio (%)")
    plt.ylabel("Rol")
    plt.tight_layout()
    chart_paths["role_risk"] = CHARTS_DIR / "role_risk.png"
    plt.savefig(chart_paths["role_risk"], dpi=150)
    plt.close()

    country_urgency = (
        df.groupby("country", as_index=False)["reskilling_urgency_score"]
        .mean()
        .sort_values("reskilling_urgency_score", ascending=False)
    )
    plt.figure(figsize=(9, 6))
    sns.barplot(data=country_urgency, y="country", x="reskilling_urgency_score", color="#2A9D8F")
    plt.title("Urgencia media de reskilling por pais")
    plt.xlabel("Urgencia media de reskilling")
    plt.ylabel("Pais")
    plt.xlim(country_urgency["reskilling_urgency_score"].min() - 0.1, country_urgency["reskilling_urgency_score"].max() + 0.1)
    plt.tight_layout()
    chart_paths["country_urgency"] = CHARTS_DIR / "country_urgency.png"
    plt.savefig(chart_paths["country_urgency"], dpi=150)
    plt.close()

    industry_wage_volatility = (
        df.groupby("industry", as_index=False)["wage_volatility_index"]
        .mean()
        .sort_values("wage_volatility_index", ascending=False)
    )
    plt.figure(figsize=(8, 6))
    sns.barplot(data=industry_wage_volatility, y="industry", x="wage_volatility_index", color="#E76F51")
    plt.title("Volatilidad salarial media por industria")
    plt.xlabel("Indice medio de volatilidad salarial")
    plt.ylabel("Industria")
    plt.tight_layout()
    chart_paths["industry_wage_volatility"] = CHARTS_DIR / "industry_wage_volatility.png"
    plt.savefig(chart_paths["industry_wage_volatility"], dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df.sample(min(len(df), 3000), random_state=42),
        x="skill_gap_index",
        y="reskilling_urgency_score",
        hue="automation_risk_category",
        alpha=0.6,
        palette={"Low": "#5B8E7D", "Medium": "#E9C46A", "High": "#D62828"},
    )
    plt.title("Brecha de habilidades y urgencia de reskilling")
    plt.xlabel("Skill gap index")
    plt.ylabel("Reskilling urgency score")
    plt.tight_layout()
    chart_paths["skill_gap_vs_urgency"] = CHARTS_DIR / "skill_gap_vs_urgency.png"
    plt.savefig(chart_paths["skill_gap_vs_urgency"], dpi=150)
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df.sample(min(len(df), 3000), random_state=42),
        x="ai_adoption_level",
        y="ai_disruption_intensity",
        hue="automation_risk_category",
        alpha=0.6,
        palette={"Low": "#5B8E7D", "Medium": "#E9C46A", "High": "#D62828"},
    )
    plt.title("Adopcion de IA e intensidad de disrupcion")
    plt.xlabel("Nivel de adopcion de IA")
    plt.ylabel("Intensidad de disrupcion")
    plt.tight_layout()
    chart_paths["adoption_vs_disruption"] = CHARTS_DIR / "adoption_vs_disruption.png"
    plt.savefig(chart_paths["adoption_vs_disruption"], dpi=150)
    plt.close()

    return {name: str(path.relative_to(PROJECT_ROOT)) for name, path in chart_paths.items()}


def create_model_charts(evaluation_df: pd.DataFrame) -> dict:
    chart_paths = {}

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=evaluation_df,
        x="actual",
        y="predicted",
        color="#1D3557",
        alpha=0.55,
        s=55,
    )
    min_value = min(evaluation_df["actual"].min(), evaluation_df["predicted"].min())
    max_value = max(evaluation_df["actual"].max(), evaluation_df["predicted"].max())
    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--",
        linewidth=2,
        color="#E76F51",
        label="Referencia ideal",
    )
    plt.title("Predicho vs real para urgencia de reskilling")
    plt.xlabel("Valor real")
    plt.ylabel("Valor predicho")
    plt.legend()
    plt.tight_layout()
    chart_paths["predicted_vs_actual"] = CHARTS_DIR / "predicted_vs_actual.png"
    plt.savefig(chart_paths["predicted_vs_actual"], dpi=150)
    plt.close()

    return {name: str(path.relative_to(PROJECT_ROOT)) for name, path in chart_paths.items()}


def train_model(df: pd.DataFrame) -> tuple[dict, dict, pd.DataFrame]:
    features = [
        "year",
        "ai_adoption_level",
        "remote_feasibility_score",
        "education_requirement_level",
        "skill_demand_growth_percent",
        "skill_gap_index",
    ]
    target = "reskilling_urgency_score"

    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df[target], test_size=0.2, random_state=42
    )

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("linear_regression", LinearRegression()),
        ]
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "target": target,
        "features": features,
        "mae": round(float(mean_absolute_error(y_test, predictions)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, predictions))), 3),
        "r2": round(float(r2_score(y_test, predictions)), 3),
    }

    coefficients = (
        pd.Series(
            model.named_steps["linear_regression"].coef_,
            index=features,
        )
        .sort_values(key=np.abs, ascending=False)
        .round(3)
        .to_dict()
    )
    evaluation_df = pd.DataFrame(
        {
            "actual": y_test.to_numpy(),
            "predicted": predictions,
        }
    ).round(3)
    return metrics, coefficients, evaluation_df


def run_pipeline() -> dict:
    ensure_directories()
    raw_data_path = fetch_dataset()
    raw_df = load_dataset(raw_data_path)
    cleaned_df, quality = clean_dataset(raw_df)
    processed_data_path = PROCESSED_DIR / PROCESSED_FILE_NAME
    cleaned_df.to_csv(processed_data_path, index=False)

    charts = create_charts(cleaned_df)
    metrics, coefficients, evaluation_df = train_model(cleaned_df)
    charts.update(create_model_charts(evaluation_df))
    summary = build_summary(cleaned_df, quality, metrics, coefficients)
    write_summary(summary)
    write_report(summary, charts)
    write_readme(summary)
    write_notebook(summary, charts)

    return {
        "raw_data_path": str(raw_data_path),
        "processed_data_path": str(processed_data_path),
        "report_path": str(REPORT_PATH),
        "notebook_path": str(NOTEBOOK_PATH),
        "summary_path": str(SUMMARY_PATH),
    }
