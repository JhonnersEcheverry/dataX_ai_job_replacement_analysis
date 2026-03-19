from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from datax_analysis.dashboard_data import (
    MODEL_DIAGNOSTIC_CHART_PATH,
    RISK_ORDER,
    apply_filters,
    correlation_frame,
    load_dashboard_bundle,
    refresh_dashboard_bundle,
)


st.set_page_config(
    page_title="Datax Storytelling Dashboard",
    layout="wide",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(224, 122, 95, 0.14), transparent 28%),
                radial-gradient(circle at top right, rgba(42, 157, 143, 0.15), transparent 24%),
                linear-gradient(180deg, #f8f4ec 0%, #f7efe4 100%);
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        .hero-card {
            background: rgba(255, 252, 247, 0.85);
            border: 1px solid rgba(38, 70, 83, 0.08);
            border-radius: 22px;
            padding: 1.2rem 1.4rem;
            box-shadow: 0 18px 50px rgba(38, 70, 83, 0.08);
            margin-bottom: 1rem;
        }
        .metric-card {
            background: rgba(255, 255, 255, 0.82);
            border: 1px solid rgba(38, 70, 83, 0.08);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            box-shadow: 0 10px 30px rgba(38, 70, 83, 0.06);
        }
        .metric-label {
            color: #264653;
            font-size: 0.88rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 0.35rem;
        }
        .metric-value {
            color: #1f2933;
            font-size: 1.9rem;
            font-weight: 700;
            line-height: 1.1;
        }
        .metric-delta {
            color: #5f6c7b;
            margin-top: 0.2rem;
            font-size: 0.9rem;
        }
        .story-card {
            background: rgba(255, 252, 247, 0.92);
            border-left: 6px solid #e76f51;
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 12px 28px rgba(38, 70, 83, 0.07);
            margin-bottom: 1rem;
        }
        .story-kicker {
            color: #b35c44;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.35rem;
            font-weight: 700;
        }
        .story-title {
            color: #1f2933;
            font-size: 1.15rem;
            font-weight: 700;
            margin: 0;
        }
        .story-body {
            color: #4b5d6b;
            margin: 0.45rem 0 0 0;
            font-size: 0.98rem;
            line-height: 1.55;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_dashboard_bundle() -> tuple[pd.DataFrame, dict]:
    return load_dashboard_bundle()


def metric_card(label: str, value: str, delta: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_delta(current: float, baseline: float, suffix: str = "") -> str:
    delta = current - baseline
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.2f}{suffix} vs vista completa"


def render_story_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="story-card">
            <div class="story-kicker">Storytelling</div>
            <p class="story-title">{title}</p>
            <p class="story-body">{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def safe_corr(left: pd.Series, right: pd.Series) -> float | None:
    if len(left) < 2 or left.nunique() < 2 or right.nunique() < 2:
        return None
    value = left.corr(right)
    if pd.isna(value):
        return None
    return float(value)


def strongest_model_feature(summary: dict) -> str:
    coefficients = summary["model_coefficients"]
    return max(coefficients, key=lambda feature: abs(coefficients[feature]))


def build_story_context(df: pd.DataFrame) -> dict:
    risk_distribution = (
        df["automation_risk_category"]
        .value_counts(normalize=True)
        .reindex(RISK_ORDER, fill_value=0)
    )
    dominant_risk = risk_distribution.idxmax()
    dominant_share = float(risk_distribution.max()) if not risk_distribution.empty else 0.0
    top_role = (
        df.groupby("job_role", as_index=False)["reskilling_urgency_score"]
        .mean()
        .sort_values("reskilling_urgency_score", ascending=False)
        .iloc[0]
    )
    top_country = (
        df.groupby("country", as_index=False)["reskilling_urgency_score"]
        .mean()
        .sort_values("reskilling_urgency_score", ascending=False)
        .iloc[0]
    )
    top_industry = (
        df.groupby("industry", as_index=False)["wage_volatility_index"]
        .mean()
        .sort_values("wage_volatility_index", ascending=False)
        .iloc[0]
    )
    risk_urgency = (
        df.groupby("automation_risk_category")["reskilling_urgency_score"]
        .mean()
        .reindex(RISK_ORDER)
    )
    high_low_gap = None
    if pd.notna(risk_urgency.get("High")) and pd.notna(risk_urgency.get("Low")):
        high_low_gap = float(risk_urgency["High"] - risk_urgency["Low"])

    return {
        "dominant_risk": dominant_risk,
        "dominant_share": dominant_share,
        "top_role": top_role,
        "top_country": top_country,
        "top_industry": top_industry,
        "high_low_gap": high_low_gap,
        "skill_gap_corr": safe_corr(df["skill_gap_index"], df["reskilling_urgency_score"]),
        "adoption_disruption_corr": safe_corr(df["ai_adoption_level"], df["ai_disruption_intensity"]),
        "adoption_urgency_corr": safe_corr(df["ai_adoption_level"], df["reskilling_urgency_score"]),
    }


def build_sidebar(df: pd.DataFrame) -> tuple[list[int], list[str], list[str], list[str], list[str]]:
    st.sidebar.markdown("## Filtros")
    years = st.sidebar.multiselect("Year", sorted(df["year"].unique().tolist()))
    countries = st.sidebar.multiselect("Country", sorted(df["country"].unique().tolist()))
    industries = st.sidebar.multiselect("Industry", sorted(df["industry"].unique().tolist()))
    roles = st.sidebar.multiselect("Job role", sorted(df["job_role"].unique().tolist()))
    risk_categories = st.sidebar.multiselect("Risk category", RISK_ORDER)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Este dashboard funciona como el storytelling interactivo del proyecto. "
        "Usa el dataset limpio y el resumen generado por el pipeline, y sus resultados deben leerse como patrones simulados."
    )
    if st.sidebar.button("Regenerar artefactos", use_container_width=True):
        with st.spinner("Actualizando dataset procesado, resumen y notebook..."):
            refresh_dashboard_bundle()
        st.cache_data.clear()
        st.rerun()

    return years, countries, industries, roles, risk_categories


def top_roles_chart(df: pd.DataFrame):
    roles = (
        df.groupby("job_role", as_index=False)["reskilling_urgency_score"]
        .mean()
        .sort_values("reskilling_urgency_score", ascending=False)
        .head(10)
    )
    return px.bar(
        roles,
        x="reskilling_urgency_score",
        y="job_role",
        orientation="h",
        color="reskilling_urgency_score",
        color_continuous_scale=["#f4a261", "#e76f51", "#d62828"],
        title="Top roles por urgencia de reskilling",
        labels={"reskilling_urgency_score": "Urgencia media", "job_role": "Rol"},
    )


def role_risk_chart(df: pd.DataFrame):
    role_risk = (
        df.groupby("job_role", as_index=False)["automation_risk_percent"]
        .mean()
        .sort_values("automation_risk_percent", ascending=False)
    )
    return px.bar(
        role_risk,
        x="automation_risk_percent",
        y="job_role",
        orientation="h",
        color="automation_risk_percent",
        color_continuous_scale=["#7fb069", "#e9c46a", "#d62828"],
        title="Riesgo medio de automatizacion por rol",
        labels={"automation_risk_percent": "Riesgo medio (%)", "job_role": "Rol"},
    )


def country_urgency_chart(df: pd.DataFrame):
    country = (
        df.groupby("country", as_index=False)["reskilling_urgency_score"]
        .mean()
        .sort_values("reskilling_urgency_score", ascending=False)
    )
    return px.bar(
        country,
        x="reskilling_urgency_score",
        y="country",
        orientation="h",
        color="reskilling_urgency_score",
        color_continuous_scale=["#5ec2b7", "#2a9d8f", "#1d6f66"],
        title="Urgencia media de reskilling por pais",
        labels={"reskilling_urgency_score": "Urgencia media", "country": "Pais"},
    )


def wage_volatility_chart(df: pd.DataFrame):
    industries = (
        df.groupby("industry", as_index=False)["wage_volatility_index"]
        .mean()
        .sort_values("wage_volatility_index", ascending=False)
    )
    return px.bar(
        industries,
        x="wage_volatility_index",
        y="industry",
        orientation="h",
        color="wage_volatility_index",
        color_continuous_scale=["#f6bd60", "#f28482", "#e76f51"],
        title="Volatilidad salarial media por industria",
        labels={"wage_volatility_index": "Indice medio", "industry": "Industria"},
    )


def skill_gap_scatter(df: pd.DataFrame):
    sample = df.sample(min(len(df), 2500), random_state=42)
    return px.scatter(
        sample,
        x="skill_gap_index",
        y="reskilling_urgency_score",
        color="automation_risk_category",
        color_discrete_map={"Low": "#7fb069", "Medium": "#e9c46a", "High": "#d62828"},
        opacity=0.7,
        title="Brecha de habilidades vs urgencia de reskilling",
        labels={
            "skill_gap_index": "Skill gap index",
            "reskilling_urgency_score": "Reskilling urgency score",
            "automation_risk_category": "Risk category",
        },
    )


def adoption_scatter(df: pd.DataFrame):
    sample = df.sample(min(len(df), 2500), random_state=42)
    return px.scatter(
        sample,
        x="ai_adoption_level",
        y="ai_disruption_intensity",
        color="automation_risk_category",
        color_discrete_map={"Low": "#7fb069", "Medium": "#e9c46a", "High": "#d62828"},
        opacity=0.68,
        title="Adopcion de IA vs intensidad de disrupcion",
        labels={
            "ai_adoption_level": "AI adoption level",
            "ai_disruption_intensity": "AI disruption intensity",
            "automation_risk_category": "Risk category",
        },
    )


def yearly_lines(df: pd.DataFrame):
    yearly = (
        df.groupby("year", as_index=False)[["automation_risk_percent", "reskilling_urgency_score", "wage_volatility_index"]]
        .mean()
        .sort_values("year")
    )
    melted = yearly.melt("year", var_name="metric", value_name="value")
    return px.line(
        melted,
        x="year",
        y="value",
        color="metric",
        markers=True,
        title="Evolucion anual de riesgo, urgencia y volatilidad",
        labels={"year": "Anio", "value": "Promedio", "metric": "Metrica"},
        color_discrete_sequence=["#264653", "#e76f51", "#2a9d8f"],
    )


def salary_boxplot(df: pd.DataFrame):
    ordered = df.copy()
    ordered["automation_risk_category"] = pd.Categorical(
        ordered["automation_risk_category"], categories=RISK_ORDER, ordered=True
    )
    return px.box(
        ordered,
        x="automation_risk_category",
        y="salary_change_percent",
        color="automation_risk_category",
        category_orders={"automation_risk_category": RISK_ORDER},
        color_discrete_map={"Low": "#7fb069", "Medium": "#e9c46a", "High": "#d62828"},
        title="Cambio salarial por categoria de riesgo",
        labels={
            "automation_risk_category": "Risk category",
            "salary_change_percent": "Salary change (%)",
        },
    )


def correlation_heatmap(df: pd.DataFrame):
    corr = correlation_frame(df)
    return px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale=["#f7efe4", "#e9c46a", "#e76f51", "#264653"],
        zmin=-1,
        zmax=1,
        title="Correlaciones entre metricas clave",
    )


def model_coefficients_chart(summary: dict):
    coefficients = summary["model_coefficients"]
    frame = pd.DataFrame(
        {"feature": list(coefficients.keys()), "coefficient": list(coefficients.values())}
    ).sort_values("coefficient", key=lambda s: s.abs(), ascending=True)
    return px.bar(
        frame,
        x="coefficient",
        y="feature",
        orientation="h",
        color="coefficient",
        color_continuous_scale=["#2a9d8f", "#f6bd60", "#d62828"],
        title="Coeficientes del modelo de reskilling",
        labels={"coefficient": "Coeficiente", "feature": "Variable"},
    )


def main() -> None:
    inject_styles()
    df, summary = get_dashboard_bundle()

    years, countries, industries, roles, risk_categories = build_sidebar(df)
    filtered = apply_filters(
        df,
        years=years,
        countries=countries,
        industries=industries,
        roles=roles,
        risk_categories=risk_categories,
    )

    if filtered.empty:
        st.warning("Los filtros actuales no devuelven registros. Ajusta la seleccion para continuar.")
        return

    story = build_story_context(filtered)
    strongest_feature = strongest_model_feature(summary)

    st.markdown(
        """
        <div class="hero-card">
            <h1 style="margin:0;color:#1f2933;">Dashboard de Storytelling: AI Job Shift</h1>
            <p style="margin:0.45rem 0 0 0;color:#4b5d6b;font-size:1.02rem;">
                Esta es la pieza central de storytelling del proyecto: una experiencia interactiva para recorrer,
                con datos y filtros, la historia de riesgo de automatizacion, urgencia de reskilling, impacto salarial
                y disrupcion por IA en un escenario laboral simulado.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_records = len(filtered)
    full_records = len(df)
    avg_risk = filtered["automation_risk_percent"].mean()
    avg_urgency = filtered["reskilling_urgency_score"].mean()
    avg_salary_change = filtered["salary_change_percent"].mean()
    avg_volatility = filtered["wage_volatility_index"].mean()

    global_risk = df["automation_risk_percent"].mean()
    global_urgency = df["reskilling_urgency_score"].mean()
    global_salary_change = df["salary_change_percent"].mean()
    global_volatility = df["wage_volatility_index"].mean()

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        metric_card("Registros", f"{total_records:,}", f"{total_records/full_records:.1%} del dataset")
    with col2:
        metric_card("Riesgo medio", f"{avg_risk:.2f}%", format_delta(avg_risk, global_risk, "%"))
    with col3:
        metric_card("Urgencia media", f"{avg_urgency:.2f}", format_delta(avg_urgency, global_urgency))
    with col4:
        metric_card("Cambio salarial", f"{avg_salary_change:.2f}%", format_delta(avg_salary_change, global_salary_change, "%"))
    with col5:
        metric_card("Volatilidad", f"{avg_volatility:.2f}", format_delta(avg_volatility, global_volatility))

    filtered_csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Descargar datos filtrados",
        data=filtered_csv,
        file_name="ai_job_shift_filtered.csv",
        mime="text/csv",
        use_container_width=False,
    )

    overview_tab, risk_tab, salary_tab, model_tab = st.tabs(
        ["Acto 1: Panorama", "Acto 2: Donde intervenir", "Acto 3: Impacto", "Acto 4: Modelo"]
    )

    with overview_tab:
        render_story_card(
            "Acto 1. La historia arranca en la exposicion general",
            f"En la vista actual, la categoria dominante es {story['dominant_risk']} y concentra "
            f"el {story['dominant_share']:.1%} de los registros filtrados. El dashboard no busca contar "
            "un reemplazo inmediato y uniforme, sino mostrar como cambia la exposicion a lo largo del tiempo "
            "y por que la transicion importa mas que una lectura binaria del riesgo.",
        )
        left, right = st.columns([1, 1])
        with left:
            fig = top_roles_chart(filtered)
            fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = yearly_lines(filtered)
            st.plotly_chart(fig, use_container_width=True)

        left, right = st.columns([1, 1])
        with left:
            fig = adoption_scatter(filtered)
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("### Insights rapidos")
            st.write(
                f"- El rol con mayor urgencia media en la vista actual es **{story['top_role']['job_role']}** "
                f"({story['top_role']['reskilling_urgency_score']:.2f})."
            )
            st.write(
                f"- El pais con mayor urgencia media es **{story['top_country']['country']}** "
                f"({story['top_country']['reskilling_urgency_score']:.2f})."
            )
            st.write(
                f"- La industria con mayor volatilidad salarial media es **{story['top_industry']['industry']}** "
                f"({story['top_industry']['wage_volatility_index']:.2f})."
            )
            st.write(
                "- Interpreta los resultados como patrones simulados plausibles, no como prueba causal del mercado real."
            )

    with risk_tab:
        risk_story = (
            f"{story['top_role']['job_role']} lidera la urgencia media con "
            f"{story['top_role']['reskilling_urgency_score']:.2f}. "
        )
        if story["high_low_gap"] is not None:
            risk_story += (
                f"Ademas, la categoria High supera a Low por {story['high_low_gap']:.2f} puntos "
                "de urgencia media, lo que vuelve mas clara la prioridad de intervencion. "
            )
        if story["skill_gap_corr"] is not None:
            risk_story += (
                f"La correlacion entre skill_gap_index y reskilling_urgency_score en la vista actual es "
                f"{story['skill_gap_corr']:.3f}, reforzando que la brecha de habilidades es el centro de la historia."
            )
        render_story_card("Acto 2. La prioridad real esta en donde intervenir primero", risk_story)
        left, right = st.columns([1, 1])
        with left:
            fig = role_risk_chart(filtered)
            fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = skill_gap_scatter(filtered)
            st.plotly_chart(fig, use_container_width=True)

        fig = correlation_heatmap(filtered)
        st.plotly_chart(fig, use_container_width=True)

    with salary_tab:
        impact_story = (
            f"El costo economico del cambio se siente con mas fuerza en {story['top_industry']['industry']}, "
            f"que lidera la volatilidad salarial media con {story['top_industry']['wage_volatility_index']:.2f}. "
            f"En paralelo, {story['top_country']['country']} encabeza la urgencia media con "
            f"{story['top_country']['reskilling_urgency_score']:.2f}, aunque el dashboard invita a leer "
            "la geografia como un matiz y no como la explicacion principal."
        )
        render_story_card("Acto 3. La disrupcion tambien deja una huella economica", impact_story)
        left, right = st.columns([1, 1])
        with left:
            fig = country_urgency_chart(filtered)
            fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = wage_volatility_chart(filtered)
            fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

        fig = salary_boxplot(filtered)
        st.plotly_chart(fig, use_container_width=True)

    with model_tab:
        metrics = summary["model_metrics"]
        model_story = (
            f"El modelo no reemplaza la lectura analitica; la respalda. Con un R2 de {metrics['r2']:.3f}, "
            f"la senal mas fuerte sigue siendo {strongest_feature}, mientras que la relacion entre "
            f"ai_adoption_level y reskilling_urgency_score se mantiene "
            f"{f'en {story['adoption_urgency_corr']:.3f}' if story['adoption_urgency_corr'] is not None else 'debil o insuficiente en la vista actual'}. "
            "Eso deja una conclusion clara: la historia principal del proyecto es la priorizacion del reskilling."
        )
        render_story_card("Acto 4. El modelo valida la narrativa, no la sustituye", model_story)
        model_col1, model_col2, model_col3 = st.columns(3)
        model_col1.metric("Target", metrics["target"])
        model_col2.metric("MAE", f"{metrics['mae']:.3f}")
        model_col3.metric("R2", f"{metrics['r2']:.3f}")

        left, right = st.columns([1.15, 0.85])
        with left:
            fig = model_coefficients_chart(summary)
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("### Lectura del modelo")
            st.write(
                "El modelo se entrena sobre todo el dataset procesado, no sobre la vista filtrada. "
                "Su objetivo es estimar `reskilling_urgency_score` con variables numericas simples y explicables."
            )
            st.write(
                f"- Variables usadas: {', '.join(metrics['features'])}"
            )
            st.write(
                f"- La mejor señal del modelo es **{strongest_feature}**, "
                "lo que refuerza el peso de la brecha de habilidades en la historia del proyecto."
            )
            st.write(
                "- El desempeño es moderado y esta pensado como apoyo exploratorio, no como sistema de decision automatica."
            )
            st.write(
                "- El dataset es sintetico; evita leer los coeficientes como relaciones causales del mundo real."
            )

        st.markdown("### Predicho vs real")
        st.caption(
            "La diagonal representa el ajuste ideal. Cuanto mas cerca se ubican los puntos, mejor acompana el modelo a los valores reales."
        )
        if MODEL_DIAGNOSTIC_CHART_PATH.exists():
            st.image(str(MODEL_DIAGNOSTIC_CHART_PATH), use_container_width=True)
        else:
            st.info("No se encontro el grafico diagnostico del modelo. Usa 'Regenerar artefactos' para crearlo.")


if __name__ == "__main__":
    main()
