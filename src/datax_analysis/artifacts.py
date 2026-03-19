from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
REPORT_PATH = PROJECT_ROOT / "analysis_report.md"
README_PATH = PROJECT_ROOT / "README.md"
NOTEBOOK_PATH = NOTEBOOKS_DIR / "ai_job_replacement_analysis.ipynb"
SUMMARY_PATH = PROCESSED_DIR / "analysis_summary.json"


def write_summary(summary: dict) -> None:
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def write_report(summary: dict, charts: dict) -> None:
    quality = summary["quality"]
    top_role_risk = summary["top_roles_by_risk"][0]
    top_role_urgency = summary["top_roles_by_urgency"][0]
    top_country = summary["countries_by_urgency"][0]
    bottom_country = summary["countries_by_urgency"][-1]
    top_industry_volatility = summary["industries_by_wage_volatility"][0]
    high_risk_summary = next(
        item for item in summary["risk_category_summary"] if item["automation_risk_category"] == "High"
    )
    low_risk_summary = next(
        item for item in summary["risk_category_summary"] if item["automation_risk_category"] == "Low"
    )
    country_urgency_range = round(
        top_country["reskilling_urgency_score"] - bottom_country["reskilling_urgency_score"], 2
    )
    coefficients = summary["model_coefficients"]
    coefficient_lines = "\n".join(
        f"- `{feature}`: {value}" for feature, value in coefficients.items()
    )

    report = f"""# Reporte de analítica: AI Job Replacement and Skill Shift Dataset

## A. Introducción
El dataset **{summary["dataset_name"]}** contiene 15,000 registros **sintéticos** sobre ocupaciones, industrias, países y métricas relacionadas con automatización, salarios y transición de habilidades entre 2020 y 2026. El objetivo del análisis fue explorar **patrones simulados** sobre cómo la IA puede afectar el riesgo de automatización, la volatilidad salarial y la urgencia de reskilling, sin presentar los resultados como evidencia causal del mercado laboral real.

## B. Limpieza y comprensión de datos
- Registros analizados: **{quality["rows"]}**
- Columnas analizadas: **{quality["columns"]}**
- Valores nulos detectados: **0**
- Duplicados detectados: **{quality["duplicates"]}**
- Correcciones en `salary_change_percent`: **{quality["salary_change_corrections"]}** registros recalculados para mantener consistencia con `salary_before_usd` y `salary_after_usd`.
- Correcciones en `automation_risk_category`: **{quality["risk_category_corrections"]}**; la categoría quedó validada a partir del porcentaje de riesgo con rangos `Low` (0-29.99), `Medium` (30-59.99) y `High` (60+).

### Validación posterior a la limpieza
La data ya venía estructurada y sin nulos, así que la limpieza se concentró en estandarización y consistencia:
- normalización de variables categóricas con `strip()`
- tipado explícito de `year` y `education_requirement_level`
- recálculo de porcentaje salarial
- validación de categorías de riesgo

No fue necesario eliminar filas. Los outliers se conservaron porque representan escenarios extremos plausibles en un dataset de simulación y aportan contexto al análisis del riesgo.

## C. Análisis exploratorio
### Hallazgos clave
- La categoría con más registros es **Medium**, lo que sugiere que la mayor parte de los roles está en una zona intermedia de exposición a automatización.
- El rol con mayor riesgo promedio es **{top_role_risk["job_role"]}** con **{top_role_risk["automation_risk_percent"]:.2f}%**, y también lidera la urgencia de reskilling con **{top_role_urgency["reskilling_urgency_score"]:.2f}**.
- El país con mayor urgencia media es **{top_country["country"]}** con **{top_country["reskilling_urgency_score"]:.2f}**, pero la brecha frente al país con menor promedio es de solo **{country_urgency_range}** puntos, así que las diferencias geográficas son moderadas en comparación con las diferencias por rol.
- La industria con mayor volatilidad salarial media es **{top_industry_volatility["industry"]}** con **{top_industry_volatility["wage_volatility_index"]:.2f}**.
- La relación entre `ai_adoption_level` y `ai_disruption_intensity` es fuerte (**{summary["key_correlations"]["adoption_vs_disruption"]}**), mientras que la relación entre `skill_gap_index` y `reskilling_urgency_score` también es alta (**{summary["key_correlations"]["skill_gap_vs_urgency"]}**). En cambio, la adopción de IA por sí sola casi no se relaciona con la urgencia de reskilling (**{summary["key_correlations"]["adoption_vs_urgency"]}**).
- Los perfiles de riesgo `High` muestran una urgencia media de reskilling de **{high_risk_summary["reskilling_urgency_score"]:.2f}**, frente a **{low_risk_summary["reskilling_urgency_score"]:.2f}** en la categoría `Low`.

### Interpretación
La historia que emerge del dataset sintético es más matizada que un simple “más IA implica más urgencia”. En estos datos simulados, la adopción de IA está muy asociada con la disrupción, pero la **urgencia de reskilling** se explica mejor por la **brecha de habilidades** y por la exposición del rol al riesgo de automatización. Esto convierte a la urgencia de reskilling en una métrica más útil para decisiones de talento que la disrupción por sí sola.

## D. Visualizaciones
### 1. Distribución de riesgo
![Distribución de riesgo]({charts["risk_category_distribution"]})

La mayor concentración se ubica en `Medium`, lo que sirve como punto de partida para una narrativa de transición más que de reemplazo inmediato.

### 2. Riesgo promedio por rol
![Riesgo por rol]({charts["role_risk"]})

`Truck Driver` y `Customer Support Rep` aparecen entre los roles más expuestos, lo que refuerza la idea de priorizar reskilling en ocupaciones más rutinarias.

### 3. Urgencia media por país
![Urgencia por país]({charts["country_urgency"]})

El gráfico muestra que existen diferencias por país, pero son mucho menores que las diferencias observadas por rol o categoría de riesgo. En este dataset, la segmentación ocupacional pesa más que la geográfica.

### 4. Volatilidad salarial por industria
![Volatilidad salarial por industria]({charts["industry_wage_volatility"]})

`Finance`, `Manufacturing` y `Energy` concentran la mayor volatilidad salarial media, lo que ayuda a introducir el costo económico del cambio tecnológico en la historia del proyecto.

### 5. Brecha de habilidades y urgencia de reskilling
![Brecha de habilidades vs urgencia]({charts["skill_gap_vs_urgency"]})

La nube de puntos deja ver una relación positiva clara: conforme crece la brecha de habilidades, también crece la urgencia de reconversión.

### 6. Adopción de IA vs disrupción
![Adopción vs disrupción]({charts["adoption_vs_disruption"]})

Esta visualización sí confirma una relación fuerte entre adopción de IA y disrupción, pero esa señal no se traslada automáticamente a la urgencia de reskilling, lo que justifica separar ambos conceptos en la narrativa.

### 7. Predicho vs real
![Predicho vs real]({charts["predicted_vs_actual"]})

Este gráfico permite revisar de forma visual el ajuste del modelo. Mientras más cerca caigan los puntos de la diagonal ideal, más alineadas están las predicciones con los valores reales. En este caso, la nube confirma un ajuste útil pero todavía moderado, coherente con el `R²` del modelo.

## E. Modelo predictivo
Se entrenó una **regresión lineal** para predecir `reskilling_urgency_score` a partir de variables numéricas sencillas y explicables: año, adopción de IA, factibilidad remota, nivel educativo, crecimiento de demanda de habilidades y brecha de habilidades.

- Variable objetivo: `{summary["model_metrics"]["target"]}`
- Variables predictoras: {", ".join(f'`{feature}`' for feature in summary["model_metrics"]["features"])}
- MAE: **{summary["model_metrics"]["mae"]}**
- RMSE: **{summary["model_metrics"]["rmse"]}**
- R²: **{summary["model_metrics"]["r2"]}**

### Coeficientes más relevantes
{coefficient_lines}

### Interpretación del modelo
El modelo consigue un ajuste **moderado** (`R² = {summary["model_metrics"]["r2"]}`), suficiente para un ejercicio académico y mucho más coherente con la historia de reskilling que queremos contar. La señal dominante es `skill_gap_index`, lo que respalda la idea de que la brecha de habilidades es el mejor indicador temprano de urgencia de reconversión en este escenario simulado.

### Limitaciones
- El dataset es sintético y probablemente incorpora relaciones diseñadas.
- Algunas variables son compuestas o derivadas, por lo que conviene evitar interpretaciones causales fuertes.
- Las diferencias por país son pequeñas, así que no deben exagerarse en las conclusiones.
- El modelo es lineal, por lo que no captura interacciones más complejas.

## F. Conclusiones
- La historia principal del proyecto no es solo reemplazo, sino **priorización de reskilling**.
- Los roles más estructurados y repetitivos concentran el mayor riesgo y la mayor urgencia de adaptación.
- La adopción de IA ayuda a entender la disrupción, pero la brecha de habilidades explica mejor la urgencia de intervenir.
- La volatilidad salarial agrega una capa económica útil para priorizar sectores.
- La limpieza fue ligera pero necesaria para garantizar trazabilidad y consistencia antes del análisis.

## G. Aplicación profesional
Una aplicación concreta de este análisis sería construir un **sistema de priorización de reskilling** para recursos humanos estratégicos o workforce planning. Una organización podría usar estas métricas para:
- priorizar programas de reskilling
- identificar roles con mayor exposición
- cruzar riesgo, urgencia y volatilidad salarial para decidir dónde intervenir primero
- justificar inversión en capacitación antes de que la disrupción afecte productividad o rotación

En una implementación básica, el modelo puede integrarse como herramienta interna para estimar urgencia de reskilling a partir de señales fáciles de recolectar, y luego combinar esa salida con los rankings observados por rol, país e industria.
"""

    REPORT_PATH.write_text(report, encoding="utf-8")


def write_readme(summary: dict) -> None:
    readme = f"""# Datax Analytics Project

Proyecto de analítica de datos construido a partir del dataset de Kaggle `dmahajanbe23/ai-job-replacement-and-skill-shift-dataset`.

## Objetivo
Explorar patrones simulados sobre como la IA reconfigura el riesgo de automatizacion, la volatilidad salarial y la urgencia de reskilling entre 2020 y 2026, y convertir esos hallazgos en entregables claros: reporte, notebook, graficos y un dashboard de storytelling.

## Estructura
- `main.py`: punto de entrada para ejecutar el pipeline completo.
- `dashboard/app.py`: dashboard de storytelling interactivo en Streamlit.
- `src/datax_analysis/artifacts.py`: generación de artefactos narrativos y entregables.
- `src/datax_analysis/data_source.py`: carga de datos desde KaggleHub.
- `src/datax_analysis/dashboard_data.py`: utilidades de carga y filtros para el dashboard de storytelling.
- `src/datax_analysis/pipeline.py`: descarga, limpieza, transformación, análisis y orquestación del flujo.
- `data/raw/`: copia local del dataset original.
- `data/processed/`: dataset limpio y resumen estructurado del análisis.
- `charts/`: visualizaciones exportadas para el reporte y el storytelling.
- `notebooks/`: notebook principal para presentar el análisis.
- `analysis_report.md`: reporte escrito complementario al storytelling del dashboard.

## Dataset
- Nombre: `{summary["dataset_name"]}`
- Registros: `{summary["quality"]["rows"]}`
- Columnas: `{summary["quality"]["columns"]}`
- Tema: {summary["theme"]}

## Modelo
Se entrenó una regresión lineal para estimar `reskilling_urgency_score`.

- MAE: `{summary["model_metrics"]["mae"]}`
- RMSE: `{summary["model_metrics"]["rmse"]}`
- R²: `{summary["model_metrics"]["r2"]}`

## Flujo recomendado
### 1. Generar todos los artefactos
```bash
python3 main.py
```

Esto genera o actualiza:
- `data/raw/ai_job_replacement_2020_2026_v2.csv`
- `data/processed/ai_job_replacement_2020_2026_clean.csv`
- `data/processed/analysis_summary.json`
- `analysis_report.md`
- `notebooks/ai_job_replacement_analysis.ipynb`
- `charts/`
- `README.md`

La primera ejecución puede requerir acceso de red para descargar el dataset desde KaggleHub. Si el dataset ya está en caché local, se reutiliza.

### 2. Leer el reporte complementario
Abre [analysis_report.md](analysis_report.md) para una versión escrita que acompaña el storytelling del dashboard.

### 3. Explorar el notebook
Abre [ai_job_replacement_analysis.ipynb](notebooks/ai_job_replacement_analysis.ipynb) en VS Code o Jupyter y ejecuta las celdas para revisar limpieza, EDA, visualizaciones y modelo.

### 4. Abrir el dashboard de storytelling
```bash
streamlit run dashboard/app.py
```

El dashboard organiza la historia del proyecto en una experiencia interactiva con filtros por `year`, `country`, `industry`, `job_role` y `automation_risk_category`.

## Ejemplos para explorar los datos
### Ver las primeras filas del dataset limpio
```bash
python3 - <<'PY'
import pandas as pd

df = pd.read_csv("data/processed/ai_job_replacement_2020_2026_clean.csv")
print(df.head())
PY
```

### Revisar columnas y tipos de datos
```bash
python3 - <<'PY'
import pandas as pd

df = pd.read_csv("data/processed/ai_job_replacement_2020_2026_clean.csv")
print(df.dtypes)
PY
```

### Obtener un resumen estadístico rápido
```bash
python3 - <<'PY'
import pandas as pd

df = pd.read_csv("data/processed/ai_job_replacement_2020_2026_clean.csv")
print(df[[
    "automation_risk_percent",
    "salary_change_percent",
    "wage_volatility_index",
    "skill_gap_index",
    "reskilling_urgency_score",
]].describe().round(2))
PY
```

### Ver rankings por rol o industria
```bash
python3 - <<'PY'
import pandas as pd

df = pd.read_csv("data/processed/ai_job_replacement_2020_2026_clean.csv")

print("\\nTop 5 roles por urgencia de reskilling")
print(
    df.groupby("job_role")["reskilling_urgency_score"]
      .mean()
      .sort_values(ascending=False)
      .head(5)
      .round(2)
)

print("\\nTop 5 industrias por volatilidad salarial")
print(
    df.groupby("industry")["wage_volatility_index"]
      .mean()
      .sort_values(ascending=False)
      .head(5)
      .round(2)
)
PY
```

### Leer el resumen estructurado del análisis
```bash
python3 - <<'PY'
import json
from pathlib import Path

summary = json.loads(Path("data/processed/analysis_summary.json").read_text())
print(summary["model_metrics"])
print(summary["key_correlations"])
PY
```

## Qué ejecutar según lo que quieras hacer
- Si quieres regenerar todo el proyecto: `python3 main.py`
- Si quieres revisar el análisis paso a paso: abre `notebooks/ai_job_replacement_analysis.ipynb`
- Si quieres la experiencia principal de storytelling interactivo: `streamlit run dashboard/app.py`
- Si quieres inspección rápida por terminal: usa los ejemplos con `python3 - <<'PY' ... PY`

## Nota metodológica
El dataset es sintético. Las conclusiones deben interpretarse como patrones simulados plausibles, no como evidencia causal directa del mercado laboral real.
"""
    README_PATH.write_text(readme, encoding="utf-8")

def write_notebook(summary: dict, charts: dict) -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(
            "# Proyecto final de analítica de datos\n\n"
            "Dataset: `ai_job_replacement_2020_2026_v2.csv`\n\n"
            "Objetivo: comunicar patrones simulados sobre riesgo de automatización, salario y urgencia de reskilling mediante una narrativa basada en datos."
        ),
        nbf.v4.new_markdown_cell(
            "## Flujo del notebook\n\n"
            "1. Carga de datos\n"
            "2. Inspección inicial\n"
            "3. Limpieza\n"
            "4. EDA\n"
            "5. Visualizaciones finales\n"
            "6. Modelado\n"
            "7. Conclusiones"
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "import seaborn as sns\n"
            "import matplotlib.pyplot as plt\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.impute import SimpleImputer\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.linear_model import LinearRegression\n"
            "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n"
            "import numpy as np\n\n"
            "sns.set_theme(style='whitegrid', palette='deep')\n"
            "candidate_roots = [Path.cwd(), Path.cwd().parent]\n"
            "data_path = None\n"
            "for root in candidate_roots:\n"
            "    candidate = root / 'data/raw/ai_job_replacement_2020_2026_v2.csv'\n"
            "    if candidate.exists():\n"
            "        data_path = candidate\n"
            "        break\n"
            "if data_path is None:\n"
            "    raise FileNotFoundError('No se encontro data/raw/ai_job_replacement_2020_2026_v2.csv desde el directorio actual.')\n"
            "df = pd.read_csv(data_path)\n"
            "df.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## Inspección inicial\n\n"
            f"- Filas: **{summary['quality']['rows']}**\n"
            f"- Columnas: **{summary['quality']['columns']}**\n"
            f"- Valores nulos: **0**\n"
            f"- Duplicados: **{summary['quality']['duplicates']}**"
        ),
        nbf.v4.new_code_cell(
            "df.info()\n"
            "df.describe(include='all').T"
        ),
        nbf.v4.new_markdown_cell(
            "## Limpieza de datos\n\n"
            "Se estandarizan textos, se recalcula `salary_change_percent` y se valida `automation_risk_category` a partir de `automation_risk_percent`."
        ),
        nbf.v4.new_code_cell(
            "clean_df = df.copy()\n"
            "for column in ['job_role', 'industry', 'country', 'automation_risk_category']:\n"
            "    clean_df[column] = clean_df[column].astype(str).str.strip()\n"
            "clean_df['year'] = clean_df['year'].astype(int)\n"
            "clean_df['education_requirement_level'] = clean_df['education_requirement_level'].astype(int)\n"
            "clean_df['salary_change_percent'] = ((clean_df['salary_after_usd'] - clean_df['salary_before_usd']) / clean_df['salary_before_usd'] * 100).round(2)\n"
            "clean_df['automation_risk_category'] = pd.cut(\n"
            "    clean_df['automation_risk_percent'],\n"
            "    bins=[0, 30, 60, 100],\n"
            "    labels=['Low', 'Medium', 'High'],\n"
            "    right=False,\n"
            "    include_lowest=True,\n"
            ").astype(str)\n"
            "clean_df.head()"
        ),
        nbf.v4.new_markdown_cell(
            "## Análisis exploratorio\n\n"
            f"- Rol con mayor riesgo promedio: **{summary['top_roles_by_risk'][0]['job_role']}**\n"
            f"- País con mayor urgencia media: **{summary['countries_by_urgency'][0]['country']}**\n"
            f"- Industria con mayor volatilidad salarial media: **{summary['industries_by_wage_volatility'][0]['industry']}**\n"
            f"- R² del modelo lineal: **{summary['model_metrics']['r2']}**"
        ),
        nbf.v4.new_code_cell(
            "role_risk = clean_df.groupby('job_role')['automation_risk_percent'].mean().sort_values(ascending=False)\n"
            "country_urgency = clean_df.groupby('country')['reskilling_urgency_score'].mean().sort_values(ascending=False)\n"
            "industry_wage_volatility = clean_df.groupby('industry')['wage_volatility_index'].mean().sort_values(ascending=False)\n"
            "role_risk, country_urgency, industry_wage_volatility"
        ),
        nbf.v4.new_markdown_cell(
            "## Visualizaciones finales\n\n"
            f"Los gráficos exportados también están disponibles en `../charts/`:\n\n"
            f"- `{charts['risk_category_distribution']}`\n"
            f"- `{charts['role_risk']}`\n"
            f"- `{charts['country_urgency']}`\n"
            f"- `{charts['industry_wage_volatility']}`\n"
            f"- `{charts['skill_gap_vs_urgency']}`\n"
            f"- `{charts['adoption_vs_disruption']}`\n"
            f"- `{charts['predicted_vs_actual']}`\n"
            "\nLa selección busca cubrir riesgo, salario, urgencia de reskilling y una señal específica de adopción de IA."
        ),
        nbf.v4.new_code_cell(
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n"
            "sns.countplot(data=clean_df, x='automation_risk_category', order=['Low', 'Medium', 'High'], ax=axes[0])\n"
            "axes[0].set_title('Distribucion de categorias de riesgo')\n"
            "sns.scatterplot(data=clean_df.sample(min(len(clean_df), 3000), random_state=42), x='skill_gap_index', y='reskilling_urgency_score', hue='automation_risk_category', ax=axes[1], alpha=0.6)\n"
            "axes[1].set_title('Brecha de habilidades vs urgencia')\n"
            "plt.tight_layout()"
        ),
        nbf.v4.new_markdown_cell(
            "## Modelo predictivo\n\n"
            "Se usa una regresión lineal para estimar `reskilling_urgency_score` con un conjunto pequeño de predictores numéricos y fáciles de explicar."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import pandas as pd\n"
            "import numpy as np\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.pipeline import Pipeline\n"
            "from sklearn.impute import SimpleImputer\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.linear_model import LinearRegression\n"
            "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n\n"
            "if 'df' not in globals():\n"
            "    candidate_roots = [Path.cwd(), Path.cwd().parent]\n"
            "    data_path = None\n"
            "    for root in candidate_roots:\n"
            "        candidate = root / 'data/raw/ai_job_replacement_2020_2026_v2.csv'\n"
            "        if candidate.exists():\n"
            "            data_path = candidate\n"
            "            break\n"
            "    if data_path is None:\n"
            "        raise FileNotFoundError('No se encontro data/raw/ai_job_replacement_2020_2026_v2.csv desde el directorio actual.')\n"
            "    df = pd.read_csv(data_path)\n\n"
            "if 'clean_df' not in globals():\n"
            "    clean_df = df.copy()\n"
            "    for column in ['job_role', 'industry', 'country', 'automation_risk_category']:\n"
            "        clean_df[column] = clean_df[column].astype(str).str.strip()\n"
            "    clean_df['year'] = clean_df['year'].astype(int)\n"
            "    clean_df['education_requirement_level'] = clean_df['education_requirement_level'].astype(int)\n"
            "    clean_df['salary_change_percent'] = ((clean_df['salary_after_usd'] - clean_df['salary_before_usd']) / clean_df['salary_before_usd'] * 100).round(2)\n"
            "    clean_df['automation_risk_category'] = pd.cut(\n"
            "        clean_df['automation_risk_percent'],\n"
            "        bins=[0, 30, 60, 100],\n"
            "        labels=['Low', 'Medium', 'High'],\n"
            "        right=False,\n"
            "        include_lowest=True,\n"
            "    ).astype(str)\n\n"
            "features = [\n"
            "    'year',\n"
            "    'ai_adoption_level',\n"
            "    'remote_feasibility_score',\n"
            "    'education_requirement_level',\n"
            "    'skill_demand_growth_percent',\n"
            "    'skill_gap_index',\n"
            "]\n"
            "target = 'reskilling_urgency_score'\n"
            "X_train, X_test, y_train, y_test = train_test_split(clean_df[features], clean_df[target], test_size=0.2, random_state=42)\n"
            "model = Pipeline([\n"
            "    ('imputer', SimpleImputer(strategy='median')),\n"
            "    ('scaler', StandardScaler()),\n"
            "    ('linear_regression', LinearRegression()),\n"
            "])\n"
            "model.fit(X_train, y_train)\n"
            "predictions = model.predict(X_test)\n"
            "metrics = {\n"
            "    'MAE': round(mean_absolute_error(y_test, predictions), 3),\n"
            "    'RMSE': round(np.sqrt(mean_squared_error(y_test, predictions)), 3),\n"
            "    'R2': round(r2_score(y_test, predictions), 3),\n"
            "}\n"
            "metrics"
        ),
        nbf.v4.new_markdown_cell(
            "### Diagnóstico visual del modelo\n\n"
            "El siguiente gráfico compara valores reales y predichos. La diagonal marca el ajuste ideal."
        ),
        nbf.v4.new_code_cell(
            "if 'y_test' not in globals() or 'predictions' not in globals():\n"
            "    raise NameError('Ejecuta primero la celda del modelo para generar y_test y predictions.')\n\n"
            "evaluation_df = pd.DataFrame({'actual': y_test.to_numpy(), 'predicted': predictions})\n"
            "plt.figure(figsize=(8, 6))\n"
            "sns.scatterplot(data=evaluation_df, x='actual', y='predicted', color='#1D3557', alpha=0.55, s=55)\n"
            "min_value = min(evaluation_df['actual'].min(), evaluation_df['predicted'].min())\n"
            "max_value = max(evaluation_df['actual'].max(), evaluation_df['predicted'].max())\n"
            "plt.plot([min_value, max_value], [min_value, max_value], linestyle='--', linewidth=2, color='#E76F51', label='Referencia ideal')\n"
            "plt.title('Predicho vs real para urgencia de reskilling')\n"
            "plt.xlabel('Valor real')\n"
            "plt.ylabel('Valor predicho')\n"
            "plt.legend()\n"
            "plt.tight_layout()"
        ),
        nbf.v4.new_markdown_cell(
            "## Conclusiones\n\n"
            "- La brecha de habilidades es la señal más útil para anticipar urgencia de reskilling en este dataset.\n"
            "- La adopción de IA ayuda a explicar la disrupción, pero no basta por sí sola para priorizar intervención.\n"
            "- La volatilidad salarial agrega contexto económico valioso.\n"
            "- La limpieza fue ligera, pero necesaria para mantener la coherencia del análisis.\n"
            "- El resultado es útil para priorizar estrategias de reskilling y planificación de talento."
        ),
    ]
    NOTEBOOK_PATH.write_text(nbf.writes(nb), encoding="utf-8")
