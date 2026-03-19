# Datax Analytics Project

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
- Nombre: `ai_job_replacement_2020_2026_v2.csv`
- Registros: `15000`
- Columnas: `20`
- Tema: Patrones simulados sobre como la IA reconfigura riesgo de automatizacion, salarios y urgencia de reskilling entre 2020 y 2026.

## Modelo
Se entrenó una regresión lineal para estimar `reskilling_urgency_score`.

- MAE: `7.482`
- RMSE: `8.872`
- R²: `0.491`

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

print("\nTop 5 roles por urgencia de reskilling")
print(
    df.groupby("job_role")["reskilling_urgency_score"]
      .mean()
      .sort_values(ascending=False)
      .head(5)
      .round(2)
)

print("\nTop 5 industrias por volatilidad salarial")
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
