# Reporte de analítica: AI Job Replacement and Skill Shift Dataset

## A. Introducción
El dataset **ai_job_replacement_2020_2026_v2.csv** contiene 15,000 registros **sintéticos** sobre ocupaciones, industrias, países y métricas relacionadas con automatización, salarios y transición de habilidades entre 2020 y 2026. El objetivo del análisis fue explorar **patrones simulados** sobre cómo la IA puede afectar el riesgo de automatización, la volatilidad salarial y la urgencia de reskilling, sin presentar los resultados como evidencia causal del mercado laboral real.

## B. Limpieza y comprensión de datos
- Registros analizados: **15000**
- Columnas analizadas: **20**
- Valores nulos detectados: **0**
- Duplicados detectados: **0**
- Correcciones en `salary_change_percent`: **3** registros recalculados para mantener consistencia con `salary_before_usd` y `salary_after_usd`.
- Correcciones en `automation_risk_category`: **0**; la categoría quedó validada a partir del porcentaje de riesgo con rangos `Low` (0-29.99), `Medium` (30-59.99) y `High` (60+).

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
- El rol con mayor riesgo promedio es **Truck Driver** con **60.74%**, y también lidera la urgencia de reskilling con **41.81**.
- El país con mayor urgencia media es **India** con **36.01**, pero la brecha frente al país con menor promedio es de solo **0.42** puntos, así que las diferencias geográficas son moderadas en comparación con las diferencias por rol.
- La industria con mayor volatilidad salarial media es **Finance** con **8.20**.
- La relación entre `ai_adoption_level` y `ai_disruption_intensity` es fuerte (**0.732**), mientras que la relación entre `skill_gap_index` y `reskilling_urgency_score` también es alta (**0.702**). En cambio, la adopción de IA por sí sola casi no se relaciona con la urgencia de reskilling (**0.003**).
- Los perfiles de riesgo `High` muestran una urgencia media de reskilling de **46.31**, frente a **24.81** en la categoría `Low`.

### Interpretación
La historia que emerge del dataset sintético es más matizada que un simple “más IA implica más urgencia”. En estos datos simulados, la adopción de IA está muy asociada con la disrupción, pero la **urgencia de reskilling** se explica mejor por la **brecha de habilidades** y por la exposición del rol al riesgo de automatización. Esto convierte a la urgencia de reskilling en una métrica más útil para decisiones de talento que la disrupción por sí sola.

## D. Visualizaciones
### 1. Distribución de riesgo
![Distribución de riesgo](charts/risk_category_distribution.png)

La mayor concentración se ubica en `Medium`, lo que sirve como punto de partida para una narrativa de transición más que de reemplazo inmediato.

### 2. Riesgo promedio por rol
![Riesgo por rol](charts/role_risk.png)

`Truck Driver` y `Customer Support Rep` aparecen entre los roles más expuestos, lo que refuerza la idea de priorizar reskilling en ocupaciones más rutinarias.

### 3. Urgencia media por país
![Urgencia por país](charts/country_urgency.png)

El gráfico muestra que existen diferencias por país, pero son mucho menores que las diferencias observadas por rol o categoría de riesgo. En este dataset, la segmentación ocupacional pesa más que la geográfica.

### 4. Volatilidad salarial por industria
![Volatilidad salarial por industria](charts/industry_wage_volatility.png)

`Finance`, `Manufacturing` y `Energy` concentran la mayor volatilidad salarial media, lo que ayuda a introducir el costo económico del cambio tecnológico en la historia del proyecto.

### 5. Brecha de habilidades y urgencia de reskilling
![Brecha de habilidades vs urgencia](charts/skill_gap_vs_urgency.png)

La nube de puntos deja ver una relación positiva clara: conforme crece la brecha de habilidades, también crece la urgencia de reconversión.

### 6. Adopción de IA vs disrupción
![Adopción vs disrupción](charts/adoption_vs_disruption.png)

Esta visualización sí confirma una relación fuerte entre adopción de IA y disrupción, pero esa señal no se traslada automáticamente a la urgencia de reskilling, lo que justifica separar ambos conceptos en la narrativa.

### 7. Predicho vs real
![Predicho vs real](charts/predicted_vs_actual.png)

Este gráfico permite revisar de forma visual el ajuste del modelo. Mientras más cerca caigan los puntos de la diagonal ideal, más alineadas están las predicciones con los valores reales. En este caso, la nube confirma un ajuste útil pero todavía moderado, coherente con el `R²` del modelo.

## E. Modelo predictivo
Se entrenó una **regresión lineal** para predecir `reskilling_urgency_score` a partir de variables numéricas sencillas y explicables: año, adopción de IA, factibilidad remota, nivel educativo, crecimiento de demanda de habilidades y brecha de habilidades.

- Variable objetivo: `reskilling_urgency_score`
- Variables predictoras: `year`, `ai_adoption_level`, `remote_feasibility_score`, `education_requirement_level`, `skill_demand_growth_percent`, `skill_gap_index`
- MAE: **7.482**
- RMSE: **8.872**
- R²: **0.491**

### Coeficientes más relevantes
- `skill_gap_index`: 8.71
- `skill_demand_growth_percent`: -0.14
- `education_requirement_level`: 0.09
- `remote_feasibility_score`: 0.056
- `year`: 0.019
- `ai_adoption_level`: 0.006

### Interpretación del modelo
El modelo consigue un ajuste **moderado** (`R² = 0.491`), suficiente para un ejercicio académico y mucho más coherente con la historia de reskilling que queremos contar. La señal dominante es `skill_gap_index`, lo que respalda la idea de que la brecha de habilidades es el mejor indicador temprano de urgencia de reconversión en este escenario simulado.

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
