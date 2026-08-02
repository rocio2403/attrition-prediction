# Predicción de Rotación de Empleados (Employee Attrition)

Proyecto final del curso de **Machine Learning — Talento Tech** (Ministerio de Educación, Ciudad Autónoma de Buenos Aires, 80 hs).

Modelo de clasificación para anticipar qué empleados tienen mayor probabilidad de abandonar la empresa, usando el dataset **IBM HR Analytics Employee Attrition & Performance**.

🔗 [Ver el análisis completo en mi portfolio](https://rociodominguez.vercel.app/proyecto-attrition.html)

---

## El problema

La pérdida inesperada de empleados clave impacta en la productividad, provoca fuga de conocimiento y genera costos significativos de reclutamiento y capacitación. Este proyecto usa Machine Learning para identificar, con anticipación, qué empleados tienen mayor riesgo de renuncia — para que Recursos Humanos pueda actuar de forma preventiva.

- **Dataset:** IBM HR Analytics (1.470 empleados, 35 variables)
- **Tipo de problema:** Clasificación binaria supervisada (`Attrition = 1` / `0`)
- **Desafío principal:** fuerte desbalance de clases — solo el ~16% de los empleados del dataset renunció

## Metodología

1. **Análisis Exploratorio de Datos (EDA):** distribución de la variable objetivo, detección de outliers, correlaciones entre variables numéricas.
2. **Preprocesamiento:** encoding de variables categóricas (Label/One-Hot), estandarización con `StandardScaler`, división estratificada 80/20 (`stratify=y`).
3. **Modelado:** comparación de dos algoritmos con `class_weight='balanced'` para compensar el desbalance:
   - **Random Forest** (ensamble, no lineal)
   - **Regresión Logística** (lineal, línea de base)
4. **Evaluación:** más allá de Accuracy — Precision, Recall, F1-Score, ROC AUC y matrices de confusión, por ser las métricas apropiadas frente a clases desbalanceadas.
5. **Validación:** validación cruzada de 5 particiones (5-Fold CV) sobre ROC AUC para medir la estabilidad de cada modelo.

## Resultados

| Modelo | Accuracy (test) | Recall — clase renuncia | ROC AUC (test) | ROC AUC (5-fold CV) |
|---|---|---|---|---|
| Random Forest | 83% | **6%** (3/47 casos detectados) | 0,75 | 0,80 |
| Regresión Logística | 75% | **62%** (29/47 casos detectados) | 0,80 | 0,83 |

El Random Forest logra mejor Accuracy general, pero es engañoso: casi no detecta los casos reales de renuncia. La Regresión Logística sacrifica algo de Accuracy y precisión a cambio de detectar la mayoría de los empleados en riesgo real — la métrica correcta para este problema de negocio, donde un falso negativo (no detectar a alguien que se va) es mucho más costoso que un falso positivo.

<p align="center">
  <img src="images/01_distribucion_clases.png" width="420" alt="Distribución de la variable Attrition">
  <img src="images/02_matriz_correlacion.png" width="420" alt="Matriz de correlación">
</p>
<p align="center">
  <img src="images/03_curvas_roc.png" width="420" alt="Curvas ROC">
  <img src="images/04_matrices_confusion.png" width="420" alt="Matrices de confusión">
</p>
<p align="center">
  <img src="images/05_importancia_variables.png" width="600" alt="Importancia de variables">
</p>

## Conclusión

La Regresión Logística resultó la alternativa más adecuada para este conjunto de datos: aunque el Random Forest tuvo mayor Accuracy, su capacidad real para identificar empleados en riesgo fue muy limitada por su sesgo hacia la clase mayoritaria. Desde la perspectiva de negocio, la detección temprana de empleados en riesgo permite implementar estrategias preventivas de retención, y es preferible asumir más falsos positivos que dejar pasar a alguien que realmente va a renunciar.

**Líneas de trabajo futuro:**
- Balanceo sintético de clases con SMOTE
- Optimización de hiperparámetros con GridSearchCV / RandomizedSearchCV
- Ajuste del umbral de decisión (threshold) según el costo de negocio de cada tipo de error
- Feature engineering adicional
- Evaluar modelos de gradient boosting (XGBoost, LightGBM, CatBoost)

## Cómo correrlo

```bash
pip install -r requirements.txt
python src/attrition_prediction.py
```

El script descarga automáticamente el dataset desde Kaggle mediante `kagglehub` (`pavansubhasht/ibm-hr-analytics-attrition-dataset`).

## Herramientas

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn

---

**Autora:** Rocío Domínguez — Estudiante de Ciencia de Datos (UBA)
[Portfolio](https://rociodominguez.vercel.app/) · [LinkedIn](https://linkedin.com/in/rociojdominguez)
