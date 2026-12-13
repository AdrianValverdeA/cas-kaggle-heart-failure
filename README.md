# Cas Kaggle APC 2026: predicción de enfermedad cardíaca

**Autores: Adrián Valverde (1707952) y Izan Caballer (1710282)**

**Pregunta:** con los datos de una visita cardiológica rutinaria (edad, sexo, tipo de dolor torácico, presión arterial, colesterol, glucosa, ECG y prueba de esfuerzo), **¿podemos predecir si un paciente tiene una enfermedad cardíaca?**

* **Base de datos:** [Heart Failure Prediction Dataset (fedesoriano, Kaggle)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction). Tiene 918 pacientes y 11 atributos, y combina cinco bases de datos clásicas de UCI (Cleveland, Hungría, Suiza, Long Beach VA y Statlog).
* **Tarea:** clasificación binaria. El target es `HeartDisease` (55% positivos).
* **Asignatura:** Aprenentatge Computacional, UAB, curso 2026–27.

## Resultados principales

| | ROC-AUC | Sensibilidad | Especificidad | Accuracy |
|---|---|---|---|---|
| Baseline Dummy (clase mayoritaria), CV | 0,500 | 1,000 | 0,000 | 0,553 |
| Baseline regla `ST_Slope ≠ Up`, test | 0,758 | 0,784 | 0,732 | 0,761 |
| **Modelo final (CV out-of-fold, train)** | **0,926** | **0,901** | **0,811** | **0,861** |
| **Modelo final (TEST, evaluado una sola vez)** | **0,931** [0,89–0,97] | **0,941** [0,89–0,98] | **0,817** [0,73–0,90] | **0,886** |

*Entre corchetes, el intervalo de confianza bootstrap del 95% sobre el test.*

* **Modelo final:** **regresión logística** con regularización elastic-net (`C = 1`, `l1_ratio = 0.5`) y **umbral de decisión 0,441**.
* **Criterio de selección (fijado antes de mirar el test):** comparamos cinco modelos (regresión logística, KNN, SVM-RBF, Random Forest y HistGradientBoosting) con una **validación cruzada anidada** (5×3 folds externos y 5 internos). Las diferencias eran menores que el ruido (AUC 0,923–0,931, σ ≈ 0,027), así que aplicamos la **regla de un error estándar**: de los modelos equivalentes al mejor, nos quedamos con el más simple e interpretable. El umbral se eligió con predicciones *out-of-fold* de train para tener una sensibilidad ≥ 0,90 (en cribado, un falso negativo es más grave que un falso positivo).
* **En test**, el modelo detecta 96 de los 102 enfermos (6 FN) y genera 15 FP de 82 sanos.
* **Hallazgo clave:** los `Cholesterol = 0` (17,6%) son **valores perdidos informativos**: el 90% de esos pacientes están enfermos, porque provienen de un hospital que no medía el colesterol. Los tratamos como NaN, con imputación y un indicador dentro del Pipeline. El modelo los aprovecha, pero eso provoca **muchos falsos positivos en ese subgrupo** (especificidad 0,29). Esta es la principal limitación del modelo, junto con una **sensibilidad menor en mujeres** (0,83 frente a 0,95), que están infrarrepresentadas.

<p align="center">
  <img src="figures/02_model_comparison.png" width="900"><br>
  <img src="figures/03_roc_pr.png" width="800">
</p>

## Estructura del repositorio

```
cas-kaggle-heart-failure/
├── data/
│   └── heart.csv                  # Datos originales de Kaggle (36 KB, licencia ODbL)
├── notebooks/
│   ├── 01_exploration.ipynb       # Datos, atributos, valores perdidos, target, correlaciones, grupos
│   ├── 02_models.ipynb            # Métrica, baselines, 5 modelos, CV anidada, hiperparámetros, umbral
│   └── 03_results.ipynb           # Evaluación única en test, ROC/PR, calibración, errores, grupos
├── src/
│   ├── preprocessing.py           # Carga, partición train/test y Pipeline de preprocesado
│   └── evaluation.py              # Métricas (globales y por subgrupo)
├── figures/                       # Todas las figuras, generadas por los notebooks
├── results/                       # Tablas de la CV anidada y los mejores hiperparámetros
├── requirements.txt
└── README.md
```

## Cómo ejecutarlo

```bash
git clone https://github.com/AdrianValverdeA/cas-kaggle-heart-failure.git
cd cas-kaggle-heart-failure
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# Ejecuta los tres notebooks en orden (unos 7 minutos; el 02 entrena el modelo que usa el 03)
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 \
    01_exploration.ipynb 02_models.ipynb 03_results.ipynb
```

También se pueden abrir con `jupyter notebook` y ejecutarlos uno tras otro. Los datos ya están en `data/`. Si se quieren descargar de nuevo: <https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction>.

**Reproducibilidad:** la semilla `SEED = 42` (en `src/preprocessing.py`) fija la partición train/test, todos los folds de CV, los modelos con aleatoriedad, el bootstrap y la importancia por permutación.

## Decisiones metodológicas (resumen)

1. **Partición antes de todo:** train/test estratificado 80/20 (734/184). La exploración de datos y todas las decisiones se toman solo con train.
2. **Sin *data leakage*:** la conversión de ceros en NaN, la imputación por la mediana, el indicador de valor perdido, el escalado y el one-hot están dentro de un `Pipeline` de scikit-learn, de modo que se ajustan dentro de cada fold solo con datos de entrenamiento.
3. **Métrica:** ROC-AUC para comparar modelos (no depende del umbral y no le afecta el desequilibrio leve). Sensibilidad ≥ 0,90 para fijar el umbral.
4. **Comparación honesta:** con CV anidada, porque el `best_score_` de un `GridSearchCV` es optimista.
5. **El test se usa una única vez**, con el modelo, los hiperparámetros y el umbral ya decididos.

## Declaración de uso de IA

En este trabajo se ha utilizado **Claude (Anthropic)** como asistente para estructurar el repositorio, revisar el código de los Pipelines y la validación cruzada, y redactar y corregir los textos explicativos de los notebooks. Todas las decisiones metodológicas y los resultados se han revisado y se pueden reproducir ejecutando los notebooks.
