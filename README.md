# Clasificación de Fraude con Tarjetas de Crédito

**Segundo Parcial – Análisis de Datos (UTN FRT)**  
**Integrantes:**
- Auchana, Matías Leonel
- Casanueva, Facundo

---

## Introducción y Objetivos

Este proyecto construye un modelo de clasificación que **decide**, para cada transacción con tarjeta de crédito, si es fraude o no. El problema tiene un desbalance extremo: solo el 0,17% de las transacciones son fraudulentas.

El enfoque prioriza:
1. **Detectar fraudes con criterio de negocio:** un fraude no detectado (falso negativo) cuesta el monto robado, mientras que una falsa alarma (falso positivo) cuesta una verificación. Por eso el umbral de decisión se elige maximizando **F2**, que pondera el recall cuatro veces más que la precision.
2. **Comparación justa y sin fuga de información:** todos los algoritmos y técnicas de balanceo se evalúan con el mismo pipeline y la misma validación cruzada estratificada; el balanceo y el escalado se ajustan solo sobre el entrenamiento de cada fold, y el conjunto de test se usa una única vez para confirmar el modelo elegido.
3. **Reproducibilidad y trazabilidad:** cada corrida, sus parámetros, métricas, figuras y los modelos finales quedan registrados en **MLflow**.

**Modelo final:** LightGBM con pesos de clase 60/40, la hora del día escalada con MinMax y umbral 0,616. En el test detecta **73 de 95 fraudes** con **3 falsas alarmas** en 56.651 compras legítimas (recall 0,768, precision 0,961).

---

## Dataset utilizado

Se utilizó el dataset público de Kaggle [`mlg-ulb/creditcardfraud`](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), publicado por el Machine Learning Group de la Universidad Libre de Bruselas (ULB): transacciones reales de titulares europeos durante dos días de septiembre de 2013.

| Característica | Valor |
| :--- | :--- |
| Transacciones | 284.807 (283.726 sin los 1.081 duplicados) |
| Fraudes | 492 (0,173%) |
| Variables | 30 predictores y la etiqueta `Class` |

| Variable | Descripción |
| :--- | :--- |
| `Time` | Segundos transcurridos desde la primera transacción del registro (no es la hora del reloj) |
| `Amount` | Monto de la transacción (el dataset no indica la moneda) |
| `V1` a `V28` | Componentes principales (PCA) de las variables originales, anonimizadas por confidencialidad |
| `Class` | 1 = fraude (clase positiva), 0 = transacción legítima |

> El archivo `creditcard.csv` (≈ 150 MB) **no se incluye en el repositorio** porque supera el límite de 100 MB de GitHub. Ver la [Guía de instalación](#guía-de-instalación-y-ejecución).

---

## Metodología y Decisiones de Modelado

### 1. Análisis Exploratorio de Datos (EDA)
- **Desbalance extremo:** un modelo que nunca alerta tiene 99,83% de *accuracy* y no detecta ningún fraude. Se descarta *accuracy* y se usan recall, precision, F1, F2, AUPRC, ROC-AUC y Brier.
- **Monto:** muy asimétrico; el fraude típico es de monto bajo (mediana menor que en las transacciones legítimas).
- **Tiempo:** el volumen de transacciones tiene un ciclo diario con un mínimo en las horas relativas 1 a 6. En ese valle la tasa de fraude llega a 1,7%, contra 0,1–0,2% durante el día.
- **Componentes PCA:** media 0 y sin correlación entre sí. Para el 80% de la varianza hacen falta 15 componentes; volver a aplicar PCA no aporta información (solo las rotaría).
- **Duplicados:** 1.081 filas idénticas en todas las columnas, incluidos 19 fraudes.

### 2. Preparación de los Datos
- **Eliminación de duplicados**, para que una misma transacción no quede a la vez en entrenamiento y validación.
- **Separación 80/20 estratificada** (semilla 42): train con 226.980 transacciones (378 fraudes) y test con 56.746 (95 fraudes).
- **Tiempo → hora del día:** `Time` es un contador que en producción siempre estaría fuera del rango visto, por lo que se reemplaza por la hora del día (`Time` módulo 24 h).
- **Escalado por variable**, ajustado dentro de cada fold:

| Variable | Escalador | Motivo |
| :--- | :--- | :--- |
| `Amount` | `RobustScaler` | Asimétrica y con montos extremos; usa mediana y rango intercuartílico |
| `hora` | `MinMaxScaler` | Acotada entre 0 y 24, sin outliers |
| `V1`–`V28` | Ninguno | Ya vienen centradas por el PCA |

### 3. Tratamiento de Outliers
- **Outliers de fraude: se conservan.** Son los fraudes más evidentes, forman un tipo de fraude propio y los fraudes ya son escasos (378 en el train).
- **Outliers de no fraude: se estudiaron aparte** con Tukey (sobre `Amount`) e **Isolation Forest** (sobre todas las variables). La mayoría se aleja de la masa normal en una dirección distinta a la del fraude, por lo que se conservan: son compras legítimas inusuales que el modelo debe aprender a no alertar. El 39% de las falsas alarmas del modelo final son outliers de este tipo, un grupo que representa solo el 1% de las transacciones legítimas.

### 4. Pipeline y Balanceo de Clases
Cada experimento es un `Pipeline` de *imbalanced-learn* con piezas intercambiables:

```
limpieza (opcional) → escalado → balanceo → modelo
```

- **Técnicas de balanceo:** RUS, ROS, SMOTE, Tomek Links y `class_weight`, cada una por separado y con una proporción objetivo **60/40** (no fraude/fraude).
- **El balanceo se aplica solo sobre la parte de entrenamiento de cada fold:** la validación siempre conserva la proporción real de fraude.

### 5. Validación y Elección del Umbral
- **Validación cruzada estratificada de 5 folds**, con los mismos folds para todos los modelos.
- **Umbral óptimo por modelo:** se elige el umbral que maximiza F2 con las predicciones fuera del fold, y cada modelo se compara en su propio umbral. Comparar todos en 0,5 favorecería artificialmente a los modelos balanceados.
- **Regla de empate:** una diferencia menor que el desvío de la validación cruzada se considera empate; los empates se resuelven por AUPRC, Brier, desvío y, por último, simplicidad.
- **Modelo que decide:** el umbral queda fijo dentro del modelo con `FixedThresholdClassifier`, de modo que `predict` devuelve directamente "fraude" o "no fraude".

### 6. Comparación de Algoritmos
Se compararon **9 algoritmos** (regresión logística, kNN, árbol de decisión, Random Forest, XGBoost, LightGBM, AdaBoost, Gradient Boosting y HistGradientBoosting) con las **6 opciones de balanceo**.

- **El balanceo no mejora la detección: solo mueve el umbral óptimo.** En HistGradientBoosting, el F2 empata entre 0,835 y 0,853 con cualquier técnica salvo RUS, mientras el umbral óptimo va de 0,03 a 0,98.
- **LightGBM por defecto era inestable** sin balanceo (F2 0,626): sus hojas con pocas transacciones generaban probabilidades extremas. Al regularizarlo (`min_child_samples`, `reg_lambda`, menor `learning_rate`) llegó a F2 0,828 sin balancear: el balanceo compensaba una mala configuración.
- **Gradient Boosting clásico** colapsa sin balanceo por inestabilidad numérica y tarda hasta 40 veces más que las versiones con histogramas. **AdaBoost** queda último y con probabilidades mal calibradas.
- **RUS** es la peor técnica en todos los algoritmos: descarta casi todas las transacciones legítimas.

### 7. Ajuste de Hiperparámetros
Se ajustaron los tres finalistas (XGBoost, LightGBM y Random Forest) con `RandomizedSearchCV`, optimizando AUPRC y tratando el **peso de clase como un hiperparámetro más** (sin peso, 60/40 o 50/50). Los tres empataron en F2; **ganó LightGBM** por mayor AUPRC y menor tiempo. La búsqueda eligió por sí sola `class_weight` 60/40.

| Hiperparámetro (LightGBM) | Valor |
| :--- | :--- |
| `n_estimators` | 800 |
| `learning_rate` | 0,084 |
| `num_leaves` | 63 |
| `min_child_samples` | 200 |
| `reg_lambda` | 0,15 |
| `subsample` / `subsample_freq` | 0,68 / 1 |
| `colsample_bytree` | 0,70 |
| `class_weight` | {0: 1, 1: 384,9} |

### 8. Experimentos Adicionales
| Experimento | Resultado |
| :--- | :--- |
| `Time` crudo vs. hora con MinMax vs. hora cíclica (seno y coseno) | Empate en F2; se adoptó la hora con MinMax (mayor AUPRC y precision, más simple y válida para datos futuros) → **versión 2** |
| Selección de variables (top 5, 10, 15, 20) e importancia | Con 15 variables el rendimiento empata; V14 domina y las demás componentes se sustituyen entre sí |
| PCA con 80% de la varianza vs. variables más importantes | Empate: ambos conjuntos comparten el núcleo de componentes que separan el fraude |
| Variables derivadas (hora cíclica, indicadores de monto 0 y 1,00, log del monto) | Empate en LightGBM y en regresión logística |
| Umbral más bajo para montos altos | No recupera ningún fraude adicional |
| Pesos por monto en el entrenamiento | Recupera 4 fraudes chicos, ninguno de monto alto |

### 9. Análisis de Negocio
- **Taxonomía de fraudes** (islas del t-SNE agrupadas con DBSCAN, cruzadas con monto y hora): fraude típico, fraude en horario de baja actividad, montos "techo" de 99,99, pruebas de tarjeta con montos de 0 y 1,00, fraude de monto alto y fraude "camuflado".
- **Por monto:** la mitad de los fraudes son de hasta 10 y valen menos del 1% del dinero; los de más de 500 son el 6% de los fraudes y el 46% del dinero defraudado.
- **Rentabilidad:** aunque la mayoría de los fraudes detectados son de monto bajo, el 85% del dinero recuperado proviene de fraudes de más de 100.

---

## Resultados Principales

| Modelo | Conjunto | AUPRC | Recall | Precision | F2 | Falsas alarmas |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Regresión logística (sin balanceo) | Validación cruzada | 0,762 | 0,835 | 0,652 | 0,790 | — |
| LightGBM v1 (`Time` crudo) | Validación cruzada | 0,852 | 0,836 | 0,920 | 0,851 | 28 |
| LightGBM v1 (`Time` crudo) | **Test** | 0,828 | 0,779 | 0,949 | 0,808 | 4 |
| **LightGBM v2 (modelo final)** | Validación cruzada | **0,854** | **0,836** | **0,937** | **0,854** | **22** |
| **LightGBM v2 (modelo final)** | **Test** | **0,825** | **0,768** | **0,961** | **0,800** | **3** |

En el test, el modelo final detecta el **72,7% del dinero defraudado** (10.734 de 14.766).

### Conclusiones Técnicas
- **El balanceo de clases no mejora la discriminación:** cambia la escala de las probabilidades y, con ella, el umbral óptimo. Con el umbral elegido por validación cruzada, modelos con y sin balanceo empatan.
- **El recall tiene un techo cercano a 0,84 que comparten todos los algoritmos.** Los fraudes no detectados tienen las componentes clave (V14, V12, V10, V17) cerca de cero, igual que una transacción legítima: el límite es la información disponible, no el algoritmo.
- **El dinero perdido se concentra en pocos fraudes caros:** el 64% del dinero no detectado proviene de 8 fraudes de más de 500, a los que todas las variantes del modelo asignan una probabilidad prácticamente nula.
- **Versión 2 sobre versión 1:** en validación cruzada dejan pasar exactamente los mismos 62 fraudes y el mismo dinero, pero la v2 tiene 22 falsas alarmas contra 28 y usa una variable de tiempo válida para datos futuros. La diferencia de un fraude en el test está dentro del margen de error de una muestra de 95 fraudes.
- **Recomendación operativa:** usar el modelo como primera capa de un sistema de prevención: verificación automática de las alertas de monto bajo y verificación obligatoria de toda compra de monto alto, donde se concentra el fraude que el modelo no puede detectar.
- **Limitaciones:** dos días de datos de un solo banco, 95 fraudes en el test (intervalos de confianza amplios) y variables anonimizadas sin historial de la tarjeta.

---

## Estructura del Repositorio

```
.
├── README.md
├── requirements.txt
├── .gitignore
└── clasificacion_fraude/
    ├── Parcial_Fraude.ipynb           # Notebook completo: EDA, pipeline, comparación, tuning, modelo final y análisis
    ├── mlflow.db                      # Base SQLite con corridas, métricas y el registro de modelos de MLflow
    ├── mlruns/                        # Artefactos de MLflow: figuras, tablas y modelos serializados
    ├── hacer_mlflow_portable.py       # Convierte las rutas de artefactos de mlflow.db en rutas relativas
    └── creditcard.csv                 # (no incluido) dataset de Kaggle, ver la guía de instalación
```

### Registro en MLflow
- **Experimento `2do Parcial Fraude`:** todas las corridas, identificadas por las etiquetas `etapa` (`eda`, `cv`, `tuning`, `diagnostico`, `final`) y `tipo` (`comparacion`, `tuneado`, `seleccion_variables`, etc.).
- **Modelo registrado `detector_fraude_lightgbm`:**
  - **Versión 1:** LightGBM con `Time` crudo (umbral 0,234).
  - **Versión 2:** LightGBM con la hora del día y MinMax (umbral 0,616). Tiene el alias **`campeon`**.

Para cargar el modelo final sin conocer su número de versión:

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
modelo = mlflow.sklearn.load_model("models:/detector_fraude_lightgbm@campeon")
modelo.predict(X_nuevas)   # 1 = fraude, 0 = no fraude
```

---

## Guía de Instalación y Ejecución

### 1. Clonar el repositorio y preparar el entorno
Se recomienda un entorno virtual con Python 3.10 o superior:

```bash
git clone <url-del-repositorio>
cd <nombre-del-repositorio>
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
```

### 2. Instalar las dependencias
```bash
pip install -r requirements.txt
```

### 3. Descargar el dataset
Descargar `creditcard.csv` desde [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) y copiarlo dentro de la carpeta `clasificacion_fraude/`.

### 4. Ejecutar el notebook
Abrir Jupyter Lab o VS Code **dentro de la carpeta `clasificacion_fraude/`** (las rutas a `mlflow.db` y al dataset son relativas) y ejecutar `Parcial_Fraude.ipynb` de arriba hacia abajo.

Los interruptores de la sección 1 del notebook evitan repetir los pasos más costosos:

| Interruptor | Por defecto | Qué controla |
| :--- | :--- | :--- |
| `EJECUTAR_COMPARACION` | `False` | Comparación completa de 9 algoritmos × 6 balanceos (varias horas); la tabla comparativa lee igual los resultados guardados |
| `EJECUTAR_TUNING` | `False` | Búsqueda de hiperparámetros (~70 min); con `False` se cargan los mejores parámetros encontrados |
| `EJECUTAR_SELECCION_TOPK` | `False` | Evaluación con las 5, 10, 15 y 20 variables más importantes |
| `REGISTRAR_MLFLOW` | `False` | Con `True` se crean corridas nuevas en `mlflow.db` |

### 5. Explorar los experimentos en la UI de MLflow
Desde la carpeta `clasificacion_fraude/`:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Luego, acceder desde el navegador a `http://localhost:5000`. En **Experiments** están las corridas y en **Models**, el modelo registrado con el alias `campeon`.
