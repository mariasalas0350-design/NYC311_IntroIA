# NYC311_IntroIA

# Predicción del cierre de solicitudes NYC 311 en menos de 24 horas

Actividad del tema 05 (Intro IA/ML). Equipo: Maria Gabriela Salas Romo y Santiago Olivares Legaspi.

## 1. Objetivo, datos y target

**Objetivo.** Determinar qué modelo de clasificación predice mejor si una solicitud de NYC 311 se cerrará en menos de 24 horas, haciendo la predicción en el momento en que se registra la solicitud.

**Fuente de datos.** API de datos abiertos de NYC (Socrata), dataset *311 Service Requests* (`erm2-nwe9`): https://data.cityofnewyork.us/resource/erm2-nwe9.json. Se usan las solicitudes creadas en enero de 2025, con una muestra de ~10 % (`unique_key like '%0'`).

**Target `P_24h`.** Se conservan solo las solicitudes con `closed_date` y con duración (`closed_date − created_date`) mayor a 150 segundos. Quedan 33,908 solicitudes.
- `P_24h = 1`: la solicitud se cerró en menos de 24 horas (56.6 %).
- `P_24h = 0`: tardó 24 horas o más (43.4 %).

## 2. Dependencias y reproducción

Dependencias: ver `requirements.txt` (pandas, numpy, scikit-learn, matplotlib, requests, marimo).

```bash
pip install -r requirements.txt
python train.py
```

Los datos se descargan automáticamente de la API la primera vez y se guardan en una caché local (`src/data/`, ignorada por git). Las siguientes corridas usan la caché.

## 3. Validación temporal

**Variables disponibles al registrar la solicitud.** `complaint_type`, `borough`, `open_data_channel_type`, `location_type`, y la hora y el día de la semana de `created_date`. `closed_date` y la duración **no** se usan como variables de entrada, solo sirven para construir el target y para verificar que no haya fuga de información.

**Diseño.** Las solicitudes se ordenan por `created_date`. Los últimos 5 días de enero se reservan como prueba final. Con los días anteriores se construyen 3 cortes de entrenamiento y validación, con ventana expansiva y bloques de validación de 4 días.

**Verificación de etiquetas.** En la fecha de corte *T* solo se entrena con solicitudes (a) creadas al menos un día antes de *T* y (b) con `closed_date ≤ T`, es decir, cuya etiqueta ya se conocía en esa fecha. `src/train_test_split.py` lo comprueba con `assert` en cada corte.

| Corte | Entrenamiento (created_date) | Evaluación | N entrenamiento | N evaluación | % P_24h entren. | % P_24h eval. |
|---|---|---|---|---|---|---|
| corte_1 | 2025-01-01 a 2025-01-13 | 2025-01-15 a 2025-01-18 | 14,212 | 3,668 | 71.7 | 53.4 |
| corte_2 | 2025-01-01 a 2025-01-17 | 2025-01-19 a 2025-01-22 | 17,510 | 4,333 | 69.7 | 42.6 |
| corte_3 | 2025-01-01 a 2025-01-21 | 2025-01-23 a 2025-01-26 | 20,720 | 3,918 | 67.6 | 53.9 |
| **Prueba final** | 2025-01-01 a 2025-01-25 | 2025-01-27 a 2025-01-31 | 24,621 | 4,525 | 65.5 | 56.9 |

**Justificación del diseño.** Ordenamos las solicitudes por fecha de creación y construimos los cortes con bloques de días, en lugar de usar `TimeSeriesSplit`, porque la actividad pide reportar las fechas exactas de cada corte y verificar que las etiquetas se conocían en cada fecha. `TimeSeriesSplit` divide por número de filas y su parámetro `gap` también cuenta filas, no días.

Reservamos los últimos 5 días de enero para la prueba final. Antes de ellos construimos 3 cortes con bloques de validación de 4 días, colocados en orden cronológico justo antes de la prueba. Elegimos ventana expansiva porque solo contamos con un mes de datos, y descartar los días más antiguos dejaría muy poco entrenamiento, sobre todo en el primer corte. Los tamaños de bloque dan conjuntos de evaluación parejos, de entre 3,668 y 4,525 solicitudes.

Entre el entrenamiento y la validación dejamos un día de separación, porque la etiqueta de una solicitud creada justo antes del corte no se conoce hasta 24 horas después. Además, en la fecha de corte *T* solo entran al entrenamiento las solicitudes con `closed_date ≤ T`, es decir, aquellas cuya etiqueta ya se conocía. Un `assert` en `src/train_test_split.py` comprueba en cada corte que ninguna etiqueta de entrenamiento sea posterior a *T* y que el entrenamiento sea anterior a la evaluación.

Usamos un solo mes (enero de 2025) por el tiempo de cómputo que requieren los modelos más lentos, como KNN y SVM.

**Limitaciones.** 
- **El target solo incluye solicitudes ya cerradas.** Las que siguen abiertas no tienen `closed_date`, así que el modelo no las ve. Esto puede sesgar los resultados, porque las solicitudes más lentas están subrepresentadas.
- **Un solo mes, y de invierno.** Los resultados pueden no generalizar a otras estaciones, en las que cambia el tipo de quejas más frecuentes.
- **La proporción de la clase 1 es más alta en el entrenamiento que en la evaluación.** Probablemente se debe a la regla de verificación de etiquetas, las solicitudes lentas creadas antes del corte pero cerradas después no entran al entrenamiento, por lo que este queda con más solicitudes rápidas de las que habría en realidad. No lo comprobamos de forma explícita.
- **Las métricas varían entre cortes.** La proporción de la clase 1 en la evaluación cambia entre cortes, 42.6 % en el corte 2 frente a 53 a 57 % en los demás,  y el primer corte entrena con menos de dos semanas de historial, por lo que es esperable que su desempeño sea más inestable.
- **Solo se usan variables disponibles al registrar la solicitud**, sin información adicional como descripciones o ubicaciones detalladas, lo que limita el poder predictivo.

## 4. Modelos e hiperparámetros

Antes de comparar los modelos elegimos `f1_macro` como métrica principal y la dejamos definida en `src/config.py`. Aunque las clases no están demasiado desbalanceadas en el conjunto completo (56.6 % frente a 43.4 %), su proporción cambia entre los cortes. F1 macro promedia el F1 de las dos clases con el mismo peso. Esto evita que un modelo parezca bueno solo por acertar la clase mayoritaria. También reportamos accuracy, precision, recall y F1; las últimas tres métricas se calculan tomando `P_24h = 1` como clase positiva.

Probamos un modelo de referencia y cuatro clasificadores con rejillas pequeñas para limitar el tiempo de cómputo. Todas las configuraciones utilizan los mismos tres cortes temporales.

| Modelo | Hiperparámetros probados | Ventaja esperada | Limitación esperada |
|---|---|---|---|
| DummyClassifier (baseline) | `strategy=most_frequent` | Sirve como referencia mínima de comparación. | No aprende relaciones entre las variables y la clase. |
| Regresión logística | `C`: 0.1, 1, 10; `max_iter=1000` | Rápida y relativamente fácil de interpretar. | Su frontera de decisión es lineal en las variables transformadas. |
| Bosque aleatorio | `n_estimators`: 50, 100; `max_depth`: 10, 20 | Puede aprender relaciones no lineales e interacciones. | Puede necesitar más recursos y sobreajustarse. |
| SVM (SVC) | `C`: 0.1, 1; `kernel=rbf` | Puede separar clases con fronteras no lineales. | El entrenamiento puede ser lento con muchos datos. |
| KNN | `n_neighbors`: 3, 5, 9 | Clasifica a partir de solicitudes parecidas. | Es sensible a la escala y puede tardar al predecir. |

En total se probaron 13 configuraciones y se realizaron 39 entrenamientos de validación. En cada corte se crea una copia sin ajustar del `Pipeline`. El preprocesamiento incluye imputación numérica con `KNNImputer`, imputación categórica con `SimpleImputer`, escalado con `StandardScaler` y codificación con `OneHotEncoder`. De esta forma, los transformadores y el modelo se ajustan únicamente con las filas de entrenamiento del corte correspondiente. Se usa la semilla definida en `config.py` para los clasificadores que la admiten en esta implementación.

## 5. Resultados

### 5.1. Validación temporal

La selección se realizó con el promedio aritmético de F1 macro de los tres cortes, sin utilizar la prueba final para comparar configuraciones.

| Modelo | Hiperparámetros | Corte 1 | Corte 2 | Corte 3 | F1 macro promedio |
|---|---|---:|---:|---:|---:|
| **SVM** | C=1 | 0.8684 | 0.8477 | 0.8877 | **0.8680** |
| Regresión logística | C=10 | 0.8544 | 0.8443 | 0.8828 | 0.8605 |
| Regresión logística | C=1 | 0.8541 | 0.8417 | 0.8816 | 0.8591 |
| Regresión logística | C=0.1 | 0.8445 | 0.8313 | 0.8774 | 0.8511 |
| SVM | C=0.1 | 0.8376 | 0.8292 | 0.8771 | 0.8480 |
| Bosque aleatorio | max_depth=20, n_estimators=100 | 0.8460 | 0.8134 | 0.8627 | 0.8407 |
| Bosque aleatorio | max_depth=20, n_estimators=50 | 0.8476 | 0.8096 | 0.8630 | 0.8401 |
| KNN | n_neighbors=9 | 0.8304 | 0.8206 | 0.8615 | 0.8375 |
| KNN | n_neighbors=5 | 0.8195 | 0.8125 | 0.8454 | 0.8258 |
| Bosque aleatorio | max_depth=10, n_estimators=50 | 0.8320 | 0.7973 | 0.8199 | 0.8164 |
| KNN | n_neighbors=3 | 0.8091 | 0.8044 | 0.8301 | 0.8145 |
| Bosque aleatorio | max_depth=10, n_estimators=100 | 0.8186 | 0.7981 | 0.8219 | 0.8129 |
| Baseline | Clase mayoritaria | 0.3483 | 0.2988 | 0.3501 | 0.3324 |

La siguiente tabla muestra todas las métricas de validación, promediadas entre los tres cortes, para la mejor configuración de cada modelo según F1 macro.

| Modelo | Accuracy | Precision | Recall | F1 | F1 macro |
|---|---:|---:|---:|---:|---:|
| SVM | 0.8700 | 0.8978 | 0.8278 | 0.8613 | 0.8680 |
| Regresión logística | 0.8629 | 0.9011 | 0.8086 | 0.8520 | 0.8605 |
| Bosque aleatorio | 0.8422 | 0.8332 | 0.8473 | 0.8400 | 0.8407 |
| KNN | 0.8393 | 0.8381 | 0.8335 | 0.8357 | 0.8375 |
| Baseline | 0.4997 | 0.4997 | 1.0000 | 0.6648 | 0.3324 |

SVM con `C=1` obtuvo el mayor F1 macro promedio (0.8680), seguido de la regresión logística con `C=10` (0.8605). El baseline obtuvo 0.3324, ya que predijo siempre la clase 1, mayoritaria en los conjuntos de entrenamiento.

Estas son las métricas del modelo elegido en cada corte:

| Corte | Accuracy | Precision | Recall | F1 | F1 macro |
|---|---:|---:|---:|---:|---:|
| 1 | 0.8686 | 0.9029 | 0.8449 | 0.8730 | 0.8684 |
| 2 | 0.8535 | 0.8681 | 0.7736 | 0.8181 | 0.8477 |
| 3 | 0.8880 | 0.9222 | 0.8650 | 0.8927 | 0.8877 |

El segundo corte fue el de menor F1 macro para SVM con `C=1`. También fue el corte con menor proporción de solicitudes rápidas en validación (42.6 %). Esto puede estar relacionado con la variación del rendimiento, aunque no permite afirmar por sí solo que sea la causa.

Las cinco métricas de cada una de las 13 configuraciones en cada corte se encuentran en [`results/validation_results.csv`](results/validation_results.csv). Los promedios completos están en [`results/model_comparison.csv`](results/model_comparison.csv).

### 5.2. Prueba final

Una vez elegido SVM con `C=1` y kernel RBF, se entrenó nuevamente con las 24,621 solicitudes del entrenamiento final y se evaluó una sola vez sobre las 4,525 solicitudes del 27 al 31 de enero de 2025.

| Métrica | Resultado |
|---|---:|
| Accuracy | 0.8506 |
| Precision | 0.9036 |
| Recall | 0.8257 |
| F1 | 0.8629 |
| **F1 macro** | **0.8494** |

El F1 macro bajó aproximadamente 1.86 puntos porcentuales respecto al promedio de validación (86.80 % a 84.94 %). El resultado final fue cercano al de validación, aunque esto no garantiza el mismo desempeño en otros meses.

### 5.3. Matriz de confusión

Las filas representan las clases reales y las columnas las predichas.

| Clase real / predicción | 0: 24 horas o más | 1: menos de 24 horas |
|---|---:|---:|
| 0: 24 horas o más | 1,722 (VN) | 227 (FP) |
| 1: menos de 24 horas | 449 (FN) | 2,127 (VP) |

De las 4,525 solicitudes evaluadas, el modelo clasificó correctamente 3,849 y se equivocó en 676.

- **Falsos positivos (227):** el modelo predijo que la solicitud se resolvería antes de 24 horas, pero tardó 24 horas o más. Este error podría generar expectativas de atención que no se cumplen.
- **Falsos negativos (449):** el modelo predijo que la solicitud tardaría 24 horas o más, pero se resolvió antes. Este error podría hacer que se sobreestime el tiempo de atención.

Hubo más falsos negativos que falsos positivos. La precisión de 90.36 % indica que, de las solicitudes clasificadas como rápidas, la mayoría realmente se resolvió antes de 24 horas. El recall de 82.57 % indica qué proporción de las solicitudes realmente rápidas fue identificada por el modelo.

Los resultados finales se guardaron en [`results/final_results.csv`](results/final_results.csv) y la matriz en [`results/confusion_matrix.csv`](results/confusion_matrix.csv).

### 5.4. Conclusión

De las configuraciones que probamos, SVM con `C=1` fue la que mejor predijo si una solicitud de NYC 311 se resolvería antes de 24 horas, de acuerdo con la métrica elegida desde el principio. Obtuvo 86.80 % de F1 macro en validación y 84.94 % en la prueba final, con un accuracy de 85.06 %.

También nos pareció interesante que la regresión logística quedó a menos de un punto porcentual del SVM en validación. Podría ser una alternativa si se busca un modelo más sencillo, aunque no medimos los tiempos de ejecución de forma sistemática. Los resultados muestran que las variables disponibles al registrar una solicitud aportan información útil para esta tarea, pero el modelo no es perfecto. Al trabajar con un solo mes y solo con solicitudes cerradas, todavía falta comprobar cómo se comporta en otros periodos y con una población más representativa antes de usarlo en un escenario real.

## 6. Contribuciones

| Integrante | Contribución sustantiva | Commits |
|---|---|---|
| Maria Gabriela Salas Romo | Validación temporal, target y documentación de los cortes | ccf7512, fb6ed66, 512778d, 796e1b7 |
| Santiago Olivares Legaspi | Clasificadores, rejillas de hiperparámetros, evaluación temporal, métricas, selección del modelo, evaluación final y generación de resultados | `eb92f64`, `70c318e`, `6285212`, `24288d2` |
