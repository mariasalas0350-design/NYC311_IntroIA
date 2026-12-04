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
<!-- Persona B -->

## 5. Resultados
<!-- Persona B: métricas por corte, resultado final, matriz de confusión y conclusión -->

## 6. Contribuciones

| Integrante | Contribución sustantiva | Commits |
|---|---|---|
| Maria Gabriela Salas Romo | Validación temporal, target y documentación de los cortes | ccf7512, fb6ed66, 512778d, 796e1b7 |
| Santiago Olivares Legaspi | --- | <hashes> |