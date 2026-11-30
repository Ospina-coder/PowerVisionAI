# PowerVision AI para NotebookLM y la sustentación

**Exposición de hasta 15 minutos.** Presenta PowerVision AI como un sistema que reconoce cinco clases de gestos y activa cuatro efectos sobre el video. MediaPipe aporta los modelos preentrenados de detección anatómica. El equipo entrenó Random Forest para clasificar gestos. OpenCV y NumPy dibujan los efectos de forma procedural.

## 1. Dataset · 3 minutos

Un participante, P01, realizó cinco sesiones separadas. La captura base produjo 1.000 imágenes. Después se añadieron 150 fotos con manos visibles en Hielo, Transformación y Neutral. MediaPipe detectó manos y rostro para extraer 187 variables por muestra. Los 139 descartes corresponden a fotos de Energía o Rayos sin detección de mano.

| Clase | Fotos originales | Válidas | Descartadas | Complementarias |
|---|---:|---:|---:|---:|
| Energía | 200 | 118 | 82 | 0 |
| Rayos | 200 | 143 | 57 | 0 |
| Hielo | 225 | 225 | 0 | 25 |
| Transformación | 225 | 225 | 0 | 25 |
| Neutral | 300 | 300 | 0 | 100 |
| **Total** | **1.150** | **1.011** | **139** | **150** |

La captura complementaria corrigió la separación perfecta por presencia de manos. En las muestras válidas finales hubo manos detectadas en el 100 % de Energía y Rayos, el 11,1 % de Hielo y Transformación y el 33,3 % de Neutral.

**Qué mostrar.** Usa una imagen de Rayos para explicar la relación mano–rostro y una de Neutral o Hielo con manos visibles para explicar la mitigación. [Rayos](../results/comparacion_rayos.jpg) · [Neutral](../results/comparacion_neutral.jpg) · [Hielo](../results/comparacion_hielo.jpg)

## 2. Modelo seleccionado · 3 minutos

El vector contiene dos variables globales de manos, 86 por cada una de las dos ranuras de mano y 13 de rostro. Incluye posición relativa a la muñeca, ángulos, extensión, distancias a las sienes y geometría de labios. Participante, sesión, etiqueta y ruta no son entradas del modelo.

Un árbol prueba reglas como `x[j] ≤ t` para reducir la impureza. **Gini = 1 − Σₖ pₖ²**. Con proporciones 0,6 y 0,4, Gini vale 0,48. El bosque ajusta árboles con remuestreo y subconjuntos de variables, y promedia sus probabilidades para elegir la clase.

Se escogió Random Forest por el tamaño del dataset, la representación tabular y la posibilidad de examinar las variables. Una CNN y una SVM se discutieron como alternativas de diseño. La comparación experimental se limitó a tres configuraciones del bosque.

**Qué mostrar.** La apertura, el ancho y la proporción de la boca son las tres variables más importantes por reducción de impureza. [Importancia de las características](../results/feature_importance.png)

## 3. Entrenamiento · 3 minutos

Se separaron sesiones completas para evitar distribuir imágenes de una misma tanda entre ajuste y prueba. En la auditoría no aparecieron rutas repetidas ni imágenes válidas idénticas entre sesiones.

| Conjunto | Sesiones | Energía | Rayos | Hielo | Transformación | Neutral | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| Entrenamiento inicial | S01–S03 | 79 | 91 | 135 | 135 | 180 | 620 |
| Validación | S04 | 2 | 14 | 45 | 45 | 60 | 166 |
| Entrenamiento definitivo | S01–S04 | 81 | 105 | 180 | 180 | 240 | 786 |
| Prueba final | S05 | 37 | 38 | 45 | 45 | 60 | 225 |

El modelo definitivo usa 200 árboles, Gini, ponderación de clases equilibrada, `max_features="sqrt"`, mínimo de dos muestras por hoja y cuatro para dividir. El ajuste definitivo tomó 0,469 s. [Distribución de clases](../results/class_distribution.png) · [Metadatos del modelo](../models/model_metadata.json)

## 4. Validación · 2 minutos

S04 se utilizó para comparar las configuraciones antes del ajuste definitivo.

| Configuración | Árboles | Profundidad máxima | F1 macro de validación |
|---|---:|---|---:|
| Base | 200 | Sin tope explícito | 96,11 % |
| Profundidad 12 | 200 | 12 | 96,11 % |
| 350 árboles | 350 | 18 | 96,11 % |

El desempate conservó la configuración base. S05 se reservó para la evaluación final. El F1 macro da el mismo peso a cada clase, una propiedad útil ante el desequilibrio, pero las dos muestras de Energía en S04 limitan la estabilidad de su resultado. [Comparación de hiperparámetros](../results/hyperparameter_comparison.png)

## 5. Resultados y demostración · 4 minutos

| Indicador en S05 | Valor |
|---|---:|
| Fotos originales → válidas | 230 → 225 |
| Cobertura del preprocesamiento | 97,83 % |
| Aciertos del clasificador | 208/225 |
| Accuracy | 92,44 % |
| Accuracy balanceada | 93,22 % |
| F1 macro | 93,07 % |
| F1 ponderado | 92,46 % |

Transformación obtuvo el menor F1 (87,23 %). Hielo obtuvo el menor recall (86,67 %). El error más frecuente fue **Neutral → Transformación**, con 5 casos. En Hielo, Transformación y Neutral hubo 14/30 aciertos con manos detectadas y 119/120 sin ellas. La diferencia es un indicio de sensibilidad al patrón de captura y a la presencia de manos. [Matriz de confusión](../results/confusion_matrix.png) · [Métricas por clase](../results/classification_metrics.png) · [Ejemplos reales de acierto y error](../results/prediction_examples.jpg)

Para la demostración, muestra Energía, Rayos, Hielo y Transformación. Explica que los umbrales de confianza y la duración se aplican solo en video para estabilizar la activación. Rayos exige 0,70 durante 0,30 s, mientras que Transformación exige 0,85 durante 2,00 s. Las métricas de la tabla corresponden a la clasificación sobre fotos válidas de S05. Todos los resultados pertenecen a una persona. La evidencia disponible y los clips pendientes están en el [índice](indice_evidencias.md).
