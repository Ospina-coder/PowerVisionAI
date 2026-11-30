# Índice de evidencias de PowerVision AI

Se revisaron las 12 imágenes académicas existentes en `results/`. La resolución se expresa en píxeles. Las comparativas muestran un original y su versión con landmarks, y los ejemplos de predicción muestran resultados de S05.

| Archivo y ruta | Resolución | Qué representa y dónde usarlo |
|---|---:|---|
| [results/class_distribution.png](../results/class_distribution.png) | 2208 × 1224 | Conteos válidos por clase y conjunto. **Dataset o entrenamiento**, para explicar la separación por sesiones y el desequilibrio. |
| [results/classification_metrics.png](../results/classification_metrics.png) | 2208 × 1224 | Precisión, recall y F1 por clase en S05. **Resultados**, para comparar Transformación con Hielo. |
| [results/comparacion_energia.jpg](../results/comparacion_energia.jpg) | 1280 × 522 | Foto base de Energía y sus landmarks. **Dataset**, para señalar el índice y la geometría normalizada de mano. |
| [results/comparacion_rayos.jpg](../results/comparacion_rayos.jpg) | 1280 × 522 | Foto base de Rayos y sus landmarks. **Dataset**, para explicar la relación entre dedos y sien. |
| [results/comparacion_hielo.jpg](../results/comparacion_hielo.jpg) | 1280 × 522 | Foto complementaria de Hielo con manos detectadas. **Dataset**, para explicar labios y mitigación del atajo. |
| [results/comparacion_transformacion.jpg](../results/comparacion_transformacion.jpg) | 1280 × 522 | Foto complementaria de Transformación con landmarks faciales y de manos. **Dataset**, para relacionar la apertura de boca con los puntos detectados. |
| [results/comparacion_neutral.jpg](../results/comparacion_neutral.jpg) | 1280 × 522 | Foto complementaria de Neutral con manos detectadas. **Dataset**, para mostrar que tener manos visibles también ocurre sin gesto de poder. |
| [results/confusion_matrix.png](../results/confusion_matrix.png) | 1824 × 1416 | Conteos por clase real y predicha en S05. **Resultados**, para explicar los 208 aciertos y los cinco casos Neutral → Transformación. |
| [results/confusion_matrix_normalized.png](../results/confusion_matrix_normalized.png) | 1824 × 1416 | Matriz normalizada por clase real. **Resultados**, para comparar clases con distinto soporte. |
| [results/feature_importance.png](../results/feature_importance.png) | 2160 × 1440 | Primeras 15 variables por reducción de impureza. **Modelo**, para explicar qué geometría usa el bosque. |
| [results/hyperparameter_comparison.png](../results/hyperparameter_comparison.png) | 2208 × 1224 | F1 macro de las tres configuraciones en entrenamiento inicial y S04. **Validación**, para explicar el empate y la elección del modelo base. |
| [results/prediction_examples.jpg](../results/prediction_examples.jpg) | 3120 × 1776 | Ocho ejemplos de S05, con cuatro aciertos y cuatro errores, etiqueta y probabilidad estimada. **Resultados**, para mostrar cómo se manifiestan los errores reales. |

Los valores exactos están en [training_report.json](../results/training_report.json), [classification_report.csv](../results/classification_report.csv) y [test_predictions.csv](../results/test_predictions.csv).

## Capturas manuales pendientes para la demostración

La carpeta de resultados contiene evidencias de landmarks y evaluación. Falta registrar los efectos aprobados en video o con capturas fijas. Los nombres de la última columna son propuestas para guardarlos localmente cuando se graben.

| Poder | Qué conviene documentar | Ruta propuesta |
|---|---|---|
| Energía | Índice y esfera azul visibles. Mantener al menos 5 s para mostrar el cambio a violeta y la onda. | `results/demo/energia.mp4` |
| Rayos | Gesto de dos dedos, dos haces desde los ojos y un giro leve del rostro. | `results/demo/rayos.mp4` |
| Hielo | Niebla que sale de los labios, cristales y transición a tormenta glacial tras 5 s. | `results/demo/hielo.mp4` |
| Transformación | Ojos blancos, un parpadeo, descargas y aumento del aura tras 5 s. | `results/demo/transformacion.mp4` |

Para la sustentación, registra un cuadro con **D** encendido que muestre el poder activo y usa **L** y **D** apagados para la toma limpia. Una transición a Neutral puede cerrar la secuencia. Las comparativas, los ejemplos de predicción y las nuevas capturas contienen imágenes personales. Mantén las copias de trabajo en local y usa en la presentación únicamente el material autorizado.
