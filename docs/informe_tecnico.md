# Informe técnico de PowerVision AI

Proyecto de la asignatura **Visión por Computador e Inteligencia Artificial**.  
Auditoría del **29 de noviembre de 2026**.

## 1. Nombre y descripción del proyecto

PowerVision AI es una aplicación de escritorio que reconoce gestos de manos y rostro frente a una cámara y los vincula con cuatro efectos visuales sobre el video. Reconoce cinco clases, incluida una clase neutral. La aplicación presenta la predicción instantánea, el resultado estabilizado y el poder activo.

## 2. Planteamiento del problema

Un mismo gesto cambia de apariencia con la postura, la distancia, la iluminación y la oclusión. Además, una predicción aislada puede cambiar entre fotogramas aunque la persona sostenga el gesto. El problema consiste en obtener una representación geométrica compacta, clasificar el gesto y confirmar su persistencia antes de dibujar un efecto anclado al cuerpo.

## 3. Justificación

Los puntos anatómicos permiten estudiar relaciones entre dedos, labios y rostro con un dataset pequeño y una cámara convencional. La detección anatómica, la clasificación supervisada y el renderizado se pueden evaluar por separado. Esto permite explicar los errores con ejemplos concretos y ejecutar la demostración en CPU.

## 4. Objetivo general

Desarrollar y evaluar un sistema de reconocimiento de gestos que vincule cuatro efectos procedurales con gestos detectados en video en tiempo real.

## 5. Objetivos específicos

- Construir un dataset etiquetado por clase y sesión.
- Extraer y normalizar características geométricas de manos y rostro.
- Entrenar y evaluar un clasificador multiclase con sesiones completas separadas.
- Estabilizar las predicciones en el tiempo e integrar cuatro efectos anclados a los landmarks.
- Documentar el rendimiento, los errores y las limitaciones con archivos verificables.

## 6. Alcance del proyecto

La entrega se ejecuta en Windows con una cámara principal, hasta dos manos, un rostro y un poder activo a la vez. El experimento incluye cinco sesiones del participante P01. La evaluación académica cubre clasificación sobre imágenes válidas de una sesión de prueba. La cámara también se usó para la comprobación visual de los efectos, pero esa revisión no constituye una evaluación cuantitativa del sistema completo.

## 7. Tecnologías utilizadas

| Tecnología | Versión verificada | Función |
|---|---|---|
| Python | 3.10.10, 64 bits | Ejecución e integración en Windows |
| OpenCV contrib | 5.1.0.95 | Captura, interfaz, decodificación, geometría y composición |
| MediaPipe Tasks | 1.2.3 | Detección anatómica con Hand Landmarker y Face Landmarker |
| NumPy | 2.2.6 | Vectores, normalización, máscaras y composición |
| pandas | 2.3.3 | Lectura, partición y exportación de tablas |
| scikit-learn | 1.7.2 | Random Forest y métricas multiclase |
| joblib | 1.6.0 | Persistencia y carga del bosque entrenado |
| Matplotlib | 3.10.9 | Gráficas y evidencias de evaluación |

Las siete dependencias directas están fijadas en [requirements.txt](../requirements.txt). SciPy 1.15.3 está instalado como dependencia transitiva de scikit-learn. El paquete `opencv-contrib-python` es el único proveedor de `cv2` en el entorno auditado.

## 8. Arquitectura general del sistema

```text
Captura → fotos y metadata.csv → MediaPipe IMAGE → 187 variables → features.csv
features.csv → separación por sesiones → ajuste y validación → bosque guardado → prueba S05
Cámara → MediaPipe VIDEO → mismo extractor → Random Forest → estabilización → efecto procedural
```

Los puntos detectados se reutilizan para extraer las variables y dibujar los efectos. El modelo aprende de la etiqueta de clase. El nombre, la ruta, el participante y la sesión quedan como metadatos para seguimiento y evaluación. El flujo se implementa en el [capturador](../src/dataset_collector.py), el [extractor](../src/feature_extractor.py), el [preprocesador](../src/preprocess_dataset.py), el [entrenamiento](../src/train_model.py) y la [aplicación en tiempo real](../src/realtime_recognition.py).

## 9. Construcción del dataset original

La captura base reunió **1.000 JPG**, con 40 fotos por clase y sesión. La captura complementaria añadió **150 JPG** y dejó **1.150 originales**. En la auditoría, cada fotografía correspondió a una ruta única de `dataset/raw/metadata.csv`. El registro conserva nombre, ruta relativa, clase, participante, sesión y fecha de captura.

## 10. Descripción de las cinco clases

| Clase | Gesto observable | Originales finales | Válidas | Descartadas |
|---|---|---:|---:|---:|
| Energía | Índice extendido con los otros dedos flexionados | 200 | 118 | 82 |
| Rayos | Índice y medio cerca de una sien | 200 | 143 | 57 |
| Hielo | Labios fruncidos como al soplar | 225 | 225 | 0 |
| Transformación | Boca abierta | 225 | 225 | 0 |
| Neutral | Postura sin gesto de poder, con o sin manos visibles | 300 | 300 | 0 |
| **Total** | | **1.150** | **1.011** | **139** |

## 11. Metodología de captura y sesiones

P01 realizó cinco tandas, de S01 a S05. El capturador trabajó con la imagen en espejo y solicitó 640 × 480. Tras la selección por teclado y una cuenta regresiva de tres segundos, intentó capturar cada 0,5 segundos hasta alcanzar la cuota de la clase y sesión. Las fotografías guardaron el cuadro sin textos, indicadores ni efectos. La separación por tandas permitió obtener variaciones de postura, ángulo, distancia e iluminación. El registro identifica la sesión, aunque no mide esas condiciones por fotografía.

## 12. Problemas de calidad de las imágenes

La cámara produjo algunas fotografías desenfocadas. El preprocesador mantuvo las imágenes borrosas si obtenía los landmarks requeridos. En el reporte final se registró rostro en las 1.150 fotos y manos en 411. Los 139 descartes se debieron a falta de detección de mano en Energía o Rayos. El reporte no registra fotos ilegibles, rutas faltantes ni duplicadas.

## 13. Preprocesamiento mediante MediaPipe

MediaPipe Tasks aplicó los modelos preentrenados `hand_landmarker.task` y `face_landmarker.task` en modo `IMAGE`. OpenCV decodificó los JPG y el extractor convirtió BGR a RGB sin volver a invertir las fotos. Como control de calidad, Energía exigió mano, Rayos exigió mano y rostro, y Hielo y Transformación exigieron rostro. Neutral admitió la ausencia de detecciones. La regla por etiqueta se aplica en el preprocesador. El extractor de inferencia recibe la imagen y sus detecciones.

Fuentes de resultados y de la API. [Reporte de preprocesamiento](../results/preprocessing_report.json) · [Registro de descartes](../results/rejected_images.csv) · [Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) · [Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker)

## 14. Landmarks faciales y manuales

Un landmark es una coordenada asociada a una referencia anatómica. Hand Landmarker entrega 21 puntos por mano, entre ellos la muñeca (0), la punta del índice (8) y la del medio (12). Face Landmarker entrega una malla facial de 478 puntos en el modelo empleado. El proyecto usa, entre otros, los labios internos (13 y 14), las comisuras (61 y 291), las referencias laterales del rostro (127 y 356) y las conexiones de párpados y óvalo facial.

## 15. Extracción y normalización de características

El extractor multiplica las coordenadas normalizadas `x` y `z` de la mano por el ancho de la imagen, e `y` por el alto. Centra la geometría de cada mano en su muñeca y la divide por la media de la distancia de la muñeca a la base del dedo medio y la distancia entre las bases del índice y el meñique. Ordena hasta dos manos de izquierda a derecha por posición de la muñeca en la imagen. Una mano ocupa la primera ranura. Las distancias faciales y mano–sien se normalizan por la distancia entre las referencias laterales del rostro. Para mano–sien se usan `x` e `y`, porque las profundidades de mano y rostro no comparten el mismo origen.

La apertura de la boca se proyecta sobre el eje frente–mentón. Se controlan los divisores cercanos a cero y se exige un vector finito. Cuando faltan landmarks, se completan con ceros los grupos correspondientes y se conservan sus indicadores de presencia.

## 16. Las 187 variables extraídas

| Grupo real del extractor | Variables | Cálculo |
|---|---:|---|
| Información global de manos | 2 | Presencia y cantidad de manos |
| Presencia individual | 2 | Un indicador por ranura |
| Coordenadas de mano | 120 | 20 puntos distintos de la muñeca × 3 ejes × 2 ranuras |
| Geometría por dedo | 40 | Dos ángulos articulares internos, índice de extensión y distancia punta–muñeca × 5 dedos × 2 ranuras |
| Separación entre índice y medio | 2 | Distancia normalizada entre puntas × 2 ranuras |
| Proximidad de dedos a sienes | 8 | Índice y medio × 2 sienes × 2 ranuras |
| Presencia de rostro | 1 | Un indicador |
| Geometría de boca, labios y rostro | 12 | Apertura vertical, ancho, razón apertura/ancho, grosores superior e inferior, razón altura/ancho, apertura lateral media, asimetría lateral, altura y asimetría de comisuras, dos distancias sien–centro de boca |
| **Total** | **187** | **2 + 86 × 2 + 13** |

El índice de extensión divide la distancia directa entre la base y la punta del dedo por la longitud de su cadena de segmentos. La posición de cámara y los identificadores de captura quedan fuera del vector. El orden exacto se conserva en [model_metadata.json](../models/model_metadata.json).

## 17. Aprendizaje de atajos por presencia de manos

Con la captura base, las muestras válidas de Energía y Rayos tenían manos detectadas, mientras las otras tres clases carecían de ellas. El filtro de calidad reforzaba esa diferencia. El bosque podía separar los dos grupos a partir de la presencia de manos antes de aprender relaciones más específicas, como la cercanía de dos dedos a la sien.

## 18. Captura complementaria y mitigación

Se añadieron imágenes con manos detectadas de Hielo, Transformación y Neutral. Todas las complementarias aparecen entre las muestras válidas. La captura base aportó 861 muestras válidas y la complementaria elevó la cifra a 1.011.

| Clase | Complementarias por sesión | Total añadido | Manos detectadas en válidas finales |
|---|---:|---:|---:|
| Energía | 0 | 0 | 118/118 |
| Rayos | 0 | 0 | 143/143 |
| Hielo | 5 | 25 | 25/225 |
| Transformación | 5 | 25 | 25/225 |
| Neutral | 20 | 100 | 100/300 |

Las nuevas imágenes rompen la separación perfecta por presencia. Las proporciones siguen siendo desiguales y permiten que la señal continúe asociada a la clase.

## 19. Selección de Random Forest

Random Forest se eligió por su adecuación a un conjunto pequeño de variables tabulares, su capacidad de combinar umbrales no lineales y la facilidad de extraer importancias para la sustentación. Una CNN de extremo a extremo trabajaría con píxeles y plantearía un problema de datos y ajuste distinto. Una SVM podría funcionar con este vector, pero requeriría decidir escalado y kernel, y añadir calibración si se quisieran probabilidades comparables. Un árbol único sirve como explicación sencilla, aunque puede ser más sensible a cambios en los datos. Estas son razones de diseño. La comparación empírica del proyecto se limitó a tres configuraciones de Random Forest.

## 20. Fundamento matemático de los árboles de decisión

Cada nodo interno prueba una regla del tipo `x[j] ≤ t`. Entre las divisiones consideradas se elige la que más reduce la impureza ponderada. El proceso se repite hasta que ya no procede dividir según la configuración del árbol. Una hoja contiene la distribución de clases de las muestras que llegaron a ella. Cuando existen pesos de clase, esa distribución tiene en cuenta el peso de las muestras. [Árboles de decisión en scikit-learn](https://scikit-learn.org/1.7/modules/tree.html)

## 21. Índice de impureza Gini

Para (K) clases con proporciones (p_k) en un nodo, la impureza se escribe **Gini = 1 − Σₖ pₖ²**. La ganancia de una división es **Gini(padre) − [wᵢ·Gini(izquierdo) + w_d·Gini(derecho)]**, donde los pesos son las fracciones de muestras o de peso que llegan a cada hijo.

Ejemplo con 6 muestras de A y 4 de B. El padre tiene Gini (1−0,6²−0,4²=0,48). Si la división produce un hijo puro de 4 A y otro de 2 A y 4 B, la impureza ponderada es (0,4·0+0,6·(4/9)≈0,267). La reducción es aproximadamente 0,213.

## 22. Funcionamiento de Random Forest

El bosque ajusta árboles a muestras bootstrap, tomadas con reemplazo. En cada nodo se consideran subconjuntos aleatorios de variables, lo que reduce la similitud entre árboles. Para una muestra (x), cada árbol devuelve la proporción de clases de su hoja. El bosque calcula **p̂(k | x) = (1/T)·Σₜ p̂ₜ(k | x)** y predice la clase con el mayor promedio. Ese valor se muestra como confianza operativa. El proyecto no evaluó la calibración probabilística. [Bosques aleatorios en scikit-learn](https://scikit-learn.org/1.7/modules/ensemble.html#random-forests)

## 23. Hiperparámetros seleccionados

| Parámetro | Valor | Función |
|---|---|---|
| `n_estimators` | 200 | Número de árboles |
| `max_depth` | `None` | Sin tope explícito de profundidad |
| `min_samples_split` | 4 | Mínimo de muestras para intentar dividir un nodo |
| `min_samples_leaf` | 2 | Mínimo de muestras en cada hoja |
| `max_features` | `sqrt` | Tamaño del subconjunto de variables considerado por división |
| `criterion` | `gini` | Criterio de impureza |
| `class_weight` | `balanced` | Ponderación inversa a la frecuencia de las clases del conjunto de ajuste |
| `bootstrap` | `True` | Muestreo con reemplazo |
| `random_state` | 42 | Semilla del experimento |
| `n_jobs` | `-1` durante el ajuste | Utiliza los núcleos disponibles. La ejecución en video usa un trabajador para predecir una fila. |

## 24. Separación por sesiones y prevención de fuga de datos

Las fotografías consecutivas pueden ser muy parecidas. Se asignaron sesiones completas a cada conjunto. S05 quedó separada durante la selección. La auditoría cruzó los índices por ruta y verificó por huella SHA-256 que no hubiera copias exactas de imágenes válidas entre sesiones. Esta separación reduce la dependencia por captura. Todas las sesiones corresponden a P01.

| Sesión | Energía | Rayos | Hielo | Transformación | Neutral | Total válido | Uso inicial |
|---|---:|---:|---:|---:|---:|---:|---|
| S01 | 40 | 32 | 45 | 45 | 60 | 222 | Entrenamiento |
| S02 | 7 | 22 | 45 | 45 | 60 | 179 | Entrenamiento |
| S03 | 32 | 37 | 45 | 45 | 60 | 219 | Entrenamiento |
| S04 | 2 | 14 | 45 | 45 | 60 | 166 | Validación |
| S05 | 37 | 38 | 45 | 45 | 60 | 225 | Prueba final |

## 25. Entrenamiento y selección

Se probaron tres configuraciones sobre 620 muestras de S01–S03. S04 aportó 166 muestras para elegir por F1 macro. Hubo un empate en F1 macro de validación y la regla definida conservó la primera configuración. Luego se ajustó esa configuración con las 786 muestras de S01–S04 y se evaluó en S05.

| Candidato | Árboles | Profundidad máxima | F1 macro, entrenamiento | F1 macro, S04 |
|---|---:|---|---:|---:|
| Base | 200 | Sin tope explícito | 99,22 % | 96,11 % |
| Profundidad 12 | 200 | 12 | 99,22 % | 96,11 % |
| 350 árboles | 350 | 18 | 99,22 % | 96,11 % |

## 26. Métricas y fórmulas

En una clase frente al resto, VP son verdaderos positivos, FP falsos positivos y FN falsos negativos. El soporte (n_k) es la cantidad real de muestras de la clase.

| Métrica | Fórmula |
|---|---|
| Accuracy | Aciertos / muestras evaluadas |
| Precisión | VP / (VP + FP) |
| Recall | VP / (VP + FN) |
| F1 por clase | 2 × precisión × recall / (precisión + recall) |
| F1 macro | Σₖ F1ₖ / K |
| F1 ponderado | Σₖ nₖ·F1ₖ / Σₖ nₖ |
| Accuracy balanceada | Σₖ recallₖ / K |
| Cobertura de preprocesamiento | Fotos con fila de características válida / fotos originales |

La cobertura usa todas las fotos de la sesión como denominador. Las métricas del clasificador se calculan sobre las filas válidas. El umbral operativo de video se aplica a las probabilidades durante la ejecución y tiene una finalidad distinta.

## 27. Resultados reales del entrenamiento

El modelo definitivo se ajustó en 0,469 s. La predicción promedió 0,338 ms por muestra en lote, con la extracción de landmarks fuera del tiempo reportado. En S05, **208 de 225** predicciones fueron correctas. La cobertura fue **225 de 230** fotos, con 5 descartes.

| Indicador | S05 |
|---|---:|
| Accuracy del clasificador | 92,44 % |
| Accuracy balanceada | 93,22 % |
| F1 macro | 93,07 % |
| F1 ponderado | 92,46 % |
| Cobertura del preprocesamiento | 97,83 % |

| Clase | Precisión | Recall | F1 | Soporte |
|---|---:|---:|---:|---:|
| Energía | 100,00 % | 100,00 % | 100,00 % | 37 |
| Rayos | 92,68 % | 100,00 % | 96,20 % | 38 |
| Hielo | 100,00 % | 86,67 % | 92,86 % | 45 |
| Transformación | 83,67 % | 91,11 % | 87,23 % | 45 |
| Neutral | 89,83 % | 88,33 % | 89,08 % | 60 |

Fuentes del experimento. [Reporte de entrenamiento](../results/training_report.json) · [Métricas por clase](../results/classification_report.csv) · [Predicciones de S05](../results/test_predictions.csv)

## 28. Matriz de confusión

Las filas indican las clases reales y las columnas, las predichas. La diagonal suma 208 aciertos. Las 17 observaciones fuera de la diagonal corresponden a errores del clasificador.

| Real ↓ / Predicha → | Energía | Rayos | Hielo | Transformación | Neutral |
|---|---:|---:|---:|---:|---:|
| Energía | 37 | 0 | 0 | 0 | 0 |
| Rayos | 0 | 38 | 0 | 0 | 0 |
| Hielo | 0 | 0 | 39 | 3 | 3 |
| Transformación | 0 | 1 | 0 | 41 | 3 |
| Neutral | 0 | 2 | 0 | 5 | 53 |

Evidencias. [Matriz de conteos](../results/confusion_matrix.png) · [Matriz normalizada por clase real](../results/confusion_matrix_normalized.png)

## 29. Importancia de características

La importancia por reducción de impureza asigna 6,39 % a la apertura de boca, 5,56 % a su ancho y 5,24 % a la razón apertura/ancho. La distancia del índice de la primera mano a una sien aparece en sexto lugar, con 3,76 %. Una importancia alta describe cómo se dividieron los nodos del bosque. Las variables correlacionadas pueden repartirse la importancia y el orden no prueba causalidad.

Evidencias. [Gráfica de las 15 primeras](../results/feature_importance.png) · [Importancias completas](../results/feature_importance.csv)

## 30. Errores y posibles indicios de sobreajuste

Neutral se predijo como Transformación cinco veces. Transformación tuvo el menor F1 y Hielo el menor recall. En Hielo, Transformación y Neutral, el modelo acertó 14 de 30 muestras con manos detectadas y 119 de 120 sin ellas. La brecha es compatible con sensibilidad a la presencia de manos. Las capturas complementarias también pueden diferir en pose o condiciones, por lo que esos resultados no permiten aislar una causa.

El F1 macro de los candidatos fue 99,22 % en entrenamiento y 96,11 % en S04. El modelo ya ajustado con S01–S04 obtuvo 93,07 % en S05. La diferencia puede reflejar sobreajuste o cambios de sesión. S04 tuvo solo dos ejemplos de Energía, de modo que un solo error podía cambiar notablemente su métrica por clase.

## 31. Reconocimiento en tiempo real

La aplicación solicita 640 × 480, abre la cámara principal y refleja el video. Carga el modelo mediante joblib y valida sus clases y el orden de las 187 variables. Mantiene una instancia de cada detector en modo `VIDEO`, con marcas temporales en milisegundos estrictamente crecientes. Por cuadro obtiene probabilidades con `predict_proba`, actualiza el estado temporal y renderiza el efecto correspondiente usando los mismos landmarks. El panel muestra los FPS y una estimación de latencia de procesamiento, distinta del tiempo por muestra medido en lote.

## 32. Estabilización temporal

Se promedian las probabilidades recientes en una ventana de 0,18 s. La clase instantánea y la de mayor probabilidad promedio deben coincidir, ambas alcanzar el umbral y cumplir las condiciones anatómicas. Se confirma la clase tras sostenerla el tiempo indicado, calculado con reloj monotónico. Un cambio de candidato, una caída de confianza, la pérdida de detecciones requeridas o una pausa de más de 0,50 s en los cuadros reinicia la acumulación. La clase Neutral confirmada y la falta de confirmación son estados distintos, ambos sin poder activo.

## 33. Umbrales operativos vigentes

| Clase | Confianza mínima | Duración | Detección requerida para activar |
|---|---:|---:|---|
| Energía | 0,80 | 0,30 s | Mano |
| Rayos | 0,70 | 0,30 s | Mano y rostro |
| Hielo | 0,80 | 0,50 s | Rostro |
| Transformación | 0,85 | 2,00 s | Rostro |
| Neutral | 0,80 | 0,20 s | Sin requisito de activación. Neutral no activa un poder. |

Rayos pasó de 0,80 a 0,70 tras la prueba visual del usuario. El cambio afecta la activación en video. La evaluación académica de S05 utilizó la clase de mayor probabilidad del modelo guardado sobre fotos válidas.

## 34. Cuatro efectos visuales

- **Energía.** Los puntos 7 y 8 orientan una esfera delante del índice. Crece durante alrededor de un segundo, con núcleo blanco, halos, anillos y partículas. Tras cinco segundos continuos cambia a violeta, crece aproximadamente 35 % y emite una onda expansiva.
- **Rayos.** Dos haces parten de los centros de los ojos, con núcleo blanco y borde magenta. Su dirección responde a una aproximación del giro del rostro. Tras cinco segundos aumentan gradualmente su longitud, grosor y brillo.
- **Hielo.** Vapor translúcido, cristales y copos nacen en el centro de la boca. El flujo se abre hacia la cámara de frente y se orienta lateralmente al girar la cabeza. Después de cinco segundos, la tormenta glacial aumenta aproximadamente 35 % el alcance y la expansión visual.
- **Transformación.** El blanco se ajusta a los contornos de los párpados y responde al parpadeo. Descargas faciales, partículas ascendentes y un aura acompañan los ojos. Tras cinco segundos, la intensidad del aura sube aproximadamente 30 %.

Las animaciones usan tiempo monotónico y capas de dibujo locales. Un cambio de poder borra el estado anterior. La pérdida de la anatomía de anclaje retira el efecto correspondiente.

## 35. Clasificación y efectos procedurales

MediaPipe aporta modelos preentrenados que localizan puntos anatómicos. El **Random Forest es el modelo entrenado por el equipo** para clasificar gestos. Su salida estabilizada decide cuándo se activa un poder. El efecto visible lo dibuja código procedural de OpenCV y NumPy a partir de máscaras, curvas, degradados, partículas y temporizadores. La composición programada produce la imagen que se muestra en pantalla.

## 36. Pruebas realizadas

- Se verificaron Python 3.10.10 de 64 bits, las dependencias directas, la ausencia de variantes duplicadas de OpenCV y el resultado de `pip check`.
- Se compiló la sintaxis de los 12 módulos Python. Se verificó la integridad de ambos modelos `.task` y la coincidencia de las 187 variables entre extractor, metadatos y clasificador.
- Se cotejaron fotografías, metadatos, descartes, particiones y evidencias. El modelo guardado reprodujo las predicciones de S05 y se recalcularon la matriz y las métricas a partir del CSV.
- Con una foto local, cuadros sintéticos y una cámara simulada se probaron `IMAGE` y `VIDEO`, los umbrales, la clase Neutral, el encadenamiento de los cuatro efectos, el teclado y la liberación de recursos. Se comprobaron también los errores de acceso y lectura de cámara y un error de escritura en una carpeta de prueba. No se abrió la cámara durante la auditoría.
- El usuario ya comprobó visualmente los cuatro poderes. Queda por registrar material para la sustentación según el [índice de evidencias](indice_evidencias.md).

No se encontraron fallos de ejecución en las rutas probadas ni discrepancias en las cifras auditadas. MediaPipe emitió avisos internos de LiteRT durante la inicialización y la inferencia, que finalizaron correctamente.

Se verificaron en un repositorio temporal las reglas de `.gitignore` para el entorno virtual, los temporales y las fotografías personales. Esta copia del proyecto carece de metadatos de Git, por lo que la comprobación no incluye un historial de archivos.

## 37. Limitaciones

El experimento abarca a P01. Una sesión separada reduce la fuga de imágenes cercanas, pero no demuestra generalización a otra persona, cámara o entorno. La pérdida de detecciones condiciona la cobertura y la distribución de las clases válidas. La presencia de manos sigue siendo una señal asociada a la etiqueta y el rendimiento de algunas clases cae en las capturas con manos. El reconocimiento de imágenes válidas y la activación de un poder durante un video son tareas distintas. No se registró aquí una tasa de falsas activaciones en video ni una medición de latencia con cámara física.

## 38. Conclusiones

El proyecto integró detección anatómica, clasificación supervisada y composición procedural en una demostración operativa. Sobre las 225 muestras válidas de S05, el bosque alcanzó 92,44 % de accuracy y 93,07 % de F1 macro. La cobertura del preprocesamiento fue 97,83 %. Los errores de Transformación y Neutral y la dependencia residual de la presencia de manos concretan los límites del resultado. La sustentación puede apoyarse en los archivos de evaluación y en una demostración de los poderes, indicando que todas las sesiones pertenecen a la misma persona.
