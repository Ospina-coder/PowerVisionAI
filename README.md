# PowerVision AI

Proyecto académico de Visión por Computador e Inteligencia Artificial. Reconoce cinco gestos frente a la cámara y activa cuatro efectos visuales en tiempo real. MediaPipe Tasks localiza puntos anatómicos con modelos preentrenados. El Random Forest entrenado por el equipo clasifica el gesto a partir de 187 características. OpenCV y NumPy dibujan los efectos mediante programación procedural sobre el video.

## Tecnologías

| Tecnología | Función |
|---|---|
| Python 3.10.10 de 64 bits | Entorno verificado en Windows |
| OpenCV 5.1.0.95 (`opencv-contrib-python`) | Captura, ventanas, manipulación de imágenes y composición visual |
| MediaPipe Tasks 1.2.3 | Landmarks de hasta dos manos y un rostro |
| NumPy 2.2.6 y pandas 2.3.3 | Geometría, vectores de características y tablas |
| scikit-learn 1.7.2 y joblib 1.6.0 | Entrenamiento, evaluación, persistencia y carga del Random Forest |
| Matplotlib 3.10.9 | Gráficas académicas exportadas |

## Estructura

```text
PowerVisionAI/
├── src/
│   ├── camera_test.py            # Prueba de cámara
│   ├── landmarks_test.py         # Vista previa de manos y rostro
│   ├── dataset_collector.py      # Captura base y complementaria
│   ├── feature_extractor.py      # Extractor compartido de 187 variables
│   ├── preprocess_dataset.py    # Procesamiento de fotografías
│   ├── train_model.py           # Entrenamiento y evaluación por sesiones
│   ├── realtime_recognition.py  # Aplicación de demostración
│   └── effects/                 # Energía, rayos, hielo y transformación
├── dataset/
│   ├── raw/                     # Fotografías y metadata.csv, de uso local
│   └── processed/features.csv   # Variables y metadatos de muestras válidas
├── models/                      # Dos modelos .task, Random Forest y metadatos
├── results/                     # Reportes, predicciones y evidencias visuales
├── docs/                        # Informe, guion e índice de evidencias
└── requirements.txt
```

## Instalación y ejecución en Windows

Desde la raíz del proyecto, verifica que `python` resuelva a Python 3.10.10 de 64 bits. Si necesitas preparar el entorno virtual por primera vez, usa estos comandos en PowerShell.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Confirma que `models/` contiene `hand_landmarker.task`, `face_landmarker.task`, `random_forest.joblib` y `model_metadata.json`. Con el entorno y los modelos disponibles, usa este comando para iniciar la demostración.

```powershell
.\.venv\Scripts\python.exe .\src\realtime_recognition.py
```

La aplicación abre la cámara principal y muestra el video en espejo. Si Windows impide el acceso, comprueba el permiso de cámara y cierra otras aplicaciones que la estén utilizando.

## Controles y poderes

| Tecla | Acción |
|---|---|
| **L** | Mostrar u ocultar los landmarks |
| **D** | Mostrar u ocultar el panel de diagnóstico |
| **E** | Activar o desactivar los efectos visuales |
| **Q** o **Esc** | Cerrar la aplicación |

Con **L** y **D** desactivados se ve el video con el efecto sin el panel técnico.

| Clase | Gesto | Efecto |
|---|---|---|
| Energía | Elevar el índice | Esfera azul que se intensifica y pasa a violeta tras 5 segundos |
| Rayos | Acercar dos dedos a la frente | Dos haces de energía desde los ojos |
| Hielo | Fruncir los labios como al soplar | Niebla fría, cristales y copos que evolucionan a tormenta glacial |
| Transformación | Abrir la boca | Ojos blancos, descargas faciales, partículas ascendentes y aura |
| Neutral | Postura sin gesto de poder, con o sin manos visibles | Ningún poder activo |

## Resultados y limitaciones

El dataset reúne **1.150 fotografías**, **1.011 muestras válidas** y **139 descartes**. El Random Forest de 200 árboles acertó **208 de las 225 muestras válidas** en la sesión de prueba S05. La cobertura del preprocesamiento en esa sesión fue **225 de 230 fotos (97,83 %)**.

| Métrica del clasificador en S05 | Resultado |
|---|---:|
| Accuracy | 92,44 % |
| Accuracy balanceada | 93,22 % |
| F1 macro | 93,07 % |
| F1 ponderado | 92,46 % |

Las sesiones de entrenamiento, validación y prueba pertenecen a P01. El resultado mide el rendimiento en otra sesión de la misma persona. La iluminación, el desenfoque, las oclusiones y los gestos cercanos entre sí afectan la detección. La presencia de manos todavía puede servir de atajo al clasificador. Los umbrales operativos y la confirmación temporal en video son decisiones distintas de las métricas de S05.

- [Informe técnico](docs/informe_tecnico.md) · [Resumen para NotebookLM](docs/resumen_presentacion.md) · [Índice de evidencias y capturas pendientes](docs/indice_evidencias.md)
- [Reporte de preprocesamiento](results/preprocessing_report.json) · [Reporte de entrenamiento](results/training_report.json) · [Métricas por clase](results/classification_report.csv) · [Predicciones de S05](results/test_predictions.csv) · [Matriz de confusión](results/confusion_matrix.png)

Las fotografías originales y las evidencias con el rostro del participante se conservan localmente. Las reglas de `.gitignore` cubren esas rutas y las futuras capturas en `results/demo/`. Antes de compartir el proyecto, revisa también el contenido que ya pudiera estar registrado en Git y los archivos derivados con identificadores o rutas de captura.
