# Entrenamiento

Código con el que se prepararon los datos, se entrenaron los modelos y se evaluaron. **No hace falta para usar la app**: los modelos ya entrenados están en [`../models/`](../models/).

## Scripts

| Script | Qué hace |
|---|---|
| `1_preparacion_datos.py` | Descarga NEU-DET, convierte las anotaciones a YOLO y divide los datos en 70/15/15 |
| `1b_analisis_dataset.py` | Busca duplicados e imágenes atípicas y calcula estadísticas |
| `2_entrenamiento_clasificador.py` | Entrena EfficientNet-B0 en dos fases |
| `3_entrenamiento_detector.py` | Entrena YOLOv8s |
| `4_validacion.py` | Evalúa ambos modelos y su coherencia |
| `4b_kfold_validacion.py` | Validación cruzada de 5 particiones e intervalo de Wilson |
| `4c_evaluacion_externa.py` | Prueba con imágenes ajenas a NEU (en `data/external/`) |
| `6_segmentacion_pseudomascaras.py` | Segmentación experimental con Otsu y GrabCut. No dio buenos resultados y la app no la usa |
| `ejecutar_todo.py` | Ejecuta el análisis, el clasificador y las validaciones en orden |

## Cómo reproducirlo

Ejecuta los comandos **desde esta carpeta**, con el entorno de la app activado. Para la descarga necesitas una [clave de la API de Kaggle](https://www.kaggle.com/settings).

```bash
cd entrenamiento
pip install -r requirements.txt
python 1_preparacion_datos.py
python 2_entrenamiento_clasificador.py
python 3_entrenamiento_detector.py
python 4_validacion.py
```

> **Cuidado:** los scripts 2 y 3 guardan el resultado en `../models/` y reemplazan los modelos de la app. Preguntan antes si ya existe uno, salvo con `ejecutar_todo.py`, que reentrena el clasificador sin preguntar.

Los estudios de hiperparámetros guardados en `results/` se reutilizan: el script 3 se salta el suyo si encuentra el CSV.

## Configuración usada

| | Clasificador | Detector |
|---|---|---|
| Modelo base | EfficientNet-B0 (ImageNet) | YOLOv8s (COCO) |
| Tamaño de entrada | 224×224 | 640×640 |
| Batch | 32 | 16 |
| Optimizador | Adam | AdamW |
| Learning rate | 5e-4 y luego 5e-6 (ajuste fino) | 0,001 |
| Dropout | 0,3 | — |
| Épocas | 108, con parada temprana | 100 |

## Resultados guardados

- `results/classifier/`: curvas, matriz de confusión y métricas de **validación**.
- `results/detector/`: curvas, matriz de confusión e historial por época.
- `results/validation/`: validación cruzada y métricas del clasificador en **test**.
