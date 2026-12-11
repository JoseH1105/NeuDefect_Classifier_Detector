[Español](README.md)

# Steel defect detector

This app takes a photo of a steel sheet, identifies the type of defect and marks where it is. It runs two neural networks and tells you when they disagree. It is the proficiency project for an Artificial Intelligence course.

![Analysis result in the app](docs/img/interfaz_resultado.png)

| Task | Model | Result |
|---|---|---|
| Classify the defect | EfficientNet-B0 | 99.63% test accuracy (269 of 270 images) |
| Locate it | YOLOv8s | 0.733 mAP@50 on validation |

The interface is in Spanish.

## Install

The trained models are in the repository, so you don't need the dataset.

### Windows

1. Install [Python](https://www.python.org/downloads/) 3.10, 3.11, 3.12 or 3.13.
2. Download the repository from **Code > Download ZIP** and unzip it, or clone it:
   ```bash
   git clone https://github.com/JoseH1105/NeuDefect_Classifier_Detector.git
   ```
3. Double-click `Abrir_App.bat`.

The first run takes several minutes because it installs the dependencies into a `.venv` folder (about 3 GB if you have an NVIDIA GPU). It then opens the app at `http://localhost:7860`. To quit, close the black window.

### Linux and macOS

These steps also work for a manual install on Windows.

```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

If PyTorch can't find a GPU, the app runs on the CPU.

## Usage

![The app's start screen](docs/img/interfaz_inicio.png)

Drag, upload or paste an image, or pick one of the examples. Then click **Analizar imagen** (Analyze image).

The classifier picks one of six defects and shows the probability of each. The detector looks for defective regions and draws them with their confidence and coordinates. The app then compares the two answers:

| Notice | Meaning |
|---|---|
| ✅ Match | At least one detected region has the class the classifier picked |
| ❌ Mismatch | Every region belongs to another class. Check the image yourself |
| ⚠️ No region | The detector found nothing |

The confidence threshold starts at 0.40. If you lower it, the detector marks more regions and makes more mistakes.

### Defects

| Class | Description |
|---|---|
| `crazing` | Network of fine surface cracks |
| `inclusion` | Foreign particles embedded during rolling |
| `patches` | Stains or areas of uneven texture |
| `pitted_surface` | Small cavities or pits |
| `rolled-in_scale` | Oxide or mill scale pressed in during hot rolling |
| `scratches` | Straight scratches caused by friction |

## Examples

The app produced these images with the threshold at 0.40. The percentage is the classifier's confidence. The originals are in [`ejemplos/`](ejemplos/).

| `crazing` | `inclusion` | `patches` |
|:---:|:---:|:---:|
| ![crazing](docs/img/detecciones/crazing.png) | ![inclusion](docs/img/detecciones/inclusion.png) | ![patches](docs/img/detecciones/patches.png) |
| 99.5% | 86.4% | 99.9% |
| **`pitted_surface`** | **`rolled-in_scale`** | **`scratches`** |
| ![pitted_surface](docs/img/detecciones/pitted_surface.png) | ![rolled-in_scale](docs/img/detecciones/rolled-in_scale.png) | ![scratches](docs/img/detecciones/scratches.png) |
| 98.9% | 99.0% | 99.6% |

The classifier saw none of these images during training. The detector may have seen some, so they can't be used to measure its precision.

<details>
<summary>See a <code>scratches</code> analysis in the interface</summary>

![Analysis of a scratch in the app](docs/img/interfaz_scratches.png)

</details>

### A mistake

<img src="docs/img/detecciones/caso_dificil.png" width="320" alt="Image with detected scratches and inclusions">

This is the only test image the classifier got wrong. It is `scratches`, and the answer was `inclusion` at 53% confidence. The detector found both scratches but added two inclusions. That was enough to match the classifier, so the app showed ✅. Both networks can agree and still be wrong.

## Results

The models were trained on the [NEU Surface Defect Database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database), which has 1,800 images of 200×200 pixels, 300 per class.

### Classifier

| Metric | Value |
|---|---:|
| Test accuracy | 99.63% |
| Test macro F1 | 0.9963 |
| Cross-validation accuracy (5 folds) | 98.30% ± 0.76% |
| Parameters | 4.0 million |

Test results by class:

| Class | Precision | Recall | F1 | Images |
|---|---:|---:|---:|---:|
| `crazing` | 1.000 | 1.000 | 1.000 | 45 |
| `inclusion` | 0.978 | 1.000 | 0.989 | 45 |
| `patches` | 1.000 | 1.000 | 1.000 | 45 |
| `pitted_surface` | 1.000 | 1.000 | 1.000 | 45 |
| `rolled-in_scale` | 1.000 | 1.000 | 1.000 | 45 |
| `scratches` | 1.000 | 0.978 | 0.989 | 45 |

The images were split 70% for training, 15% for validation and 15% for testing. Consecutive NEU images look very similar, so they were kept in the same group.

Cross-validation used a simpler version of the model with a frozen encoder. Its result suggests the accuracy doesn't depend on a lucky split. `inclusion` and `scratches` were the hardest classes there too, with an F1 of 0.96.

![Classifier training curves](entrenamiento/results/classifier/curvas_entrenamiento.png)

### Detector

| Validation metric | Value |
|---|---:|
| mAP@50 | 0.733 |
| mAP@50-95 | 0.42 |
| Precision | 0.72 |
| Recall | 0.69 |
| Parameters | 11.1 million |

| Class | AP@50 |
|---|---:|
| `scratches` | 0.957 |
| `patches` | 0.920 |
| `inclusion` | 0.825 |
| `pitted_surface` | 0.749 |
| `rolled-in_scale` | 0.527 |
| `crazing` | 0.417 |

It works best on defects with a clear edge. `crazing` and `rolled-in_scale` are diffuse textures, and it isn't always clear where they end. The confusion matrix shows that the detector almost never mistakes one class for another. More often it leaves regions unmarked, including 44% of those in `crazing`.

| Precision and recall | Confusion matrix |
|:---:|:---:|
| ![Precision and recall curve](entrenamiento/results/detector/BoxPR_curve.png) | ![Confusion matrix](entrenamiento/results/detector/confusion_matrix_normalized.png) |

### Speed

On an NVIDIA RTX 5060, the two networks take about 14 ms per image: 7.3 ms for the classifier and 6.6 ms for the detector. This excludes the interface.

<details>
<summary>What each metric measures</summary>

| Metric | What it measures |
|---|---|
| Accuracy | Share of images classified correctly |
| Precision | How much of what the model flagged was correct |
| Recall | How many of the actual defects it found |
| F1 | Harmonic mean of precision and recall. The maximum is 1 |
| IoU | How much the predicted and actual boxes overlap |
| mAP@50 | Average detection quality, accepting an IoU of 0.50 or more |
| mAP@50-95 | The same average over IoU thresholds from 0.50 to 0.95 |

</details>

## Limits

- The app always picks one of the six defects, even if the sheet is fine or the photo shows something else.
- It does worse outside NEU. On 1,297 external images, the detector found nothing in 24% of them. They were unlabeled, so there is no accuracy figure.
- The detector's numbers may be slightly optimistic because the validation set was also used to pick the best version of the model. On the current splits mAP@50 rises to about 0.90, but that value isn't valid: the detector was trained on a different split and has already seen many of those images.
- This is coursework and isn't certified for quality control.

## Files

| Path | Contents |
|---|---|
| `Abrir_App.bat` | Opens the app on Windows |
| `Instalar.bat` | Installs the dependencies |
| `app.py` | App code |
| `models/` | The two trained models |
| `ejemplos/` | One test image per class |
| `docs/img/` | Images used in this README |
| [`entrenamiento/`](entrenamiento/) | Training code and results, in Spanish. The app doesn't need it |
