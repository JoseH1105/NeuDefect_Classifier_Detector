"""
4c_evaluacion_externa.py
-------------------------
Evaluación cuantitativa fuera de distribución (out-of-distribution, OOD)
del sistema de inspección visual. Convierte la observación cualitativa
del informe original ("se observó un error recurrente con scratches")
en métricas reproducibles.

El script lee imágenes de defectos metálicos externas al dataset NEU
desde la carpeta data/external/ (provistas manualmente por el usuario)
y aplica ambas redes — clasificador y detector — registrando:

    1. Distribución de clases predichas por el clasificador.
    2. Confianza media del clasificador por clase predicha.
    3. Tasa de no-detección del detector (imágenes sin ninguna bbox).
    4. Frecuencia de elección de la clase 'scratches' como hipótesis
       del sesgo observado.

Si la carpeta data/external/ no contiene imágenes, el script imprime
instrucciones para añadir imágenes manualmente desde fuentes como
GC10-DET, X-SDD o capturas propias.

Salidas:
    results/external_eval/predicciones.csv
    results/external_eval/distribucion_predicciones.png
    results/external_eval/confianza_por_clase.png
    results/external_eval/tasa_no_deteccion.txt

Uso:
    python 4c_evaluacion_externa.py
"""

import csv
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from collections import Counter
from PIL import Image
from ultralytics import YOLO


# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────

PROJECT_ROOT  = Path(__file__).resolve().parent

EXTERNAL_DIR  = PROJECT_ROOT / "data/external"
MODEL_CLF     = PROJECT_ROOT.parent / "models/classifier/efficientnet_b0_neu.pth"
MODEL_DET     = PROJECT_ROOT.parent / "models/detector/best.pt"
RESULTS_DIR   = PROJECT_ROOT / "results/external_eval"

DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES   = 6
CONF_THRESHOLD = 0.40     # Mismo umbral óptimo identificado en v2

CLASS_NAMES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches"
]

COLORS = [
    "#E74C3C", "#3498DB", "#2ECC71",
    "#F39C12", "#9B59B6", "#1ABC9C"
]

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1. CARGA DE MODELOS
# ─────────────────────────────────────────────

def get_best_dropout() -> float:
    """
    Recupera el dropout ganador del estudio de hiperparámetros guardado
    por 2_entrenamiento_clasificador.py. Devuelve 0.3 por defecto.
    """
    csv_path = PROJECT_ROOT / "results/classifier/estudio_hiperparametros.csv"
    if not csv_path.exists():
        return 0.3
    best_score   = -float("inf")
    best_dropout = 0.3
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            score = float(row.get("score", row.get("val_acc", 0)))
            if score > best_score:
                best_score   = score
                best_dropout = float(row["dropout"])
    return best_dropout


def load_classifier() -> nn.Module:
    """Carga EfficientNet-B0 entrenado, con dropout extraído del estudio."""
    dropout = get_best_dropout()
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, NUM_CLASSES)
    )
    model.load_state_dict(torch.load(MODEL_CLF, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def get_transform() -> T.Compose:
    """Mismo preprocesamiento usado en validación."""
    return T.Compose([
        T.Resize((224, 224)),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])


# ─────────────────────────────────────────────
# 2. RECOPILACIÓN DE IMÁGENES EXTERNAS
# ─────────────────────────────────────────────

def collect_external_images() -> list[Path]:
    """
    Recolecta todas las imágenes con extensión válida desde data/external/
    recursivamente. Si no hay imágenes, imprime instrucciones para añadirlas.
    """
    if not EXTERNAL_DIR.exists():
        EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)

    paths = []
    for ext in VALID_EXTS:
        paths.extend(EXTERNAL_DIR.rglob(f"*{ext}"))

    if not paths:
        print_setup_instructions()
        return []

    paths = sorted(paths)
    print(f"  ✔  {len(paths)} imágenes externas encontradas en {EXTERNAL_DIR}")
    return paths


def print_setup_instructions():
    """Imprime instrucciones para añadir imágenes externas manualmente."""
    print("\n" + "=" * 60)
    print("  No se encontraron imágenes en data/external/")
    print("=" * 60)
    print(f"""
  Para ejecutar la evaluación externa, coloque imágenes de defectos
  metálicos en {EXTERNAL_DIR}/ y vuelva a ejecutar este script.

  Fuentes recomendadas (descargar manualmente):

    1. GC10-DET — Kaggle 'alex000kim/gc10det'
       10 clases de defectos en hojas de acero. ~700 MB.

    2. X-SDD — Kaggle 'siyangzhao/x-sdd'
       7 clases de defectos superficiales. ~50 MB (más liviano).

    3. Capturas propias de superficies metálicas con defectos visibles
       (fotos de tubería, vigas, paneles industriales).

  Extensiones aceptadas: {sorted(VALID_EXTS)}

  Estructura sugerida:
    data/external/
        gc10/
            img001.jpg
            img002.jpg
            ...
        otras/
            ...
""")


# ─────────────────────────────────────────────
# 3. INFERENCIA Y RECOLECCIÓN DE RESULTADOS
# ─────────────────────────────────────────────

def evaluate_external(img_paths: list[Path]) -> list[dict]:
    """
    Aplica ambas redes sobre cada imagen externa y registra resultados.

    Para cada imagen reporta:
        - pred_class       : clase predicha por el clasificador
        - clf_conf         : confianza del clasificador (softmax máximo)
        - n_detections     : número de bounding boxes del detector
        - det_classes      : clases detectadas (lista)
        - det_max_conf     : confianza máxima de las detecciones
    """
    print("\n[2/3] Ejecutando inferencia sobre imágenes externas")

    clf_model  = load_classifier()
    det_model  = YOLO(str(MODEL_DET))
    tf         = get_transform()
    softmax    = nn.Softmax(dim=1)

    results = []

    for i, img_path in enumerate(img_paths, start=1):
        if i % 25 == 0 or i == len(img_paths):
            print(f"  → Procesando {i}/{len(img_paths)}...")

        try:
            img_pil = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"  ADVERTENCIA: error abriendo {img_path.name}: {e}")
            continue

        # Clasificador
        img_t = tf(img_pil).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = clf_model(img_t)
            probs  = softmax(logits).squeeze().cpu().numpy()
        pred_idx  = int(np.argmax(probs))
        pred_cls  = CLASS_NAMES[pred_idx]
        clf_conf  = float(probs[pred_idx])

        # Detector
        det_res   = det_model.predict(img_pil, conf=CONF_THRESHOLD, verbose=False)
        boxes     = det_res[0].boxes
        if boxes is not None and len(boxes) > 0:
            det_classes_idx = boxes.cls.cpu().numpy().astype(int).tolist()
            det_confs       = boxes.conf.cpu().numpy().tolist()
            det_classes     = [CLASS_NAMES[c] for c in det_classes_idx
                               if c < len(CLASS_NAMES)]
            n_dets          = len(det_classes)
            det_max_conf    = max(det_confs)
        else:
            det_classes  = []
            n_dets       = 0
            det_max_conf = 0.0

        results.append({
            "image":        img_path.name,
            "pred_class":   pred_cls,
            "clf_conf":     round(clf_conf, 4),
            "n_detections": n_dets,
            "det_classes":  ";".join(det_classes) if det_classes else "none",
            "det_max_conf": round(det_max_conf, 4),
        })

    return results


# ─────────────────────────────────────────────
# 4. ANÁLISIS Y EXPORTACIÓN
# ─────────────────────────────────────────────

def export_predictions_csv(results: list[dict]):
    """Exporta las predicciones por imagen a CSV."""
    csv_path = RESULTS_DIR / "predicciones.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"  ✔  CSV predicciones guardado en {csv_path}")


def analyze_class_distribution(results: list[dict]):
    """
    Analiza la distribución de clases predichas. Si una clase concentra
    mucho más del 1/6 esperado para una distribución uniforme, indica
    sesgo del modelo hacia esa clase ante imágenes OOD.
    """
    n_total = len(results)
    counter = Counter(r["pred_class"] for r in results)

    print(f"\n[3/3] Análisis de distribución y sesgo")
    print(f"\n  Distribución de clases predichas (N={n_total}):")
    print(f"  {'Clase':<20} {'N':>6} {'%':>7}")
    print(f"  {'-'*20} {'-'*6} {'-'*7}")

    rows = []
    for cls in CLASS_NAMES:
        n   = counter.get(cls, 0)
        pct = 100 * n / n_total
        flag = "  ← sesgo" if pct > 100/6 * 2 else ""
        print(f"  {cls:<20} {n:>6} {pct:>6.2f}%{flag}")
        rows.append({"clase": cls, "n": n, "pct": round(pct, 2)})

    # Gráfica de distribución
    fig, ax = plt.subplots(figsize=(10, 5))
    counts = [counter.get(c, 0) for c in CLASS_NAMES]
    bars   = ax.bar(CLASS_NAMES, counts, color=COLORS, alpha=0.85)
    ax.axhline(y=n_total / 6, color="black", linestyle="--", linewidth=1,
               label=f"Distribución uniforme esperada ({n_total/6:.0f})")
    ax.set_ylabel("Imágenes")
    ax.set_title("Distribución de clases predichas sobre imágenes externas")
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=9)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(n), ha="center", fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out = RESULTS_DIR / "distribucion_predicciones.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  ✔  Distribución guardada en {out}")

    return rows


def analyze_confidence_per_class(results: list[dict]):
    """
    Confianza media del clasificador agrupada por clase predicha.
    Confianzas altas con clases predichas mayoritariamente en una sola
    categoría suelen indicar sobreajuste al dominio.
    """
    by_class = {c: [] for c in CLASS_NAMES}
    for r in results:
        by_class[r["pred_class"]].append(r["clf_conf"])

    fig, ax = plt.subplots(figsize=(10, 5))
    means = [np.mean(by_class[c]) if by_class[c] else 0 for c in CLASS_NAMES]
    stds  = [np.std(by_class[c])  if by_class[c] else 0 for c in CLASS_NAMES]
    bars  = ax.bar(CLASS_NAMES, means, yerr=stds, color=COLORS, alpha=0.85,
                   edgecolor="black", capsize=4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Confianza media del clasificador")
    ax.set_title("Confianza media por clase predicha (imágenes externas)")
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=9)
    for bar, m, n in zip(bars, means, [len(by_class[c]) for c in CLASS_NAMES]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{m:.2f}\nn={n}", ha="center", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out = RESULTS_DIR / "confianza_por_clase.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔  Confianza por clase guardada en {out}")


def analyze_detection_rate(results: list[dict]):
    """
    Tasa de no-detección del detector sobre imágenes externas. Una tasa
    alta indica que el detector no generaliza bien al dominio externo
    (efecto del *domain shift* discutido en el informe).
    """
    n_total      = len(results)
    n_no_det     = sum(1 for r in results if r["n_detections"] == 0)
    no_det_rate  = 100 * n_no_det / n_total

    n_with_det   = n_total - n_no_det
    avg_dets     = (sum(r["n_detections"] for r in results) / n_with_det
                    if n_with_det > 0 else 0)

    txt_path = RESULTS_DIR / "tasa_no_deteccion.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Tasa de no-detección del detector YOLOv8s sobre imágenes externas\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Total de imágenes evaluadas        : {n_total}\n")
        f.write(f"Imágenes sin ninguna detección     : {n_no_det}\n")
        f.write(f"Tasa de no-detección               : {no_det_rate:.2f} %\n")
        f.write(f"Promedio de detecciones por imagen : {avg_dets:.2f}\n")
        f.write(f"Umbral de confianza aplicado       : {CONF_THRESHOLD}\n\n")
        f.write("Interpretación:\n")
        f.write("  Una tasa de no-detección elevada sobre imágenes externas\n")
        f.write("  evidencia el efecto del domain shift: el detector aprendió\n")
        f.write("  las características de defectos en condiciones controladas\n")
        f.write("  del dataset NEU y no generaliza directamente a otros\n")
        f.write("  dominios visuales.\n")

    print(f"\n  Tasa de no-detección: {no_det_rate:.2f}% ({n_no_det}/{n_total})")
    print(f"  ✔  Reporte guardado en {txt_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  NEU Surface Defect — Evaluación Externa (OOD)")
    print("=" * 60)
    print(f"\n  Dispositivo : {DEVICE}")

    # Paso 1: recopilar imágenes externas
    print(f"\n[1/3] Recopilación de imágenes externas")
    img_paths = collect_external_images()
    if not img_paths:
        exit(0)

    # Paso 2: inferencia
    results = evaluate_external(img_paths)

    # Paso 3: análisis y exportación
    export_predictions_csv(results)
    analyze_class_distribution(results)
    analyze_confidence_per_class(results)
    analyze_detection_rate(results)

    print(f"\n{'=' * 60}")
    print(f"  Evaluación externa completada.")
    print(f"  Archivos generados en {RESULTS_DIR}/")
    print(f"  Continúe con: python 6_segmentacion_pseudomascaras.py")
    print(f"{'=' * 60}")
