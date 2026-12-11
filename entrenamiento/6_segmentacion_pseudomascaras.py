"""
6_segmentacion_pseudomascaras.py
---------------------------------
Segmentación débilmente supervisada (weakly-supervised segmentation) de
defectos superficiales mediante pseudo-máscaras generadas a partir de
los bounding boxes producidos por el detector YOLOv8s.

Responde al requisito del enunciado del profesor que pide "localizar Y
segmentar la región defectuosa", sin requerir anotaciones píxel a píxel.
El enfoque combina dos algoritmos clásicos:

    1. Umbralización de Otsu dentro del bounding box para obtener una
       máscara inicial binaria basada en intensidad de píxel.

    2. GrabCut (Rother et al., 2004): segmentación iterativa basada en
       modelado de mezclas Gaussianas, inicializado con la región del
       bounding box y refinado con la máscara de Otsu.

El refinamiento morfológico final (apertura + cierre) suaviza bordes
ruidosos. La salida es una máscara binaria por imagen del mismo tamaño
del original.

Metrics reported:
    - IoU(mask, bbox) por imagen y por clase
    - Cobertura: % del bbox ocupado por la máscara
    - Tiempo de cómputo medio por imagen

Salidas:
    results/segmentation/metricas_segmentacion.csv
    results/segmentation/pseudomascaras_demo.png  (grid 2x3 de ejemplos)
    results/segmentation/masks/<clase>/*.png      (algunas máscaras de muestra)

Uso:
    python 6_segmentacion_pseudomascaras.py
"""

import csv
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO


# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────

PROJECT_ROOT  = Path(__file__).resolve().parent

PROCESSED_DIR = PROJECT_ROOT / "data/processed"
MODEL_DET     = PROJECT_ROOT.parent / "models/detector/best.pt"
RESULTS_DIR   = PROJECT_ROOT / "results/segmentation"
MASKS_DIR     = RESULTS_DIR / "masks"

CONF_THRESHOLD = 0.40
GRABCUT_ITER   = 5            # Iteraciones de GrabCut
MORPH_KERNEL   = (5, 5)       # Kernel para apertura/cierre morfológico
SAMPLES_PER_CLS = 3           # Máscaras de muestra a guardar por clase

CLASS_NAMES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches"
]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1. GENERACIÓN DE PSEUDO-MÁSCARAS
# ─────────────────────────────────────────────

def generate_pseudomask(img_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """
    Genera una pseudo-máscara binaria para la región delimitada por bbox.

    Procedimiento:
        1. Aplicar Otsu sobre el ROI del bbox para obtener una máscara
           inicial basada en intensidad.
        2. Construir una máscara de GrabCut según la convención OpenCV:
              - 0 (BGD)     : píxeles fuera del bbox (fondo definitivo)
              - 2 (PR_BGD)  : píxeles del bbox no marcados como foreground
              - 3 (PR_FGD)  : píxeles marcados por Otsu como foreground probable
        3. Iterar GrabCut para refinar la segmentación.
        4. Aplicar operaciones morfológicas (apertura + cierre) para limpiar
           bordes ruidosos.

    Parámetros:
        img_bgr: Imagen BGR completa (formato OpenCV).
        bbox:    Tupla (x1, y1, x2, y2) en coordenadas absolutas.

    Retorna:
        Máscara binaria uint8 del mismo tamaño que la imagen (0 o 255).
    """
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return np.zeros((h, w), dtype=np.uint8)

    # ── Paso 1: Otsu dentro del ROI ───────────────────
    roi_gray = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    _, otsu  = cv2.threshold(roi_gray, 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Asegurar que el "foreground" corresponda a la región más oscura,
    # típica de defectos superficiales (los defectos suelen ser
    # discontinuidades más oscuras que el fondo metálico claro).
    if otsu.mean() > 127:
        otsu = 255 - otsu

    # ── Paso 2: máscara inicial GrabCut ───────────────
    gc_mask = np.zeros((h, w), dtype=np.uint8)
    gc_mask[y1:y2, x1:x2] = cv2.GC_PR_BGD            # Bbox como background probable
    gc_mask[y1:y2, x1:x2][otsu > 0] = cv2.GC_PR_FGD  # Píxeles oscuros como foreground probable

    # ── Paso 3: iteraciones de GrabCut ────────────────
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(img_bgr, gc_mask, None, bgd_model, fgd_model,
                    GRABCUT_ITER, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        # Fallback: usar sólo Otsu si GrabCut falla
        final_mask = np.zeros((h, w), dtype=np.uint8)
        final_mask[y1:y2, x1:x2] = otsu
        return final_mask

    # Convertir resultado a binaria: FGD (1) y PR_FGD (3) son foreground
    final_mask = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    # ── Paso 4: refinamiento morfológico ──────────────
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_KERNEL)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN,  kernel)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)

    return final_mask


# ─────────────────────────────────────────────
# 2. MÉTRICAS DE SEGMENTACIÓN
# ─────────────────────────────────────────────

def compute_iou(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """
    IoU entre la máscara binaria y un bbox tratado como máscara rectangular.

    Bajo (~0): la máscara cubre poca parte del bbox; el defecto es pequeño
        respecto a su bbox o el contraste es bajo.
    Alto (~1): la máscara ocupa casi todo el bbox; defectos de morfología
        difusa que llenan su bbox completo (típico de crazing).
    """
    h, w = mask.shape
    bbox_mask = np.zeros_like(mask)
    x1, y1, x2, y2 = bbox
    bbox_mask[y1:y2, x1:x2] = 255

    inter = np.logical_and(mask > 0, bbox_mask > 0).sum()
    union = np.logical_or (mask > 0, bbox_mask > 0).sum()
    return inter / union if union > 0 else 0.0


def compute_coverage(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """% del área del bbox ocupado por la máscara."""
    x1, y1, x2, y2 = bbox
    bbox_area = (x2 - x1) * (y2 - y1)
    mask_in_bbox = mask[y1:y2, x1:x2]
    return float((mask_in_bbox > 0).sum() / bbox_area) if bbox_area > 0 else 0.0


# ─────────────────────────────────────────────
# 3. PIPELINE DE EVALUACIÓN
# ─────────────────────────────────────────────

def run_segmentation_pipeline():
    """
    Aplica el pipeline de pseudo-máscaras sobre el split de validación,
    recolectando métricas y generando una galería visual de ejemplos.
    """
    val_dir = PROCESSED_DIR / "images" / "val"
    if not val_dir.exists():
        print(f"  ERROR: no existe {val_dir}")
        print("  Ejecute primero: python 1_preparacion_datos.py")
        return

    img_paths = sorted(val_dir.glob("*.jpg"))
    if not img_paths:
        print(f"  ERROR: no se encontraron imágenes en {val_dir}")
        return

    detector = YOLO(str(MODEL_DET))

    metrics       = []
    samples_saved = defaultdict(int)
    demo_samples  = {}        # Para grid final: una imagen por clase

    print(f"\n[1/2] Generando pseudo-máscaras sobre {len(img_paths)} imágenes")

    for i, img_path in enumerate(img_paths, start=1):
        if i % 50 == 0 or i == len(img_paths):
            print(f"  → {i}/{len(img_paths)} procesadas...")

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue

        # Detección
        det_res = detector.predict(str(img_path), conf=CONF_THRESHOLD, verbose=False)
        boxes   = det_res[0].boxes
        if boxes is None or len(boxes) == 0:
            continue

        for j, box in enumerate(boxes):
            cls_idx  = int(box.cls.item())
            if cls_idx >= len(CLASS_NAMES):
                continue
            cls_name = CLASS_NAMES[cls_idx]
            conf     = float(box.conf.item())
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            bbox = (x1, y1, x2, y2)

            t0    = time.time()
            mask  = generate_pseudomask(img_bgr, bbox)
            dt    = time.time() - t0

            iou       = compute_iou(mask, bbox)
            coverage  = compute_coverage(mask, bbox)

            metrics.append({
                "image":    img_path.name,
                "class":    cls_name,
                "conf":     round(conf,     4),
                "iou_bbox": round(iou,      4),
                "coverage": round(coverage, 4),
                "ms":       round(dt * 1000, 2),
            })

            # Guardar algunas máscaras de muestra
            if samples_saved[cls_name] < SAMPLES_PER_CLS:
                cls_dir = MASKS_DIR / cls_name
                cls_dir.mkdir(parents=True, exist_ok=True)
                out_name = f"{img_path.stem}_det{j}.png"
                cv2.imwrite(str(cls_dir / out_name), mask)
                samples_saved[cls_name] += 1

            # Recolectar una muestra por clase para el grid visual final
            if cls_name not in demo_samples:
                demo_samples[cls_name] = (img_bgr.copy(), mask, bbox, conf)

    return metrics, demo_samples


# ─────────────────────────────────────────────
# 4. EXPORTACIÓN Y VISUALIZACIÓN
# ─────────────────────────────────────────────

def export_metrics_csv(metrics: list[dict]):
    """Exporta métricas detalladas y un resumen por clase."""
    csv_path = RESULTS_DIR / "metricas_segmentacion.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)

    # Resumen por clase
    summary = RESULTS_DIR / "resumen_segmentacion.csv"
    by_cls  = defaultdict(list)
    for m in metrics:
        by_cls[m["class"]].append(m)

    with open(summary, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Clase", "N", "IoU_mean", "IoU_std",
                         "Coverage_mean", "Tiempo_ms_mean"])
        for cls in CLASS_NAMES:
            items = by_cls.get(cls, [])
            if not items:
                writer.writerow([cls, 0, "N/A", "N/A", "N/A", "N/A"])
                continue
            ious = np.array([m["iou_bbox"]  for m in items])
            covs = np.array([m["coverage"]  for m in items])
            tms  = np.array([m["ms"]        for m in items])
            writer.writerow([
                cls, len(items),
                f"{ious.mean():.4f}", f"{ious.std():.4f}",
                f"{covs.mean():.4f}", f"{tms.mean():.2f}"
            ])

    print(f"  ✔  CSV detallado    : {csv_path}")
    print(f"  ✔  Resumen por clase: {summary}")

    # Imprimir resumen en consola
    print(f"\n  {'Clase':<20} {'N':>4} {'IoU':>8} {'Cobertura':>10} {'Tiempo(ms)':>12}")
    print(f"  {'-'*20} {'-'*4} {'-'*8} {'-'*10} {'-'*12}")
    for cls in CLASS_NAMES:
        items = by_cls.get(cls, [])
        if not items:
            continue
        ious = np.array([m["iou_bbox"] for m in items])
        covs = np.array([m["coverage"] for m in items])
        tms  = np.array([m["ms"]       for m in items])
        print(f"  {cls:<20} {len(items):>4} "
              f"{ious.mean():>8.4f} {covs.mean():>10.4f} {tms.mean():>12.2f}")


def plot_demo_grid(demo_samples: dict):
    """
    Genera una figura 2x3 con un ejemplo de pseudo-máscara por clase.
    Cada panel muestra la imagen original con bbox y la máscara superpuesta.
    """
    if not demo_samples:
        return

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Pseudo-máscaras por clase (GrabCut sobre bbox YOLOv8s)",
                 fontsize=13)
    axes = axes.flatten()

    for ax, cls in zip(axes, CLASS_NAMES):
        if cls not in demo_samples:
            ax.axis("off")
            ax.set_title(f"{cls}\n(sin detecciones)", fontsize=9)
            continue

        img_bgr, mask, bbox, conf = demo_samples[cls]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).copy()
        x1, y1, x2, y2 = bbox

        # Superponer máscara en rojo semitransparente
        overlay = img_rgb.copy()
        red_layer = np.zeros_like(img_rgb)
        red_layer[:, :, 0] = mask
        overlay = cv2.addWeighted(img_rgb, 0.7, red_layer, 0.3, 0)

        # Dibujar bbox amarillo
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 0), 2)

        ax.imshow(overlay)
        ax.set_title(f"{cls} (conf={conf:.2f})", fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    out = RESULTS_DIR / "pseudomascaras_demo.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔  Grid visual guardado en {out}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  NEU Surface Defect — Segmentación por Pseudo-máscaras")
    print("  Método: GrabCut + Otsu sobre bbox YOLOv8s")
    print("=" * 60)

    metrics, demo_samples = run_segmentation_pipeline()

    if not metrics:
        print("\n  No se generaron pseudo-máscaras. Verifique que el detector")
        print("  esté entrenado y que existan imágenes en data/processed/images/val.")
        exit(1)

    print(f"\n[2/2] Exportando resultados")
    export_metrics_csv(metrics)
    plot_demo_grid(demo_samples)

    print(f"\n{'=' * 60}")
    print(f"  Segmentación completada. {len(metrics)} pseudo-máscaras generadas.")
    print(f"  Archivos en {RESULTS_DIR}/")
    print(f"{'=' * 60}")
