"""
1b_analisis_dataset.py
-----------------------
Análisis cuantitativo del dataset NEU procesado. Convierte las afirmaciones
cualitativas del informe ("no hay duplicados", "clases separables", "sin
outliers significativos") en evidencia numérica reproducible.

Ejecuta tres análisis independientes:

1. Perceptual hashing (pHash) — detecta duplicados y cuasi-duplicados
   intra-split e inter-split, identificando posible leakage train↔val↔test.

2. Estadísticos descriptivos por clase — intensidad media, desviación
   estándar y entropía de Shannon, agregados por clase. Permite evaluar
   la separabilidad inherente del problema desde rasgos triviales.

3. Detección cuantitativa de outliers — z-score sobre las métricas
   descriptivas dentro de cada clase, con criterio |z| > 3.

Salidas:
    results/dataset_analysis/duplicados.csv
    results/dataset_analysis/estadisticas_clase.csv
    results/dataset_analysis/outliers.csv
    results/dataset_analysis/histogramas_intensidad.png
    results/dataset_analysis/distribucion_metricas.png
    results/dataset_analysis/reporte_resumen.txt

Uso:
    python 1b_analisis_dataset.py
"""

import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image
from collections import defaultdict


# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data/processed"
RESULTS_DIR   = PROJECT_ROOT / "results/dataset_analysis"

# Umbral de distancia de Hamming para considerar dos imágenes cuasi-duplicadas
# Sobre hashes de 64 bits, un umbral de 5 es estándar en la literatura
PHASH_THRESHOLD = 5

# Tamaño del hash perceptual: 8x8 = 64 bits
PHASH_SIZE = 8

# Z-score absoluto sobre el cual una imagen se considera outlier dentro de su clase
ZSCORE_THRESHOLD = 3.0

CLASS_NAMES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches"
]

COLORS = [
    "#E74C3C", "#3498DB", "#2ECC71",
    "#F39C12", "#9B59B6", "#1ABC9C"
]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1. PERCEPTUAL HASHING
# ─────────────────────────────────────────────

def compute_phash(img_path: Path) -> np.ndarray:
    """
    Calcula el perceptual hash (pHash) de una imagen siguiendo el
    procedimiento basado en Transformada Discreta del Coseno (DCT):

        1. Convertir a escala de grises y redimensionar a 32x32.
        2. Aplicar DCT-II bidimensional sobre la matriz resultante.
        3. Extraer el bloque superior izquierdo 8x8 de bajas frecuencias.
        4. Comparar cada coeficiente con la media del bloque.
        5. Generar hash binario de 64 bits.

    El uso de DCT en lugar del promedio simple (aHash) hace al hash
    invariante a cambios menores de brillo, contraste y compresión.

    Parámetros:
        img_path: Ruta a la imagen.

    Retorna:
        Vector binario de 64 elementos (uint8) representando el hash.
    """
    img    = Image.open(img_path).convert("L").resize((32, 32), Image.LANCZOS)
    pixels = np.asarray(img, dtype=np.float32)

    # DCT-II 2D sin dependencia de scipy: aplicar DCT 1D por filas y columnas
    dct = _dct2(pixels)

    # Bloque de bajas frecuencias (excluye el coeficiente DC en algunas
    # variantes, aquí se mantiene por simplicidad y consistencia con pHash clásico)
    low_freq = dct[:PHASH_SIZE, :PHASH_SIZE]

    # Hash binario: 1 si el coeficiente supera la mediana del bloque
    median  = np.median(low_freq)
    hash_bits = (low_freq > median).astype(np.uint8).flatten()
    return hash_bits


def _dct2(x: np.ndarray) -> np.ndarray:
    """
    Transformada DCT-II 2D. Implementación mediante matrices de base DCT
    aplicadas en filas y columnas para evitar dependencia de scipy.fftpack.
    """
    N = x.shape[0]
    n = np.arange(N)
    k = n.reshape((N, 1))
    basis = np.cos(np.pi * (2 * n + 1) * k / (2 * N))
    return basis @ x @ basis.T


def hamming_distance(h1: np.ndarray, h2: np.ndarray) -> int:
    """Distancia de Hamming entre dos hashes binarios de la misma longitud."""
    return int(np.sum(h1 != h2))


def collect_all_images() -> dict:
    """
    Recolecta todas las imágenes de los tres splits del dataset procesado.
    Si no existe el split test (preparación previa al re-particionado), se
    omite sin error.

    Retorna:
        Diccionario {split: [lista de Path]}.
    """
    images = {}
    for split in ["train", "val", "test"]:
        img_dir = PROCESSED_DIR / "images" / split
        if img_dir.exists():
            images[split] = sorted(img_dir.glob("*.jpg"))
    return images


def detect_duplicates(images: dict) -> list[dict]:
    """
    Calcula el pHash de todas las imágenes y reporta pares con distancia
    de Hamming menor o igual al umbral PHASH_THRESHOLD. Distingue entre
    duplicados intra-split (admisibles) y duplicados inter-split (leakage).

    Parámetros:
        images: Diccionario {split: [Path]} producido por collect_all_images().

    Retorna:
        Lista de diccionarios, uno por par detectado, con metadatos del par.
    """
    print("\n[1/3] Detección de duplicados con perceptual hashing")
    print(f"  Umbral de Hamming: ≤ {PHASH_THRESHOLD} bits sobre 64")

    # Calcular hashes de todas las imágenes
    all_items = []
    for split, paths in images.items():
        print(f"  → Calculando hashes para {split} ({len(paths)} imágenes)...")
        for path in paths:
            try:
                h = compute_phash(path)
                all_items.append((split, path, h))
            except Exception as e:
                print(f"  ADVERTENCIA: error procesando {path.name}: {e}")

    # Búsqueda exhaustiva de pares con distancia bajo el umbral
    duplicates = []
    n          = len(all_items)
    print(f"  → Comparando {n*(n-1)//2:,} pares posibles...")

    for i in range(n):
        split_i, path_i, h_i = all_items[i]
        for j in range(i + 1, n):
            split_j, path_j, h_j = all_items[j]
            dist = hamming_distance(h_i, h_j)
            if dist <= PHASH_THRESHOLD:
                duplicates.append({
                    "image_1":     path_i.name,
                    "split_1":     split_i,
                    "image_2":     path_j.name,
                    "split_2":     split_j,
                    "hamming":     dist,
                    "is_leakage":  split_i != split_j,
                })

    n_intra   = sum(1 for d in duplicates if not d["is_leakage"])
    n_leakage = sum(1 for d in duplicates if d["is_leakage"])
    print(f"  ✔  Pares cuasi-duplicados intra-split  : {n_intra}")
    print(f"  ✔  Pares cuasi-duplicados inter-split  : {n_leakage}  ← leakage potencial")

    # Exportar CSV
    csv_path = RESULTS_DIR / "duplicados.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_1", "split_1", "image_2", "split_2",
                        "hamming", "is_leakage"]
        )
        writer.writeheader()
        writer.writerows(duplicates)
    print(f"  ✔  CSV guardado en {csv_path}")

    return duplicates


# ─────────────────────────────────────────────
# 2. ESTADÍSTICOS DESCRIPTIVOS POR CLASE
# ─────────────────────────────────────────────

def compute_image_stats(img_path: Path) -> dict:
    """
    Calcula estadísticos descriptivos básicos sobre una imagen:

        - mean: intensidad media en [0, 255]
        - std:  desviación estándar de las intensidades
        - entropy: entropía de Shannon del histograma normalizado,
                   H = -Σ p_i log2(p_i), que mide la complejidad de textura.

    Parámetros:
        img_path: Ruta a la imagen.

    Retorna:
        Diccionario con las tres métricas escalares.
    """
    img   = Image.open(img_path).convert("L")
    arr   = np.asarray(img, dtype=np.float32)

    mean  = float(arr.mean())
    std   = float(arr.std())

    hist, _ = np.histogram(arr, bins=256, range=(0, 256), density=False)
    p       = hist / hist.sum()
    # Evitar log2(0) reemplazando ceros por un valor pequeño
    p_nz    = p[p > 0]
    entropy = float(-np.sum(p_nz * np.log2(p_nz)))

    return {"mean": mean, "std": std, "entropy": entropy}


def get_class_from_filename(stem: str) -> str | None:
    """Extrae la clase de un nombre de archivo NEU del estilo <clase>_<id>."""
    for cls in sorted(CLASS_NAMES, key=len, reverse=True):
        if stem.startswith(cls):
            return cls
    return None


def class_statistics(images: dict) -> tuple[dict, list[dict]]:
    """
    Calcula estadísticos por clase agregados sobre todos los splits.

    Para cada clase produce:
        - Media y desviación de intensidad media de las imágenes.
        - Media y desviación de la desviación estándar (contraste).
        - Media y desviación de la entropía.

    Retorna:
        Tupla (resumen_por_clase, lista_por_imagen).
    """
    print("\n[2/3] Estadísticos descriptivos por clase")

    per_image = []
    by_class  = defaultdict(list)

    for split, paths in images.items():
        for path in paths:
            cls = get_class_from_filename(path.stem)
            if cls is None:
                continue
            stats = compute_image_stats(path)
            stats.update({"image": path.name, "split": split, "class": cls})
            per_image.append(stats)
            by_class[cls].append(stats)

    summary = {}
    for cls, items in by_class.items():
        means     = np.array([s["mean"]    for s in items])
        stds      = np.array([s["std"]     for s in items])
        entropies = np.array([s["entropy"] for s in items])
        summary[cls] = {
            "n":             len(items),
            "mean_mean":     float(means.mean()),
            "mean_std":      float(means.std()),
            "std_mean":      float(stds.mean()),
            "std_std":       float(stds.std()),
            "entropy_mean":  float(entropies.mean()),
            "entropy_std":   float(entropies.std()),
        }

    # Exportar CSV resumen
    csv_path = RESULTS_DIR / "estadisticas_clase.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Clase", "N",
            "Intensidad_media", "Intensidad_std",
            "Contraste_medio",  "Contraste_std",
            "Entropia_media",   "Entropia_std",
        ])
        for cls in CLASS_NAMES:
            s = summary[cls]
            writer.writerow([
                cls, s["n"],
                f"{s['mean_mean']:.4f}",    f"{s['mean_std']:.4f}",
                f"{s['std_mean']:.4f}",     f"{s['std_std']:.4f}",
                f"{s['entropy_mean']:.4f}", f"{s['entropy_std']:.4f}",
            ])
    print(f"  ✔  CSV guardado en {csv_path}")

    # Imprimir tabla en consola
    print(f"\n  {'Clase':<20} {'Int.media':>10} {'Contraste':>10} {'Entropia':>10}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10}")
    for cls in CLASS_NAMES:
        s = summary[cls]
        print(f"  {cls:<20} {s['mean_mean']:>10.2f} "
              f"{s['std_mean']:>10.2f} {s['entropy_mean']:>10.4f}")

    return summary, per_image


def plot_statistics(per_image: list[dict], summary: dict):
    """
    Genera dos figuras:
        1. Histogramas de intensidad superpuestos por clase.
        2. Diagramas de caja para intensidad media, contraste y entropía.
    """
    # Figura 1: histogramas superpuestos
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Distribución de intensidad media por clase", fontsize=13)
    axes = axes.flatten()

    for ax, cls, color in zip(axes, CLASS_NAMES, COLORS):
        means = [s["mean"] for s in per_image if s["class"] == cls]
        ax.hist(means, bins=20, color=color, alpha=0.8, edgecolor="black")
        ax.set_title(cls, fontsize=10)
        ax.set_xlabel("Intensidad media (0–255)")
        ax.set_ylabel("Frecuencia")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out1 = RESULTS_DIR / "histogramas_intensidad.png"
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔  Histogramas guardados en {out1}")

    # Figura 2: boxplots para las tres métricas
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Distribución de métricas descriptivas por clase", fontsize=13)

    metrics = [("mean",    "Intensidad media"),
               ("std",     "Contraste (desv. estándar)"),
               ("entropy", "Entropía de Shannon")]

    for ax, (key, label) in zip(axes, metrics):
        data = [
            [s[key] for s in per_image if s["class"] == cls]
            for cls in CLASS_NAMES
        ]
        bp = ax.boxplot(data, labels=CLASS_NAMES, patch_artist=True)
        for patch, color in zip(bp["boxes"], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(label, fontsize=10)
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out2 = RESULTS_DIR / "distribucion_metricas.png"
    plt.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔  Boxplots guardados en {out2}")


# ─────────────────────────────────────────────
# 3. DETECCIÓN DE OUTLIERS POR Z-SCORE
# ─────────────────────────────────────────────

def detect_outliers(per_image: list[dict], summary: dict) -> list[dict]:
    """
    Identifica imágenes con z-score absoluto superior a ZSCORE_THRESHOLD
    en al menos una de las tres métricas descriptivas, evaluado contra
    la media y desviación de su propia clase.

    Bajo el supuesto de distribución aproximadamente normal de las
    métricas dentro de cada clase, el criterio |z| > 3 captura ≈ 0.3 %
    de la masa probabilística (regla de tres sigma).

    Retorna:
        Lista de diccionarios con los outliers detectados y la métrica
        responsable, ordenada por z-score absoluto descendente.
    """
    print("\n[3/3] Detección de outliers por z-score")
    print(f"  Criterio: |z| > {ZSCORE_THRESHOLD} respecto a la media de cada clase")

    outliers = []

    for s in per_image:
        cls    = s["class"]
        cs     = summary[cls]

        z_mean = (s["mean"]    - cs["mean_mean"])    / cs["mean_std"]    if cs["mean_std"]    > 0 else 0
        z_std  = (s["std"]     - cs["std_mean"])     / cs["std_std"]     if cs["std_std"]     > 0 else 0
        z_ent  = (s["entropy"] - cs["entropy_mean"]) / cs["entropy_std"] if cs["entropy_std"] > 0 else 0

        z_max  = max(abs(z_mean), abs(z_std), abs(z_ent))
        if z_max > ZSCORE_THRESHOLD:
            metric = max(
                [("intensidad", abs(z_mean)),
                 ("contraste",  abs(z_std)),
                 ("entropia",   abs(z_ent))],
                key=lambda x: x[1]
            )[0]
            outliers.append({
                "image":   s["image"],
                "class":   cls,
                "split":   s["split"],
                "z_mean":  round(z_mean, 4),
                "z_std":   round(z_std, 4),
                "z_entropy": round(z_ent, 4),
                "z_max":   round(z_max, 4),
                "metric":  metric,
            })

    outliers.sort(key=lambda x: x["z_max"], reverse=True)

    # Exportar CSV
    csv_path = RESULTS_DIR / "outliers.csv"
    with open(csv_path, "w", newline="") as f:
        fieldnames = ["image", "class", "split", "z_mean", "z_std",
                      "z_entropy", "z_max", "metric"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(outliers)

    n_total = len(per_image)
    pct     = 100 * len(outliers) / n_total if n_total > 0 else 0
    print(f"  ✔  Outliers detectados: {len(outliers)} ({pct:.2f} % del total)")
    print(f"  ✔  CSV guardado en {csv_path}")

    # Desglose por clase
    by_class = defaultdict(int)
    for o in outliers:
        by_class[o["class"]] += 1
    print(f"\n  Desglose por clase:")
    for cls in CLASS_NAMES:
        print(f"    {cls:<20} {by_class[cls]:>3}")

    return outliers


# ─────────────────────────────────────────────
# 4. REPORTE RESUMEN
# ─────────────────────────────────────────────

def write_summary(duplicates: list[dict], summary: dict,
                  outliers: list[dict], n_total: int):
    """Escribe un reporte de texto consolidando los hallazgos."""
    n_intra   = sum(1 for d in duplicates if not d["is_leakage"])
    n_leakage = sum(1 for d in duplicates if d["is_leakage"])

    txt_path = RESULTS_DIR / "reporte_resumen.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Análisis cuantitativo del dataset NEU procesado\n")
        f.write("=" * 55 + "\n\n")

        f.write(f"Total de imágenes evaluadas: {n_total}\n\n")

        f.write("1. Duplicados (perceptual hashing)\n")
        f.write("-" * 40 + "\n")
        f.write(f"Umbral Hamming aplicado : ≤ {PHASH_THRESHOLD} sobre 64 bits\n")
        f.write(f"Pares intra-split        : {n_intra}\n")
        f.write(f"Pares inter-split        : {n_leakage}  (leakage potencial)\n\n")

        f.write("2. Estadísticos por clase\n")
        f.write("-" * 40 + "\n")
        f.write(f"{'Clase':<20} {'N':>4} {'Int.media':>10} "
                f"{'Contraste':>10} {'Entropia':>10}\n")
        for cls in CLASS_NAMES:
            s = summary[cls]
            f.write(f"{cls:<20} {s['n']:>4} {s['mean_mean']:>10.2f} "
                    f"{s['std_mean']:>10.2f} {s['entropy_mean']:>10.4f}\n")

        f.write("\n3. Outliers (z-score)\n")
        f.write("-" * 40 + "\n")
        f.write(f"Criterio              : |z| > {ZSCORE_THRESHOLD}\n")
        f.write(f"Outliers detectados   : {len(outliers)} "
                f"({100*len(outliers)/n_total:.2f} % del total)\n")
        if outliers:
            f.write(f"\n  Top 10 outliers por z-score máximo:\n")
            for o in outliers[:10]:
                f.write(f"    {o['image']:<35} ({o['class']:<18}) "
                        f"z_max={o['z_max']:.2f} en {o['metric']}\n")

    print(f"\n  ✔  Reporte consolidado guardado en {txt_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  NEU Surface Defect — Análisis Cuantitativo del Dataset")
    print("=" * 55)

    images = collect_all_images()
    if not images:
        print("\n  ERROR: No se encontraron imágenes procesadas.")
        print("  Ejecute primero: python 1_preparacion_datos.py")
        exit(1)

    n_total = sum(len(v) for v in images.values())
    print(f"\n  Splits detectados : {list(images.keys())}")
    print(f"  Total imágenes    : {n_total}")

    # Paso 1: detección de duplicados
    duplicates = detect_duplicates(images)

    # Paso 2: estadísticos por clase
    summary, per_image = class_statistics(images)

    # Paso 3: detección de outliers
    outliers = detect_outliers(per_image, summary)

    # Visualizaciones
    print("\n  Generando visualizaciones...")
    plot_statistics(per_image, summary)

    # Reporte consolidado
    write_summary(duplicates, summary, outliers, n_total)

    print("\n" + "=" * 55)
    print("  Análisis del dataset completado.")
    print("  Archivos generados en results/dataset_analysis/")
    print("  Continúe con: python 2_entrenamiento_clasificador.py")
    print("=" * 55)
