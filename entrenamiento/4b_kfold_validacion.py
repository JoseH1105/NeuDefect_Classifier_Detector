"""
4b_kfold_validacion.py
-----------------------
Validación estadística rigurosa del clasificador EfficientNet-B0 mediante
k-fold cross-validation estratificado e intervalo de confianza de Wilson.

Responde a la crítica de la auditoría sobre la verificabilidad del
accuracy reportado: en lugar de un único punto sobre el split val,
se entrenan k modelos sobre k particiones distintas y se reporta
mean ± std de las métricas, lo cual permite distinguir si el accuracy
alto es robusto al split (separabilidad alta del dataset) o si fue
un artefacto del particular conjunto de validación.

Para acotar el costo a ~1 h, sólo se entrena la Fase 1 (feature
extraction con encoder congelado) en cada fold. La configuración de
hiperparámetros se hereda de results/classifier/estudio_hiperparametros.csv.

El intervalo de Wilson sobre el accuracy del clasificador en val
cuantifica la incertidumbre estadística asociada al tamaño finito de la
muestra (~270 imágenes), produciendo un rango plausible para la
verdadera proporción poblacional.

Salidas:
    results/validation/kfold_resultados.csv
    results/validation/kfold_distribucion.png
    results/validation/wilson_ic.txt

Uso:
    python 4b_kfold_validacion.py
"""

import csv
import math
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torchvision.datasets import ImageFolder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
from copy import deepcopy


# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────

PROJECT_ROOT  = Path(__file__).resolve().parent

PROCESSED_DIR = PROJECT_ROOT / "data/processed"
CLF_DIR       = PROCESSED_DIR / "clf"
RESULTS_DIR   = PROJECT_ROOT / "results/validation"
CLF_RESULTS   = PROJECT_ROOT / "results/classifier"
MODEL_CLF     = PROJECT_ROOT.parent / "models/classifier/efficientnet_b0_neu.pth"

DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES   = 6
BATCH_SIZE    = 32
K_FOLDS       = 5
KFOLD_EPOCHS  = 10        # Fase 1 corta por fold para acotar costo total
KFOLD_PATIENCE = 3
SEED          = 42

CLASS_NAMES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches"
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1. CARGA DE HIPERPARÁMETROS ÓPTIMOS
# ─────────────────────────────────────────────

def load_best_hyperparams() -> dict:
    """
    Carga la mejor configuración de hiperparámetros producida por
    2_entrenamiento_clasificador.py. Si el CSV no existe, devuelve
    valores por defecto razonables para EfficientNet-B0.
    """
    csv_path = CLF_RESULTS / "estudio_hiperparametros.csv"
    if not csv_path.exists():
        print(f"  ADVERTENCIA: {csv_path} no encontrado. Usando defaults.")
        return {"lr": 5e-4, "dropout": 0.3}

    best       = None
    best_score = -float("inf")
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            score = float(row.get("score", row.get("val_acc", 0)))
            if score > best_score:
                best_score = score
                best = {
                    "lr":      float(row["lr"]),
                    "dropout": float(row["dropout"]),
                }
    return best


# ─────────────────────────────────────────────
# 2. CONSTRUCCIÓN DEL DATASET CONSOLIDADO
# ─────────────────────────────────────────────

def build_consolidated_dataset():
    """
    Consolida los splits train y val (estructura clf/) en un único dataset.
    El split test queda excluido por construcción para preservar su
    independencia y poder usarse como hold-out final.

    El k-fold se aplica sobre esta unión train+val (≈1528 imágenes con
    el split 70/15/15), reportando varianza estadística sobre las métricas.
    """
    base_tf = T.Compose([
        T.Resize((224, 224)),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_ds = ImageFolder(CLF_DIR / "train", transform=base_tf)
    val_ds   = ImageFolder(CLF_DIR / "val",   transform=base_tf)

    combined = ConcatDataset([train_ds, val_ds])

    # Construir array de etiquetas para estratificación
    labels = []
    for ds in [train_ds, val_ds]:
        labels.extend([s[1] for s in ds.samples])

    return combined, np.array(labels), train_ds.classes


# ─────────────────────────────────────────────
# 3. CONSTRUCCIÓN DEL MODELO
# ─────────────────────────────────────────────

def build_classifier(dropout: float = 0.3) -> nn.Module:
    """
    Construye EfficientNet-B0 con cabeza personalizada y encoder congelado
    (sólo Fase 1, feature extraction). Coincide con la arquitectura
    definida en 2_entrenamiento_clasificador.py.
    """
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, NUM_CLASSES)
    )
    return model.to(DEVICE)


# ─────────────────────────────────────────────
# 4. BUCLE DE ENTRENAMIENTO POR FOLD
# ─────────────────────────────────────────────

def train_fold(train_loader: DataLoader, val_loader: DataLoader,
               lr: float, dropout: float) -> dict:
    """
    Entrena un fold en modo feature extraction. Aplica early stopping
    interno con paciencia reducida para acotar el costo computacional.

    Retorna:
        Diccionario con métricas finales del fold: accuracy, precision,
        recall, f1 (macro) y F1 por clase.
    """
    model     = build_classifier(dropout=dropout)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    criterion = nn.CrossEntropyLoss()

    best_loss  = float("inf")
    best_state = deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, KFOLD_EPOCHS + 1):
        # Train
        model.train()
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()

        # Validación
        model.eval()
        val_loss = 0.0
        n_total  = 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
                out  = model(imgs)
                loss = criterion(out, lbls)
                val_loss += loss.item() * imgs.size(0)
                n_total  += imgs.size(0)
        val_loss /= n_total

        if val_loss < best_loss:
            best_loss  = val_loss
            best_state = deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= KFOLD_PATIENCE:
                break

    # Restaurar mejor modelo y obtener predicciones finales sobre val
    model.load_state_dict(best_state)
    model.eval()

    all_preds  = []
    all_labels = []
    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs = imgs.to(DEVICE)
            out  = model(imgs)
            preds = out.argmax(1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(lbls.numpy().tolist())

    report = classification_report(
        all_labels, all_preds, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0
    )

    return {
        "accuracy":     report["accuracy"],
        "precision":    report["macro avg"]["precision"],
        "recall":       report["macro avg"]["recall"],
        "f1":           report["macro avg"]["f1-score"],
        "f1_per_class": {c: report[c]["f1-score"] for c in CLASS_NAMES},
        "epochs_run":   epoch,
    }


# ─────────────────────────────────────────────
# 5. K-FOLD CROSS-VALIDATION
# ─────────────────────────────────────────────

def run_kfold(dataset, labels: np.ndarray, lr: float, dropout: float) -> list[dict]:
    """
    Ejecuta StratifiedKFold con K_FOLDS particiones, entrenando un modelo
    independiente por fold y registrando las métricas obtenidas.

    Retorna:
        Lista de diccionarios con métricas por fold.
    """
    print(f"\n[2/3] Ejecutando {K_FOLDS}-fold cross-validation")
    print(f"  Hiperparámetros: lr={lr}, dropout={dropout}")
    print(f"  Total imágenes : {len(dataset)}\n")

    skf       = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    fold_data = []

    for fold_idx, (train_idx, val_idx) in enumerate(
        skf.split(np.zeros(len(labels)), labels), start=1
    ):
        print(f"  ── Fold {fold_idx}/{K_FOLDS} — train: {len(train_idx)} | val: {len(val_idx)}")

        train_subset = Subset(dataset, train_idx.tolist())
        val_subset   = Subset(dataset, val_idx.tolist())

        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE,
                                  shuffle=True, num_workers=2, pin_memory=True)
        val_loader   = DataLoader(val_subset,   batch_size=BATCH_SIZE,
                                  shuffle=False, num_workers=2, pin_memory=True)

        metrics = train_fold(train_loader, val_loader, lr, dropout)
        metrics["fold"] = fold_idx
        fold_data.append(metrics)

        print(f"     acc={metrics['accuracy']:.4f} | "
              f"precision={metrics['precision']:.4f} | "
              f"recall={metrics['recall']:.4f} | "
              f"f1={metrics['f1']:.4f}\n")

    return fold_data


def aggregate_kfold(fold_data: list[dict]) -> dict:
    """Agrega los resultados de los k folds (mean ± std por métrica)."""
    agg = {}
    for key in ["accuracy", "precision", "recall", "f1"]:
        values = np.array([f[key] for f in fold_data])
        agg[key] = {
            "mean": float(values.mean()),
            "std":  float(values.std()),
            "min":  float(values.min()),
            "max":  float(values.max()),
        }

    agg["f1_per_class"] = {}
    for cls in CLASS_NAMES:
        values = np.array([f["f1_per_class"][cls] for f in fold_data])
        agg["f1_per_class"][cls] = {
            "mean": float(values.mean()),
            "std":  float(values.std()),
        }
    return agg


def export_kfold_csv(fold_data: list[dict], agg: dict):
    """Exporta resultados detallados y agregados a CSV."""
    csv_path = RESULTS_DIR / "kfold_resultados.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Fold", "Accuracy", "Precision", "Recall", "F1", "Epochs"])
        for fd in fold_data:
            writer.writerow([
                fd["fold"],
                f"{fd['accuracy']:.4f}",
                f"{fd['precision']:.4f}",
                f"{fd['recall']:.4f}",
                f"{fd['f1']:.4f}",
                fd["epochs_run"],
            ])
        writer.writerow([])
        writer.writerow(["Métrica", "Mean", "Std", "Min", "Max"])
        for key in ["accuracy", "precision", "recall", "f1"]:
            a = agg[key]
            writer.writerow([
                key,
                f"{a['mean']:.4f}",
                f"{a['std']:.4f}",
                f"{a['min']:.4f}",
                f"{a['max']:.4f}",
            ])
        writer.writerow([])
        writer.writerow(["Clase", "F1 mean", "F1 std"])
        for cls, vals in agg["f1_per_class"].items():
            writer.writerow([cls, f"{vals['mean']:.4f}", f"{vals['std']:.4f}"])

    print(f"  ✔  CSV k-fold guardado en {csv_path}")


def plot_kfold_distribution(fold_data: list[dict]):
    """Genera figura con la distribución de métricas por fold."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"K-Fold Cross-Validation (k={K_FOLDS}) — EfficientNet-B0",
                 fontsize=13)

    folds   = [f["fold"] for f in fold_data]
    metrics = ["accuracy", "precision", "recall", "f1"]
    colors  = ["#3498DB", "#2ECC71", "#E74C3C", "#F39C12"]

    # Panel 1: métricas por fold
    ax1 = axes[0]
    x = np.arange(len(folds))
    w = 0.2
    for i, (m, c) in enumerate(zip(metrics, colors)):
        vals = [f[m] for f in fold_data]
        ax1.bar(x + i * w - 1.5 * w, vals, w, label=m, color=c, alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Fold {i}" for i in folds])
    # Ajustar y-axis dinámicamente al rango observado
    all_vals = [v for f in fold_data for v in [f[m] for m in metrics]]
    ymin = max(0.0, min(all_vals) - 0.05)
    ax1.set_ylim(ymin, 1.02)
    ax1.set_ylabel("Métrica")
    ax1.set_title("Métricas por fold")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(True, axis="y", alpha=0.3)

    # Panel 2: F1 por clase con barras de error
    ax2 = axes[1]
    f1_by_class = {c: [f["f1_per_class"][c] for f in fold_data] for c in CLASS_NAMES}
    means = [np.mean(f1_by_class[c]) for c in CLASS_NAMES]
    stds  = [np.std(f1_by_class[c])  for c in CLASS_NAMES]
    ax2.barh(CLASS_NAMES, means, xerr=stds, color="#3498DB", alpha=0.8,
             edgecolor="black", capsize=4)
    ax2.set_xlim(max(0.0, min(means) - 0.1), 1.02)
    ax2.set_xlabel("F1-score (mean ± std)")
    ax2.set_title("F1 por clase a través de los folds")
    ax2.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    out = RESULTS_DIR / "kfold_distribucion.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔  Figura k-fold guardada en {out}")


# ─────────────────────────────────────────────
# 6. INTERVALO DE CONFIANZA DE WILSON
# ─────────────────────────────────────────────

def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    Intervalo de confianza de Wilson para una proporción binomial.

    Más preciso que el intervalo normal cuando la proporción está cerca
    de 0 o 1, situación frecuente en métricas de clasificación que se
    aproximan al accuracy perfecto:

        center = (p + z²/(2n)) / (1 + z²/n)
        width  = z * sqrt(p(1-p)/n + z²/(4n²)) / (1 + z²/n)

    Parámetros:
        successes: Predicciones correctas.
        n:         Tamaño total de la muestra.
        z:         Cuantil normal para el nivel de confianza (1.96 = 95 %).

    Retorna:
        Tupla (límite_inferior, límite_superior).
    """
    if n == 0:
        return (0.0, 0.0)

    p     = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    width  = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom

    return (max(0.0, center - width), min(1.0, center + width))


def report_wilson_on_val(clf_model_path: Path):
    """
    Aplica el intervalo de Wilson sobre el accuracy del clasificador
    final evaluado en el split de validación, cuantificando la
    incertidumbre estadística de la métrica reportada.
    """
    if not clf_model_path.exists():
        print(f"  – Clasificador no encontrado en {clf_model_path}, "
              f"se omite Wilson sobre val.")
        return

    # Cargar EfficientNet-B0 entrenado.
    # El dropout se lee del estudio de hiperparámetros para garantizar
    # coincidencia con la arquitectura del modelo guardado.
    best_hp     = load_best_hyperparams()
    dropout_opt = best_hp["dropout"]

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_opt, inplace=True),
        nn.Linear(in_features, NUM_CLASSES)
    )
    model.load_state_dict(torch.load(clf_model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # Evaluar sobre val
    val_tf = T.Compose([
        T.Resize((224, 224)),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    val_ds = ImageFolder(CLF_DIR / "val", transform=val_tf)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=2)

    correct = 0
    total   = 0
    with torch.no_grad():
        for imgs, lbls in val_dl:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            preds = model(imgs).argmax(1)
            correct += (preds == lbls).sum().item()
            total   += lbls.size(0)

    acc    = correct / total if total > 0 else 0.0
    lo, hi = wilson_interval(correct, total)

    txt_path = RESULTS_DIR / "wilson_ic.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Intervalo de confianza de Wilson 95% sobre accuracy en validación\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Modelo                    : EfficientNet-B0 (dropout={dropout_opt})\n")
        f.write(f"Aciertos                  : {correct}\n")
        f.write(f"Total                     : {total}\n")
        f.write(f"Accuracy puntual          : {acc:.4f}\n")
        f.write(f"IC Wilson 95 % (inferior) : {lo:.4f}\n")
        f.write(f"IC Wilson 95 % (superior) : {hi:.4f}\n\n")
        f.write("Interpretación:\n")
        f.write(f"  Con 95 % de confianza, la accuracy verdadera del clasificador\n")
        f.write(f"  sobre la población de imágenes NEU se encuentra en el rango\n")
        f.write(f"  [{lo:.4f}, {hi:.4f}].\n")

    print(f"  ✔  Wilson IC guardado en {txt_path}")
    print(f"  ✔  Accuracy = {acc:.4f}, IC 95 % = [{lo:.4f}, {hi:.4f}]")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  NEU Surface Defect — K-Fold Validation + Wilson IC")
    print("  Arquitectura: EfficientNet-B0")
    print("=" * 60)
    print(f"\n  Dispositivo : {DEVICE}")
    print(f"  K folds     : {K_FOLDS}")
    print(f"  Épocas/fold : máx {KFOLD_EPOCHS} (Fase 1 únicamente)")

    # Paso 1: cargar hiperparámetros óptimos
    print("\n[1/3] Cargando configuración óptima del estudio anterior")
    best_hp = load_best_hyperparams()
    print(f"  ✔  lr={best_hp['lr']}, dropout={best_hp['dropout']}")

    # Paso 2: dataset consolidado y k-fold
    dataset, labels, classes = build_consolidated_dataset()
    print(f"  ✔  Dataset consolidado: {len(dataset)} imágenes en {len(classes)} clases")

    fold_data = run_kfold(dataset, labels, best_hp["lr"], best_hp["dropout"])
    agg       = aggregate_kfold(fold_data)

    print(f"\n[3/3] Agregación y exportación")
    print(f"  Accuracy  : {agg['accuracy']['mean']:.4f} ± {agg['accuracy']['std']:.4f}")
    print(f"  Precision : {agg['precision']['mean']:.4f} ± {agg['precision']['std']:.4f}")
    print(f"  Recall    : {agg['recall']['mean']:.4f} ± {agg['recall']['std']:.4f}")
    print(f"  F1 macro  : {agg['f1']['mean']:.4f} ± {agg['f1']['std']:.4f}")

    export_kfold_csv(fold_data, agg)
    plot_kfold_distribution(fold_data)

    # Paso 3: Wilson IC sobre val
    print("\n  Calculando intervalo de Wilson sobre accuracy en validación...")
    report_wilson_on_val(MODEL_CLF)

    print(f"\n{'=' * 60}")
    print("  K-Fold validation completada.")
    print(f"  Continúe con: python 4c_evaluacion_externa.py")
    print(f"{'=' * 60}")
