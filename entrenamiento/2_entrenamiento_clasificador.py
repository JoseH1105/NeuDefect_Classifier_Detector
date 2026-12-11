"""
2_entrenamiento_clasificador.py
--------------------------------
Entrenamiento del clasificador de defectos superficiales en acero laminado
mediante fine-tuning de EfficientNet-B0 preentrenado sobre ImageNet.

Se usa EfficientNet-B0 (5.3M), más adecuado para datasets pequeños como NEU-DET, y ampliamente
reportado en la literatura para clasificación de defectos de textura.

El dataset se carga desde data/processed/clf/ con estructura ImageFolder
(subcarpetas por clase), generada por 1_preparacion_datos.py.

El entrenamiento se divide en dos fases:
    Fase 1 (Feature Extraction): El encoder permanece congelado. Solo se
        entrena la cabeza de clasificación personalizada.
    Fase 2 (Fine-tuning): Se descongelan las últimas capas del encoder
        con una tasa de aprendizaje reducida.

Salidas:
    models/classifier/efficientnet_b0_neu.pth   — Pesos del mejor modelo
    results/classifier/curvas_entrenamiento.png
    results/classifier/matriz_confusion.png
    results/classifier/metricas_por_clase.csv
    results/classifier/estudio_hiperparametros.csv

Uso:
    python 2_entrenamiento_clasificador.py
"""

import os
import csv
import time
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as models
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from sklearn.metrics import confusion_matrix, classification_report
from copy import deepcopy


# ─────────────────────────────────────────────
# CONFIGURACIÓN GENERAL
# ─────────────────────────────────────────────

PROJECT_ROOT  = Path(__file__).resolve().parent

# Ruta al split con estructura ImageFolder (subcarpetas por clase) generada
# directamente por 1_preparacion_datos.py:
#   data/processed/clf/train/<clase>/
#   data/processed/clf/val/<clase>/
#   data/processed/clf/test/<clase>/
CLF_DIR       = PROJECT_ROOT / "data" / "processed" / "clf"
MODEL_DIR     = PROJECT_ROOT.parent / "models" / "classifier"
RESULTS_DIR   = PROJECT_ROOT / "results" / "classifier"

MODEL_PATH    = MODEL_DIR / "efficientnet_b0_neu.pth"
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES   = 6
BATCH_SIZE    = 32
EARLY_STOP_PAT = 7

CLASS_NAMES = [
    "crazing", "inclusion", "patches",
    "pitted_surface", "rolled-in_scale", "scratches"
]

# Combinaciones a evaluar en el estudio de hiperparámetros (grid 3x3 = 9
# combinaciones). Responde a la crítica de la auditoría sobre el estudio
# anterior, que sólo exploraba 4 configuraciones obvias. El barrido cubre
# tres órdenes de magnitud en learning rate y tres niveles de dropout.
HYPERPARAM_GRID = [
    {"lr": 1e-3, "dropout": 0.3},
    {"lr": 1e-3, "dropout": 0.5},
    {"lr": 1e-3, "dropout": 0.7},
    {"lr": 5e-4, "dropout": 0.3},
    {"lr": 5e-4, "dropout": 0.5},
    {"lr": 5e-4, "dropout": 0.7},
    {"lr": 1e-4, "dropout": 0.3},
    {"lr": 1e-4, "dropout": 0.5},
    {"lr": 1e-4, "dropout": 0.7},
]

# LR para fine-tuning (Fase 2): más conservador en B0 para no destruir features
LR_FINETUNE = 5e-6

# Penalización por gap train/val en el criterio de selección de hiperparámetros
GAP_PENALTY = 0.5

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1. TRANSFORMACIONES Y DATASET
# ─────────────────────────────────────────────

# EfficientNet-B0 usa las mismas medias/std de ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms():
    """
    Define las transformaciones de preprocesamiento para cada split.

    EfficientNet-B0 fue entrenado con imágenes de 224x224. Se aplica
    aumentación moderada en train; en val y test solo normalización.
    Las imágenes NEU son en escala de grises (BMP/JPG), por lo que
    ColorJitter ayuda a dar variabilidad sin distorsionar la textura.
    """
    train_tf = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        # Convertir a RGB si la imagen es escala de grises (NEU es monocromo)
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    val_tf = T.Compose([
        T.Resize((224, 224)),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return {"train": train_tf, "val": val_tf}


def load_dataloaders(transforms: dict) -> dict:
    """
    Carga los datasets desde data/processed/images/ usando ImageFolder.
    Requiere que cada split tenga subcarpetas por clase, generadas por
    reorganizar_dataset.py (o los scripts reorganizar_train/val/test.py).

    Se verifica explícitamente que el directorio existe y tiene la
    estructura correcta antes de proceder.
    """
    for split in ["train", "val"]:
        split_dir = CLF_DIR / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"\n  ERROR: No se encontró el directorio '{split_dir}'.\n"
                "  Asegúrese de haber ejecutado primero:\n"
                "    python 1_preparacion_datos.py\n"
                "  Esto generará data/processed/clf/<split>/<clase>/."
            )
        subdirs = [d for d in split_dir.iterdir() if d.is_dir()]
        if len(subdirs) == 0:
            raise FileNotFoundError(
                f"\n  ERROR: '{split_dir}' no contiene subcarpetas por clase.\n"
                "  Ejecute: python 1_preparacion_datos.py"
            )
        # Verificar que las subcarpetas no estén vacías
        vacias = [d.name for d in subdirs
                  if not any(d.iterdir())]
        if vacias:
            raise FileNotFoundError(
                f"\n  ERROR: Las siguientes clases no tienen imágenes en '{split}': "
                f"{vacias}\n"
                "  Revise el split generado por 1_preparacion_datos.py"
            )

    datasets = {
        split: ImageFolder(
            root=CLF_DIR / split,
            transform=transforms[split]
        )
        for split in ["train", "val"]
    }

    # Verificar que el orden de clases de ImageFolder coincide con CLASS_NAMES
    detected_classes = datasets["train"].classes
    if detected_classes != CLASS_NAMES:
        print(f"  ADVERTENCIA: Orden de clases detectado: {detected_classes}")
        print(f"  Orden esperado: {CLASS_NAMES}")
        print("  Usando el orden detectado por ImageFolder.")

    dataloaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        ),
    }

    print(f"  Train : {len(datasets['train'])} imágenes")
    print(f"  Val   : {len(datasets['val'])} imágenes")
    print(f"  Clases: {datasets['train'].classes}")
    return dataloaders


# ─────────────────────────────────────────────
# 2. DEFINICIÓN DEL MODELO
# ─────────────────────────────────────────────

def build_model(dropout: float = 0.3) -> nn.Module:
    """
    Construye EfficientNet-B0 con cabeza de clasificación personalizada.

    EfficientNet-B0 tiene 5.3M parámetros (vs 23M de ResNet-50), lo que
    reduce significativamente el riesgo de sobreajuste en datasets pequeños
    como NEU-DET (~1800 imágenes).

    La cabeza original (1000 clases) se reemplaza por:
        Dropout → Linear(1280 → 6)
    Se mantiene el AdaptiveAvgPool2d interno de EfficientNet.

    Parámetros:
        dropout: Tasa de dropout para regularización.
    """
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

    # Congelar todo el encoder para Fase 1
    for param in model.parameters():
        param.requires_grad = False

    # EfficientNet-B0: model.classifier = [Dropout, Linear(1280, 1000)]
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, NUM_CLASSES)
    )

    return model.to(DEVICE)


def unfreeze_top_layers(model: nn.Module, num_blocks: int = 3):
    """
    Descongela los últimos bloques MBConv de EfficientNet-B0 para Fase 2.

    EfficientNet-B0 tiene 9 bloques en model.features (índices 0-8).
    Se descongelan los últimos num_blocks bloques (por defecto 3: índices 6, 7, 8)
    más la capa classifier.

    Parámetros:
        model:      Modelo EfficientNet-B0.
        num_blocks: Número de bloques a descongelar desde el final.
    """
    # Descongelar classifier (siempre)
    for param in model.classifier.parameters():
        param.requires_grad = True

    # Descongelar los últimos num_blocks bloques de model.features
    total_blocks = len(model.features)
    for i in range(total_blocks - num_blocks, total_blocks):
        for param in model.features[i].parameters():
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Parámetros entrenables: {trainable:,} / {total:,} "
          f"({100 * trainable / total:.1f}%)")


# ─────────────────────────────────────────────
# 3. BUCLE DE ENTRENAMIENTO CON EARLY STOPPING
# ─────────────────────────────────────────────

def train_model(
    model: nn.Module,
    dataloaders: dict,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    phase_name: str,
    patience: int = EARLY_STOP_PAT
) -> tuple[nn.Module, dict]:
    """
    Ejecuta el bucle de entrenamiento con early stopping.

    El early stopping monitorea val_loss. Se guarda el estado del modelo
    en la época con la menor pérdida de validación.

    Retorna:
        Tupla (mejor modelo, historial de métricas).
    """
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history    = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_loss  = float("inf")
    best_model = deepcopy(model.state_dict())
    best_epoch = 0
    no_improve = 0

    epoch = 0
    print(f"\n  {'Época':<8} {'Loss Train':>12} {'Acc Train':>10} {'Loss Val':>10} {'Acc Val':>9}")
    print(f"  {'─'*8} {'─'*12} {'─'*10} {'─'*10} {'─'*9}")

    while True:
        epoch += 1
        for split in ["train", "val"]:
            model.train() if split == "train" else model.eval()

            running_loss = 0.0
            correct      = 0
            total        = 0

            with torch.set_grad_enabled(split == "train"):
                for images, labels in dataloaders[split]:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)

                    optimizer.zero_grad()
                    outputs = model(images)
                    loss    = criterion(outputs, labels)

                    if split == "train":
                        loss.backward()
                        optimizer.step()

                    running_loss += loss.item() * images.size(0)
                    _, predicted  = outputs.max(1)
                    correct      += predicted.eq(labels).sum().item()
                    total        += labels.size(0)

            epoch_loss = running_loss / total
            epoch_acc  = correct / total

            history[f"{split}_loss"].append(epoch_loss)
            history[f"{split}_acc"].append(epoch_acc)

        print(
            f"  {epoch:<8} {history['train_loss'][-1]:>12.4f} "
            f"{history['train_acc'][-1]:>10.4f} "
            f"{history['val_loss'][-1]:>10.4f} "
            f"{history['val_acc'][-1]:>9.4f}"
        )

        val_loss = history["val_loss"][-1]
        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss  = val_loss
            best_model = deepcopy(model.state_dict())
            best_epoch = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"\n  Early stopping en época {epoch} "
                      f"(sin mejora en {patience} épocas; mejor en época {best_epoch}).")
                break

    history["best_epoch"]   = best_epoch
    history["total_epochs"] = epoch

    model.load_state_dict(best_model)
    return model, history


# ─────────────────────────────────────────────
# 4. ESTUDIO DE HIPERPARÁMETROS
# ─────────────────────────────────────────────

def hyperparameter_study(dataloaders: dict) -> dict:
    """
    Evalúa combinaciones de learning rate y dropout definidas en HYPERPARAM_GRID.
    Cada combinación se entrena con patience=3 para comparación rápida.

    El criterio de selección es:
        score = val_acc - GAP_PENALTY × |train_acc - val_acc|

    Penalizar el gap ayuda a descartar configuraciones que memorizan el train
    aunque tengan val_acc alto, especialmente relevante en datasets pequeños.
    """
    csv_path = RESULTS_DIR / "estudio_hiperparametros.csv"

    if csv_path.exists():
        print("\n[1/3] Estudio de hiperparámetros")
        print(f"  – CSV encontrado en {csv_path}, se omite el estudio.")
        best_cfg   = None
        best_score = -float("inf")
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                score = float(row["score"])
                if score > best_score:
                    best_score = score
                    best_cfg = {
                        "lr":      float(row["lr"]),
                        "dropout": float(row["dropout"]),
                    }
        print(f"  ✔  Mejor configuración cargada: lr={best_cfg['lr']}, "
              f"dropout={best_cfg['dropout']} (score={best_score:.4f})")
        return best_cfg

    print("\n[1/3] Estudio de hiperparámetros")
    print(f"  Combinaciones a evaluar: {len(HYPERPARAM_GRID)}")
    print(f"  Criterio de selección  : val_acc - {GAP_PENALTY} × |gap_train_val|")
    print(f"  Dispositivo            : {DEVICE}\n")

    results    = []
    best_cfg   = None
    best_score = -float("inf")
    criterion  = nn.CrossEntropyLoss()

    for i, cfg in enumerate(HYPERPARAM_GRID):
        lr      = cfg["lr"]
        dropout = cfg["dropout"]
        print(f"  ── Combinación {i+1}/{len(HYPERPARAM_GRID)}: "
              f"lr={lr}, dropout={dropout}")

        model     = build_model(dropout=dropout)
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=lr
        )

        _, history = train_model(
            model, dataloaders, optimizer, criterion,
            phase_name=f"tune_{i}", patience=3
        )

        best_ep   = history["best_epoch"]
        val_acc   = history["val_acc"][best_ep - 1]
        train_acc = history["train_acc"][best_ep - 1]
        gap       = train_acc - val_acc
        score     = val_acc - GAP_PENALTY * abs(gap)

        results.append({
            "lr":           lr,
            "dropout":      dropout,
            "val_acc":      round(val_acc, 4),
            "train_acc":    round(train_acc, 4),
            "gap":          round(gap, 4),
            "best_epoch":   best_ep,
            "total_epochs": history["total_epochs"],
            "score":        round(score, 4),
        })
        print(f"  → val_acc={val_acc:.4f} | train_acc={train_acc:.4f} | "
              f"gap={gap:+.4f} | best_epoch={best_ep} | score={score:.4f}\n")

        if score > best_score:
            best_score = score
            best_cfg   = cfg

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["lr", "dropout", "val_acc", "train_acc",
                        "gap", "best_epoch", "total_epochs", "score"]
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"  ✔  Mejor configuración: lr={best_cfg['lr']}, "
          f"dropout={best_cfg['dropout']} (score={best_score:.4f})")
    print(f"  ✔  Resultados guardados en {csv_path}")

    return best_cfg


# ─────────────────────────────────────────────
# 5. VISUALIZACIÓN DE RESULTADOS
# ─────────────────────────────────────────────

def plot_training_curves(history_p1: dict, history_p2: dict):
    """
    Genera y guarda las curvas de pérdida y accuracy para ambas fases.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Curvas de Entrenamiento — EfficientNet-B0", fontsize=13)

    ep1 = range(1, len(history_p1["train_loss"]) + 1)
    ep2 = range(
        len(ep1) + 1,
        len(ep1) + len(history_p2["train_loss"]) + 1
    )

    for ax, metric, ylabel in zip(
        axes,
        ["loss", "acc"],
        ["Pérdida (Cross-Entropy)", "Accuracy"]
    ):
        ax.plot(ep1, history_p1[f"train_{metric}"], "b-",  label="Train Fase 1")
        ax.plot(ep1, history_p1[f"val_{metric}"],   "b--", label="Val Fase 1")
        ax.plot(ep2, history_p2[f"train_{metric}"], "r-",  label="Train Fase 2")
        ax.plot(ep2, history_p2[f"val_{metric}"],   "r--", label="Val Fase 2")
        ax.axvline(x=len(ep1), color="gray", linestyle=":", label="Inicio Fase 2")
        ax.set_xlabel("Época")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = RESULTS_DIR / "curvas_entrenamiento.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔  Curvas guardadas en {out}")


def plot_confusion_matrix(model: nn.Module, dataloader: DataLoader,
                          class_names: list[str]):
    """
    Genera y guarda la matriz de confusión sobre el conjunto de validación.
    Usa las clases detectadas por ImageFolder en lugar de una lista fija.
    """
    model.eval()
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            outputs = model(images)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    cm      = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Etiqueta real")
    ax.set_title("Matriz de Confusión Normalizada — Conjunto de Validación")

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{cm_norm[i,j]:.2f}",
                    ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black",
                    fontsize=8)

    plt.tight_layout()
    out = RESULTS_DIR / "matriz_confusion.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✔  Matriz de confusión guardada en {out}")

    report = classification_report(
        all_labels, all_preds,
        target_names=class_names,
        output_dict=True
    )

    csv_path = RESULTS_DIR / "metricas_por_clase.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Clase", "Precision", "Recall", "F1-score", "Support"])
        for cls in class_names:
            r = report[cls]
            writer.writerow([
                cls,
                f"{r['precision']:.4f}",
                f"{r['recall']:.4f}",
                f"{r['f1-score']:.4f}",
                int(r["support"])
            ])

    print(f"  ✔  Métricas por clase guardadas en {csv_path}")
    print(f"\n  Accuracy global en validación: {report['accuracy']:.4f}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 62)
    print("  NEU Surface Defect — Entrenamiento Clasificador EfficientNet-B0")
    print("=" * 62)
    print(f"\n  Dispositivo : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU         : {torch.cuda.get_device_name(0)}")
    print(f"  Dataset     : {CLF_DIR}")

    if MODEL_PATH.exists():
        print(f"\n  AVISO: Se encontró un modelo en {MODEL_PATH}")
        resp = input("  ¿Desea reentrenar? (s/n): ").strip().lower()
        if resp != "s":
            print("  Entrenamiento cancelado. Cargando modelo existente.")
            exit(0)

    # Cargar datos
    print("\n[0/3] Cargando dataset")
    transforms  = get_transforms()
    dataloaders = load_dataloaders(transforms)
    criterion   = nn.CrossEntropyLoss()

    # Recuperar el orden real de clases desde ImageFolder
    real_class_names = ImageFolder(root=CLF_DIR / "train").classes

    # Paso 1: Estudio de hiperparámetros
    best_cfg    = hyperparameter_study(dataloaders)
    lr_opt      = best_cfg["lr"]
    dropout_opt = best_cfg["dropout"]

    # Paso 2: Fase 1 — Feature Extraction
    print("\n[2/3] Fase 1 — Feature Extraction (encoder congelado)")
    model     = build_model(dropout=dropout_opt)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr_opt
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p   = sum(p.numel() for p in model.parameters())
    print(f"  Parámetros entrenables: {trainable:,} / {total_p:,} "
          f"({100 * trainable / total_p:.1f}%)")

    model, history_p1 = train_model(
        model, dataloaders, optimizer, criterion, phase_name="fase1"
    )

    # Paso 3: Fase 2 — Fine-tuning
    print("\n[3/3] Fase 2 — Fine-tuning (descongelando últimos bloques)")
    unfreeze_top_layers(model, num_blocks=3)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR_FINETUNE
    )

    model, history_p2 = train_model(
        model, dataloaders, optimizer, criterion, phase_name="fase2"
    )

    # Guardar modelo
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\n  ✔  Modelo guardado en {MODEL_PATH}")

    # Visualizaciones y métricas
    print("\n  Generando visualizaciones...")
    plot_training_curves(history_p1, history_p2)
    plot_confusion_matrix(model, dataloaders["val"], real_class_names)

    t = time.strftime("%H:%M:%S")
    print(f"\n{'=' * 62}")
    print(f"  Entrenamiento completado a las {t}.")
    print(f"  Continúe con: python 3_entrenamiento_detector.py")
    print(f"{'=' * 62}")   