"""
1_preparacion_datos.py
-----------------------
Descarga, extracción y preprocesamiento del dataset NEU Surface Defect Database.
Convierte las anotaciones PASCAL VOC (XML) al formato requerido por YOLOv8 (TXT),
y verifica la integridad del dataset procesado.

Flujo:
    1. Descarga del dataset desde Kaggle
    2. Extracción del ZIP
    3. Conversión de anotaciones XML → YOLO TXT
    4. Verificación de integridad
    5. Re-particionado estratificado 70/15/15 SIN DATA LEAKAGE
       (el split se hace por grupo numérico, no aleatoriamente por imagen,
        para evitar que imágenes consecutivas con texturas similares queden
        en train y val al mismo tiempo)

Uso:
    python 1_preparacion_datos.py
"""

import os
import sys
import random
import subprocess
import zipfile
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path


# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────

KAGGLE_DATASET  = "kaustubhdikshit/neu-surface-defect-database"
ZIP_NAME        = "neu-surface-defect-database.zip"
RAW_DIR         = Path("data/raw")
PROCESSED_DIR   = Path("data/processed")

# Mapeo de nombres de clase a índice YOLO (orden alfabético consistente)
CLASS_MAP = {
    "crazing":        0,
    "inclusion":      1,
    "patches":        2,
    "pitted_surface": 3,
    "rolled-in_scale":4,
    "scratches":      5,
}

# Dimensiones originales de las imágenes NEU (200x200 px)
IMG_W = 200
IMG_H = 200

# Configuración del re-particionado estratificado 70/15/15
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_SEED   = 42

# Tamaño del grupo: cuántas imágenes consecutivas del mismo tipo se consideran
# un "grupo" a mantener juntas durante el split (evita leakage por vecindad).
# En el NEU-DET las imágenes están numeradas secuencialmente y las contiguas
# son visualmente muy parecidas. Agrupándolas de a GROUP_SIZE se garantiza
# que el modelo nunca vea en validación una imagen "casi idéntica" a una de train.
GROUP_SIZE = 5


# ─────────────────────────────────────────────
# 1. DESCARGA DEL DATASET
# ─────────────────────────────────────────────

def download_dataset():
    """Descarga el dataset desde Kaggle si no existe ya en data/raw."""
    zip_path = RAW_DIR / ZIP_NAME

    if zip_path.exists():
        print(f"  – Dataset ya descargado en {zip_path}, se omite descarga.")
        return zip_path

    print(f"  → Descargando dataset desde Kaggle")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    kaggle_exe = shutil.which("kaggle")

    if kaggle_exe is None:
        raise RuntimeError(
            "\nNo se encontró la CLI de Kaggle.\n"
            "Instale Kaggle con:\n"
            "    pip install kaggle\n\n"
            "Luego verifique con:\n"
            "    kaggle --version"
        )

    try:
        result = subprocess.run(
            [
                kaggle_exe,
                "datasets",
                "download",
                "-d",
                "kaustubhdikshit/neu-surface-defect-database",
                "-p",
                str(RAW_DIR),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception as e:
        raise RuntimeError(f"Error ejecutando Kaggle CLI: {e}")

    if result.returncode != 0:
        raise RuntimeError(f"Error descargando dataset:\n{result.stderr}")

    downloaded_zip = RAW_DIR / "neu-surface-defect-database.zip"

    if not downloaded_zip.exists():
        zips = list(RAW_DIR.glob("*.zip"))
        if len(zips) == 1:
            downloaded_zip = zips[0]
        else:
            raise RuntimeError(
                "La descarga terminó pero no se encontró ningún archivo ZIP."
            )

    print(f"  ✔ Descarga completada: {downloaded_zip}")
    return downloaded_zip


# ─────────────────────────────────────────────
# 2. EXTRACCIÓN DEL ZIP
# ─────────────────────────────────────────────

def extract_dataset(zip_path: Path) -> Path:
    """Extrae el ZIP del dataset en data/raw si no fue extraído previamente."""
    extract_dir = RAW_DIR / "NEU-DET"

    if extract_dir.exists():
        print(f"  – Dataset ya extraído en {extract_dir}, se omite extracción.")
        return extract_dir

    print(f"  → Extrayendo {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(RAW_DIR)

    print(f"  ✔  Extracción completada: {extract_dir}")
    return extract_dir


# ─────────────────────────────────────────────
# 3. CONVERSIÓN XML → YOLO TXT
# ─────────────────────────────────────────────

def convert_xml_to_yolo(xml_path: Path) -> list[str]:
    """
    Convierte un archivo de anotación PASCAL VOC (XML) al formato YOLO.

    Formato YOLO por línea:
        <class_id> <x_center> <y_center> <width> <height>
    Todos los valores normalizados en [0, 1] respecto a las dimensiones de la imagen.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    lines = []

    for obj in root.findall("object"):
        class_name = obj.find("name").text.strip().lower()

        if class_name not in CLASS_MAP:
            print(f"  ADVERTENCIA: Clase desconocida '{class_name}' en {xml_path.name}")
            continue

        class_id = CLASS_MAP[class_name]
        bbox     = obj.find("bndbox")

        xmin = float(bbox.find("xmin").text)
        ymin = float(bbox.find("ymin").text)
        xmax = float(bbox.find("xmax").text)
        ymax = float(bbox.find("ymax").text)

        x_center = ((xmin + xmax) / 2) / IMG_W
        y_center = ((ymin + ymax) / 2) / IMG_H
        width    = (xmax - xmin) / IMG_W
        height   = (ymax - ymin) / IMG_H

        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    return lines


def find_image(img_src_dir: Path, stem: str) -> Path | None:
    """
    Busca una imagen por nombre (stem) en la carpeta de imágenes,
    incluyendo subcarpetas por clase si existen.
    """
    for ext in [".jpg", ".bmp", ".png"]:
        candidate = img_src_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate

    for ext in [".jpg", ".bmp", ".png"]:
        matches = list(img_src_dir.glob(f"*/{stem}{ext}"))
        if matches:
            return matches[0]

    return None


def process_split(raw_split_dir: Path, split_name: str):
    """
    Procesa un split (train o val) del dataset:
    copia imágenes y convierte anotaciones XML a formato YOLO TXT.
    Las imágenes se copian a una carpeta plana (sin subcarpetas por clase),
    ya que el clasificador usará la estructura de subcarpetas creada por
    create_classifier_split() en el paso 5.
    """
    img_src_dir  = raw_split_dir / "images"
    ann_src_dir  = raw_split_dir / "annotations"
    img_dst_dir  = PROCESSED_DIR / "images" / split_name
    lbl_dst_dir  = PROCESSED_DIR / "labels" / split_name

    img_dst_dir.mkdir(parents=True, exist_ok=True)
    lbl_dst_dir.mkdir(parents=True, exist_ok=True)

    xml_files = list(ann_src_dir.glob("*.xml"))
    converted = 0
    skipped   = 0

    for xml_path in xml_files:
        stem      = xml_path.stem
        img_src   = find_image(img_src_dir, stem)
        label_dst = lbl_dst_dir / f"{stem}.txt"

        if img_src is None:
            print(f"  ADVERTENCIA: Imagen no encontrada para {xml_path.name}")
            skipped += 1
            continue

        img_dst = img_dst_dir / f"{stem}{img_src.suffix}"
        shutil.copy2(img_src, img_dst)

        yolo_lines = convert_xml_to_yolo(xml_path)
        with open(label_dst, "w") as f:
            f.write("\n".join(yolo_lines))

        converted += 1

    print(f"  ✔  [{split_name}] {converted} imágenes procesadas, {skipped} omitidas.")
    return converted


# ─────────────────────────────────────────────
# 4. VERIFICACIÓN DE INTEGRIDAD
# ─────────────────────────────────────────────

def verify_dataset():
    """
    Verifica que cada imagen en el directorio procesado tiene su archivo
    de etiqueta correspondiente y que ningún archivo de etiqueta está vacío.
    """
    print("\n  Verificando integridad del dataset procesado...")
    issues = 0

    for split in ["train", "val"]:
        img_dir = PROCESSED_DIR / "images" / split
        lbl_dir = PROCESSED_DIR / "labels" / split

        if not img_dir.exists():
            continue

        images = list(img_dir.glob("*.jpg"))
        for img_path in images:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"

            if not lbl_path.exists():
                print(f"  ERROR: Sin etiqueta para {img_path.name} [{split}]")
                issues += 1
            elif lbl_path.stat().st_size == 0:
                print(f"  ADVERTENCIA: Etiqueta vacía para {img_path.name} [{split}]")
                issues += 1

    if issues == 0:
        print("  ✔  Sin problemas de integridad detectados.")
    else:
        print(f"  ⚠  Se encontraron {issues} problema(s) de integridad.")


# ─────────────────────────────────────────────
# 5. REPORTE DEL DATASET
# ─────────────────────────────────────────────

def print_report():
    """Imprime un resumen del dataset procesado: conteo por split y por clase."""
    print("\n  ── Reporte del dataset procesado ──")

    for split in ["train", "val"]:
        lbl_dir    = PROCESSED_DIR / "labels" / split
        if not lbl_dir.exists():
            continue
        class_count = {name: 0 for name in CLASS_MAP}
        total       = 0

        for lbl_path in lbl_dir.glob("*.txt"):
            with open(lbl_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        class_id = int(line.split()[0])
                        class_name = list(CLASS_MAP.keys())[class_id]
                        class_count[class_name] += 1
                        total += 1

        print(f"\n  [{split}] — {total} anotaciones totales")
        for name, count in class_count.items():
            bar = "█" * (count // 10)
            print(f"    {name:<20} {count:>4}  {bar}")


# ─────────────────────────────────────────────
# 6. RE-PARTICIONADO 70/15/15 SIN DATA LEAKAGE
# ─────────────────────────────────────────────

def get_class_from_filename(stem: str) -> str | None:
    """
    Determina la clase de una imagen NEU a partir del prefijo de su nombre.
    Los archivos siguen la convención <clase>_<id>.jpg
    """
    for class_name in sorted(CLASS_MAP.keys(), key=len, reverse=True):
        if stem.startswith(class_name):
            return class_name
    return None


def get_sample_index(stem: str, class_name: str) -> int | None:
    """
    Extrae el índice numérico del nombre de archivo NEU.
    Ejemplo: 'crazing_42' → 42
    """
    suffix = stem[len(class_name):]
    suffix = suffix.lstrip("_- ")
    try:
        return int(suffix)
    except ValueError:
        return None


def consolidate_pool() -> dict:
    """
    Consolida los splits train y val producidos por process_split() en un
    pool único, agrupando por clase.
    Retorna:
        Diccionario {clase: [lista de tuplas (img_path, lbl_path, sample_idx)]}.
    """
    pool = defaultdict(list)

    for split in ["train", "val"]:
        img_dir = PROCESSED_DIR / "images" / split
        lbl_dir = PROCESSED_DIR / "labels" / split

        if not img_dir.exists():
            continue

        # Buscar todas las extensiones válidas (NEU-DET usa .bmp originalmente)
        img_extensions = [".jpg", ".jpeg", ".bmp", ".png"]
        img_files = []
        for ext in img_extensions:
            img_files.extend(img_dir.glob(f"*{ext}"))

        for img_path in img_files:
            stem      = img_path.stem
            cls       = get_class_from_filename(stem)
            lbl_path  = lbl_dir / f"{stem}.txt"
            idx       = get_sample_index(stem, cls) if cls else None

            if cls is None:
                print(f"  ADVERTENCIA: clase no identificada para {img_path.name}")
                continue
            if not lbl_path.exists():
                print(f"  ADVERTENCIA: sin etiqueta para {img_path.name}")
                continue

            pool[cls].append((img_path, lbl_path, idx if idx is not None else 0))

    return pool


def group_aware_split(pool: dict, ratios: dict, seed: int, group_size: int) -> dict:
    """
    Particionado estratificado por GRUPOS de imágenes para evitar data leakage.

    Estrategia anti-leakage:
        Las imágenes NEU están numeradas secuencialmente. Las imágenes contiguas
        comparten condiciones de captura y son visualmente muy similares, lo que
        provoca que un split puramente aleatorio ponga "casi-duplicados" en train
        y val. Esta función agrupa las imágenes de GROUP_SIZE en GROUP_SIZE por
        su índice numérico y aplica el split a nivel de GRUPO, no de imagen.
        Así, si la imagen crazing_1 va a train, también van crazing_2..5 (mismo grupo).

    Parámetros:
        pool:       Pool consolidado por clase.
        ratios:     Proporciones por split.
        seed:       Semilla de reproducibilidad.
        group_size: Cuántas imágenes consecutivas forman un grupo.

    Retorna:
        Diccionario {split: [lista de tuplas (img_path, lbl_path)]}.
    """
    rng    = random.Random(seed)
    splits = {s: [] for s in ratios}

    print(f"\n  Split por grupos de {group_size} imágenes (anti-leakage):")

    for cls, items in pool.items():
        # Ordenar por índice numérico para agrupar imágenes contiguas
        items_sorted = sorted(items, key=lambda x: x[2])

        # Construir grupos de group_size imágenes
        groups = []
        for i in range(0, len(items_sorted), group_size):
            group = [(img, lbl) for img, lbl, _ in items_sorted[i:i + group_size]]
            groups.append(group)

        # Mezclar los GRUPOS (no las imágenes individuales)
        rng.shuffle(groups)

        n_groups = len(groups)
        n_train  = int(n_groups * ratios["train"])
        n_val    = int(n_groups * ratios["val"])
        # Test recibe el remanente

        train_groups = groups[:n_train]
        val_groups   = groups[n_train:n_train + n_val]
        test_groups  = groups[n_train + n_val:]

        for group in train_groups:
            splits["train"].extend(group)
        for group in val_groups:
            splits["val"].extend(group)
        for group in test_groups:
            splits["test"].extend(group)

        print(
            f"    {cls:<20} {len(items_sorted):>3} imgs → "
            f"train={sum(len(g) for g in train_groups):>3} | "
            f"val={sum(len(g) for g in val_groups):>3} | "
            f"test={sum(len(g) for g in test_groups):>3}"
        )

    return splits


def _force_remove(func, path, _):
    """Quita el atributo de solo lectura y reintenta al borrar en Windows."""
    import stat
    os.chmod(path, stat.S_IWRITE)
    func(path)


def create_classifier_split():
    """
    Re-particiona el dataset en train/val/test (70/15/15) usando el método
    anti-leakage por grupos numéricos.

    Además de la estructura YOLO (images/ labels/), genera la estructura
    de subcarpetas por clase requerida por ImageFolder de PyTorch:

        data/processed/clf/
            train/
                crazing/
                inclusion/
                ...
            val/
                crazing/
                ...
            test/
                crazing/
                ...
    """
    clf_dir = PROCESSED_DIR / "clf"

    if clf_dir.exists() and len(list(clf_dir.rglob("*.jpg"))) > 0:
        print(f"  – Split clasificador ya presente en {clf_dir}, se omite.")
        return

    print("  → Re-particionado estratificado 70/15/15 (anti-leakage)...")

    # Respaldo del procesado original
    backup_dir = PROCESSED_DIR.parent / "processed_v1"
    if not backup_dir.exists():
        print(f"  → Generando respaldo en {backup_dir}")
        shutil.copytree(PROCESSED_DIR, backup_dir)

    # Pool consolidado con índices numéricos
    pool = consolidate_pool()
    total = sum(len(v) for v in pool.values())
    print(f"  → Pool consolidado: {total} imágenes")

    # Split por grupos
    splits = group_aware_split(pool, SPLIT_RATIOS, SPLIT_SEED, GROUP_SIZE)

    # ── Estructura YOLO (images/ labels/) ──
    temp_root = PROCESSED_DIR.parent / "processed_tmp"
    if temp_root.exists():
        shutil.rmtree(temp_root, onerror=_force_remove)

    for split_name in ["train", "val", "test"]:
        img_dst = temp_root / "images" / split_name
        lbl_dst = temp_root / "labels" / split_name
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        copied  = 0
        missing = 0

        for img_src, lbl_src in splits[split_name]:
            if not img_src.exists():
                missing += 1
                continue
            if not lbl_src.exists():
                missing += 1
                continue
            shutil.copy2(img_src, img_dst / img_src.name)
            shutil.copy2(lbl_src, lbl_dst / lbl_src.name)
            copied += 1

        print(f"  ✔ YOLO [{split_name:<5}] {copied} copiados, {missing} omitidos")

    # Reemplazar directorio processed con la nueva estructura YOLO
    shutil.rmtree(PROCESSED_DIR, onerror=_force_remove)
    shutil.move(str(temp_root), str(PROCESSED_DIR))

    # ── Estructura ImageFolder (clf/) ──
    # PyTorch ImageFolder requiere subcarpetas por clase.
    # IMPORTANTE: las rutas en `splits` apuntaban a processed_tmp, que ya fue
    # movido a processed/. Se re-derivan las rutas desde el nuevo destino.
    clf_dir.mkdir(parents=True, exist_ok=True)

    for split_name in ["train", "val", "test"]:
        for cls_name in CLASS_MAP.keys():
            (clf_dir / split_name / cls_name).mkdir(parents=True, exist_ok=True)

        copied  = 0
        missing = 0

        for img_src_old, lbl_src_old in splits[split_name]:
            # Re-derivar ruta desde el directorio processed/ ya consolidado
            img_src = PROCESSED_DIR / "images" / split_name / img_src_old.name
            if not img_src.exists():
                missing += 1
                continue
            cls = get_class_from_filename(img_src.stem)
            if cls is None:
                missing += 1
                continue
            dst = clf_dir / split_name / cls / img_src.name
            shutil.copy2(img_src, dst)
            copied += 1

        print(f"  ✔ CLF  [{split_name:<5}] {copied} copiados, {missing} omitidos")

    print(f"\n  ✔ Estructura ImageFolder generada en {clf_dir}")


def print_split_report():
    """Reporte por clase del split 70/15/15 generado (estructura clf/)."""
    print("\n  ── Reporte del split 70/15/15 (clasificador) ──")

    clf_dir = PROCESSED_DIR / "clf"
    if not clf_dir.exists():
        print("  (estructura clf/ no encontrada)")
        return

    for split in ["train", "val", "test"]:
        split_dir = clf_dir / split
        if not split_dir.exists():
            continue
        class_count = defaultdict(int)
        total = 0
        for cls in CLASS_MAP.keys():
            cls_dir = split_dir / cls
            if cls_dir.exists():
                img_exts = ["*.jpg", "*.jpeg", "*.bmp", "*.png"]
                n = sum(len(list(cls_dir.glob(ext))) for ext in img_exts)
                class_count[cls] = n
                total += n
        print(f"\n  [{split}] — {total} imágenes")
        for cls in CLASS_MAP.keys():
            print(f"    {cls:<20} {class_count[cls]:>4}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  NEU Surface Defect — Preparación de Datos")
    print("=" * 55)

    # Paso 1: Descarga
    print("\n[1/5] Descarga del dataset")
    try:
        zip_path = download_dataset()
    except RuntimeError as exc:
        print(f"\n  ERROR: {exc}")
        print("  - Asegúrese de haber instalado y configurado la CLI de Kaggle.")
        print("  - Coloque kaggle.json en ~/.kaggle o use `kaggle config`.")
        sys.exit(1)

    # Paso 2: Extracción
    print("\n[2/5] Extracción del dataset")
    extract_dir = extract_dataset(zip_path)

    # Paso 3: Conversión de anotaciones por split
    print("\n[3/5] Conversión de anotaciones XML → YOLO")

    splits_raw = {
        "train": extract_dir / "train",
        "val":   extract_dir / "valid",
    }

    total_converted = 0
    for split_name, split_path in splits_raw.items():
        if not split_path.exists():
            alt = extract_dir / "validation"
            if alt.exists():
                split_path = alt
            else:
                print(f"  ADVERTENCIA: Carpeta '{split_path}' no encontrada, se omite.")
                continue
        total_converted += process_split(split_path, split_name)

    # Paso 4: Verificación de integridad
    print("\n[4/5] Verificación de integridad")
    verify_dataset()
    print_report()

    # Paso 5: Re-particionado anti-leakage + estructura ImageFolder
    print("\n[5/5] Re-particionado estratificado 70/15/15 (anti-leakage)")
    create_classifier_split()
    print_split_report()

    print("\n" + "=" * 55)
    print(f"  Preparación completada. {total_converted} imágenes procesadas.")
    print("  Splits generados: train (70%) / val (15%) / test (15%)")
    print("  YOLO   : data/processed/images/ + data/processed/labels/")
    print("  CLF    : data/processed/clf/  (ImageFolder por clase)")
    print("  Puede continuar con: python 2_entrenamiento_clasificador.py")
    print("=" * 55)