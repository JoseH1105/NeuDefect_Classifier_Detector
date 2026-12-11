"""
ejecutar_todo.py
----------------
Orquestador del pipeline completo del proyecto NEU Surface Defect Detection,
diseñado para ejecutarse en una sola sesión sin intervención del usuario.

Asume que el detector YOLOv8s ya fue entrenado previamente y que
data/processed/ contiene el split 70/15/15 generado por 1_preparacion_datos.py.

Secuencia de ejecución:
    1. 1b_analisis_dataset.py            — pHash, outliers, estadísticas
    2. 2_entrenamiento_clasificador.py   — EfficientNet-B0 + grid 3x3
    3. 4_validacion.py                   — métricas dual val/test
    4. 4b_kfold_validacion.py            — k-fold + Wilson IC
    5. 4c_evaluacion_externa.py          — OOD (omite si no hay imágenes)
    6. 6_segmentacion_pseudomascaras.py  — GrabCut sobre bboxes

El script:
    - Redirige toda la salida a un log con timestamp.
    - Continúa con el siguiente paso aunque uno falle (los pasos son
      mayormente independientes; sólo el clasificador es prerequisito
      del resto).
    - Imprime un resumen final con tiempos y estado por paso.

Uso:
    python ejecutar_todo.py
    nohup python ejecutar_todo.py &      # Linux/Mac, modo desatendido
    python ejecutar_todo.py > log.txt 2>&1   # Redirigir stdout/stderr a archivo

Si el detector NO ha sido entrenado todavía, ejecute primero:
    python 3_entrenamiento_detector.py
"""

import sys
import time
import subprocess
from pathlib import Path
from datetime import datetime, timedelta


PROJECT_ROOT = Path(__file__).resolve().parent
LOG_DIR      = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

TIMESTAMP    = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE     = LOG_DIR / f"ejecucion_{TIMESTAMP}.log"

# Pasos del pipeline. Cada entrada:
#   - name        : nombre legible para el log
#   - script      : archivo .py a ejecutar
#   - stdin_input : entrada que se pasa al proceso (para responder prompts)
#   - critical    : si True y falla, se aborta el pipeline; si False, se continúa
PIPELINE = [
    {
        "name":        "Análisis cuantitativo del dataset",
        "script":      "1b_analisis_dataset.py",
        "stdin_input": None,
        "critical":    False,
    },
    {
        # 's\n' responde 'sí' al prompt de reentrenamiento si encuentra un
        # modelo previo (el script lo pregunta interactivamente).
        "name":        "Entrenamiento clasificador EfficientNet-B0",
        "script":      "2_entrenamiento_clasificador.py",
        "stdin_input": "s\n",
        "critical":    True,
    },
    {
        "name":        "Validación dual val/test",
        "script":      "4_validacion.py",
        "stdin_input": None,
        "critical":    False,
    },
    {
        "name":        "K-Fold cross-validation + Wilson IC",
        "script":      "4b_kfold_validacion.py",
        "stdin_input": None,
        "critical":    False,
    },
    {
        "name":        "Evaluación externa (OOD)",
        "script":      "4c_evaluacion_externa.py",
        "stdin_input": None,
        "critical":    False,
    },
    {
        "name":        "Segmentación por pseudo-máscaras (GrabCut)",
        "script":      "6_segmentacion_pseudomascaras.py",
        "stdin_input": None,
        "critical":    False,
    },
]


# ─────────────────────────────────────────────
# UTILIDADES DE LOGGING
# ─────────────────────────────────────────────

class Tee:
    """
    Duplica la escritura entre stdout y un archivo de log.
    Permite ver la ejecución en tiempo real mientras se persiste a disco.
    """
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def banner(text: str, char: str = "=", width: int = 70):
    """Imprime un banner separador con el texto centrado."""
    print(char * width)
    print(f"  {text}")
    print(char * width)


def fmt_duration(seconds: float) -> str:
    """Formato humano para una duración: '1h 23m 45s'."""
    td    = timedelta(seconds=int(seconds))
    hours, remainder = divmod(td.seconds, 3600)
    minutes, secs    = divmod(remainder, 60)
    if td.days > 0:
        return f"{td.days}d {hours}h {minutes}m {secs}s"
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    if minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


# ─────────────────────────────────────────────
# EJECUCIÓN DE UN PASO
# ─────────────────────────────────────────────

def run_step(step: dict, idx: int, total: int) -> dict:
    """
    Ejecuta un paso del pipeline como subproceso Python, capturando salida
    y midiendo tiempo. Retorna un dict con el resultado.

    El stdout/stderr del subproceso se muestra en tiempo real para que
    pueda monitorearse el progreso de los entrenamientos. Si el script
    requiere input interactivo (caso del entrenamiento que pregunta si
    reentrenar), se inyecta a través de stdin_input.
    """
    script_path = PROJECT_ROOT / step["script"]
    if not script_path.exists():
        return {
            "name":     step["name"],
            "script":   step["script"],
            "status":   "MISSING",
            "duration": 0,
            "error":    f"Script no encontrado: {script_path}",
        }

    banner(f"PASO {idx}/{total}: {step['name']}", char="─")
    print(f"  Script  : {step['script']}")
    print(f"  Inicio  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    t0 = time.time()

    try:
        # Popen permite hacer streaming en tiempo real del output, lo cual
        # es esencial para entrenamientos largos donde queremos ver progreso.
        proc = subprocess.Popen(
            [sys.executable, "-u", str(script_path)],   # -u: unbuffered stdout
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.PIPE if step["stdin_input"] else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        # Inyectar input si corresponde
        if step["stdin_input"]:
            proc.stdin.write(step["stdin_input"])
            proc.stdin.close()

        # Stream del output línea por línea
        for line in proc.stdout:
            print(line, end="")

        proc.wait()
        duration = time.time() - t0

        if proc.returncode == 0:
            status = "OK"
            error  = None
        else:
            status = "FAIL"
            error  = f"Código de salida: {proc.returncode}"

    except Exception as e:
        duration = time.time() - t0
        status   = "ERROR"
        error    = str(e)

    print()
    print(f"  Fin     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Duración: {fmt_duration(duration)}")
    print(f"  Estado  : {status}")
    if error:
        print(f"  Error   : {error}")
    print()

    return {
        "name":     step["name"],
        "script":   step["script"],
        "status":   status,
        "duration": duration,
        "error":    error,
        "critical": step["critical"],
    }


# ─────────────────────────────────────────────
# VERIFICACIONES PREVIAS
# ─────────────────────────────────────────────

def check_prerequisites():
    """
    Verifica que los archivos necesarios existen antes de empezar.
    Imprime advertencias pero no aborta, salvo casos críticos.
    """
    print("\nVerificando requisitos previos...\n")

    issues = []

    # 1. Detector entrenado
    det_path = PROJECT_ROOT.parent / "models/detector/best.pt"
    if not det_path.exists():
        issues.append("CRÍTICO: No existe models/detector/best.pt. "
                      "Entrene el detector antes de continuar.")
    else:
        size_mb = det_path.stat().st_size / (1024 * 1024)
        print(f"  ✔  Detector entrenado: {det_path.name} ({size_mb:.1f} MB)")

    # 2. Dataset procesado con estructura clf/
    clf_train = PROJECT_ROOT / "data/processed/clf/train"
    if not clf_train.exists() or not any(clf_train.iterdir()):
        issues.append("CRÍTICO: No existe data/processed/clf/train/. "
                      "Ejecute primero 1_preparacion_datos.py.")
    else:
        n_classes = sum(1 for d in clf_train.iterdir() if d.is_dir())
        print(f"  ✔  Dataset clf/: {n_classes} subcarpetas en train")

    # 3. Estructura YOLO para segmentación
    yolo_val = PROJECT_ROOT / "data/processed/images/val"
    if not yolo_val.exists() or not any(yolo_val.glob("*.jpg")):
        issues.append("ADVERTENCIA: No existe data/processed/images/val con imágenes. "
                      "La segmentación no podrá ejecutarse.")
    else:
        n_imgs = len(list(yolo_val.glob("*.jpg")))
        print(f"  ✔  Estructura YOLO val/: {n_imgs} imágenes")

    # 4. Carpeta de imágenes externas (no crítica)
    external_dir = PROJECT_ROOT / "data/external"
    if external_dir.exists():
        n_ext = sum(1 for _ in external_dir.rglob("*")
                    if _.is_file() and _.suffix.lower() in
                    {".jpg", ".jpeg", ".png", ".bmp"})
        if n_ext > 0:
            print(f"  ✔  Imágenes externas: {n_ext} archivos en data/external/")
        else:
            print(f"  – data/external/ vacío. 4c_evaluacion_externa.py se omitirá.")
    else:
        print(f"  – data/external/ no existe. 4c_evaluacion_externa.py se omitirá.")

    print()

    critical = [i for i in issues if i.startswith("CRÍTICO")]
    if critical:
        print("Problemas críticos detectados:\n")
        for issue in critical:
            print(f"  ✗  {issue}")
        print("\nAborte el pipeline. Resuelva los problemas y vuelva a intentar.")
        return False

    warnings = [i for i in issues if not i.startswith("CRÍTICO")]
    for w in warnings:
        print(f"  ⚠  {w}")

    return True


# ─────────────────────────────────────────────
# RESUMEN FINAL
# ─────────────────────────────────────────────

def print_summary(results: list[dict], total_time: float):
    """Imprime un resumen tabulado con el estado de cada paso."""
    print()
    banner("RESUMEN DE EJECUCIÓN", char="=")
    print()
    print(f"  {'Paso':<48} {'Estado':>8} {'Tiempo':>12}")
    print(f"  {'-'*48} {'-'*8} {'-'*12}")

    for r in results:
        icon = {
            "OK":      "✔",
            "FAIL":    "✗",
            "ERROR":   "✗",
            "MISSING": "?",
            "SKIPPED": "–",
        }.get(r["status"], " ")
        print(f"  {icon} {r['name']:<46} {r['status']:>8} "
              f"{fmt_duration(r['duration']):>12}")

    print(f"  {'-'*48} {'-'*8} {'-'*12}")
    print(f"  {'TIEMPO TOTAL':<48} {'':>8} {fmt_duration(total_time):>12}")
    print()

    # Pasos fallidos detalle
    failed = [r for r in results if r["status"] not in ("OK", "SKIPPED")]
    if failed:
        print("  Pasos con problemas:")
        for r in failed:
            print(f"    – {r['name']}: {r['error']}")
        print()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    # Redirigir stdout a tee (consola + archivo de log)
    log_handle  = open(LOG_FILE, "w", encoding="utf-8", buffering=1)
    original_stdout = sys.stdout
    sys.stdout  = Tee(original_stdout, log_handle)

    try:
        banner("NEU Surface Defect — Pipeline Completo", char="=")
        print(f"  Inicio        : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Log persistido: {LOG_FILE}")
        print(f"  Pasos totales : {len(PIPELINE)}")
        print()

        if not check_prerequisites():
            return 1

        pipeline_t0 = time.time()
        results     = []

        for i, step in enumerate(PIPELINE, start=1):
            result = run_step(step, i, len(PIPELINE))
            results.append(result)

            # Si un paso crítico falla, abortar el resto
            if result["status"] != "OK" and step["critical"]:
                print(f"\n  Paso crítico falló. Abortando el resto del pipeline.\n")
                # Marcar los pasos restantes como SKIPPED
                for skipped_step in PIPELINE[i:]:
                    results.append({
                        "name":     skipped_step["name"],
                        "script":   skipped_step["script"],
                        "status":   "SKIPPED",
                        "duration": 0,
                        "error":    "Saltado por fallo en paso crítico previo",
                    })
                break

        total_time = time.time() - pipeline_t0
        print_summary(results, total_time)

        # Código de salida: 0 si todos OK, 1 si hubo fallos
        return 0 if all(r["status"] == "OK" for r in results) else 1

    finally:
        sys.stdout = original_stdout
        log_handle.close()
        print(f"\nLog guardado en: {LOG_FILE}")


if __name__ == "__main__":
    sys.exit(main())
