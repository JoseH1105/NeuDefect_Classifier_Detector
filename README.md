# 🔬 NEU Surface Defect Inspector

Aplicación de visión por computadora que **clasifica y localiza defectos superficiales en láminas de acero**. Se sube una imagen, dos redes neuronales la analizan y la app muestra qué defecto es, dónde está y si ambas redes coinciden.

Proyecto de suficiencia del curso de Inteligencia Artificial.

![Resultado de un análisis en la app](docs/img/interfaz_resultado.png)

| | Modelo | Resultado principal |
|---|---|---|
| **Clasificador** | EfficientNet-B0 | **99,63 % de accuracy** en test (269 de 270 imágenes) |
| **Detector** | YOLOv8s | **mAP@50 de 0,733** en validación |

## Contenido

- [Ejecutar la app](#ejecutar-la-app)
- [Cómo funciona](#cómo-funciona)
- [Detecciones reales](#detecciones-reales)
- [Resultados](#resultados)
- [Limitaciones](#limitaciones)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Entrenamiento](#entrenamiento)

## Ejecutar la app

Los dos modelos entrenados vienen incluidos: no hace falta entrenar ni descargar el dataset.

### Windows

1. Instala [Python](https://www.python.org/downloads/) 3.10, 3.11, 3.12 o 3.13.
2. Descarga el repositorio: **Code → Download ZIP** y descomprímelo, o bien:
   ```bash
   git clone https://github.com/JoseH1105/NeuDefect_Classifier_Detector.git
   ```
3. Haz doble clic en **`Abrir_App.bat`**.

La primera vez instala las dependencias en una carpeta `.venv`, lo que puede tardar varios minutos: con GPU NVIDIA descarga unos 3 GB. Después, la app se abre en `http://localhost:7860`. Para cerrarla, cierra la ventana negra.

### Linux, macOS o instalación manual

```bash
python3 -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

La app usa la GPU si PyTorch la detecta; si no, usa la CPU.

## Cómo funciona

![Pantalla inicial de la app](docs/img/interfaz_inicio.png)

1. **Carga una imagen**: arrástrala, súbela, pégala o elige uno de los ejemplos incluidos.
2. **Ajusta el umbral de confianza** si lo necesitas. Con un valor bajo el detector marca más regiones, pero se equivoca más. El valor por defecto es 0,40.
3. **Pulsa «Analizar imagen»**.

La app ejecuta tres etapas:

```mermaid
flowchart LR
    A[Imagen] --> B["1. Clasificación<br/>EfficientNet-B0"]
    A --> C["2. Detección<br/>YOLOv8s"]
    B -->|clase y probabilidades| D["3. Coherencia"]
    C -->|regiones y confianza| D
    D --> E[Resultado]
```

| Etapa | Qué hace | Qué muestra |
|---|---|---|
| **1. Clasificación** | Decide cuál de los seis defectos aparece en la imagen | Clase, confianza y gráfico de probabilidades |
| **2. Detección** | Localiza cada región defectuosa | Imagen con recuadros, confianza y coordenadas |
| **3. Coherencia** | Compara la respuesta de ambas redes | Uno de los tres avisos siguientes |

- ✅ **Coinciden**: alguna región detectada es de la clase que dio el clasificador.
- ❌ **Discrepancia**: el detector encontró solo defectos de otras clases. Conviene revisar la imagen.
- ⚠️ **Sin región**: el clasificador dio una clase, pero el detector no localizó nada.

### Defectos que reconoce

| Clase | Descripción |
|---|---|
| `crazing` | Red de microfisuras superficiales |
| `inclusion` | Partículas extrañas incrustadas durante el laminado |
| `patches` | Manchas o zonas de textura irregular |
| `pitted_surface` | Cavidades o picaduras puntuales |
| `rolled-in_scale` | Óxido o cascarilla incrustada en caliente |
| `scratches` | Rayaduras lineales por fricción |

## Detecciones reales

Salidas de la app con el umbral por defecto. El clasificador no vio estas imágenes al entrenar; el detector pudo haber visto algunas, así que ilustran el funcionamiento y no miden su precisión. Están en [`ejemplos/`](ejemplos/) para que puedas repetirlas.

| `crazing` | `inclusion` | `patches` |
|:---:|:---:|:---:|
| ![crazing](docs/img/detecciones/crazing.png) | ![inclusion](docs/img/detecciones/inclusion.png) | ![patches](docs/img/detecciones/patches.png) |
| Clasificador: 99,5 % | Clasificador: 86,4 % | Clasificador: 99,9 % |
| **`pitted_surface`** | **`rolled-in_scale`** | **`scratches`** |
| ![pitted_surface](docs/img/detecciones/pitted_surface.png) | ![rolled-in_scale](docs/img/detecciones/rolled-in_scale.png) | ![scratches](docs/img/detecciones/scratches.png) |
| Clasificador: 98,9 % | Clasificador: 99,0 % | Clasificador: 99,6 % |

<details>
<summary><b>Ver otro análisis completo en la interfaz</b></summary>

![Análisis de una rayadura en la app](docs/img/interfaz_scratches.png)

</details>

### Un caso difícil

<img src="docs/img/detecciones/caso_dificil.png" width="320" alt="Imagen con rayaduras e inclusiones detectadas">

Es el **único error del clasificador en las 270 imágenes de test**. La etiqueta real es `scratches`, pero respondió `inclusion` con solo un 53 % de confianza. El detector sí marcó las dos rayaduras, aunque también propuso dos inclusiones. Como una de ellas coincide con el clasificador, la app indica ✅: la coherencia ayuda a detectar fallos, pero no garantiza que la respuesta sea correcta.

## Resultados

Los modelos usan [NEU Surface Defect Database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database): 1.800 imágenes de 200×200 píxeles, 300 por clase.

### Clasificador: EfficientNet-B0

| Métrica | Valor |
|---|---|
| **Accuracy en test** (270 imágenes no vistas) | **99,63 %** |
| F1 macro en test | 0,9963 |
| Accuracy en validación cruzada de 5 particiones* | 98,30 % ± 0,76 % |
| Parámetros | 4,0 millones |

\* Con el encoder congelado, una versión más simple que el modelo final. Muestra que el resultado no depende de una partición afortunada.

| Clase | Precisión | Recall | F1 | Imágenes |
|---|---:|---:|---:|---:|
| `crazing` | 1,000 | 1,000 | 1,000 | 45 |
| `inclusion` | 0,978 | 1,000 | 0,989 | 45 |
| `patches` | 1,000 | 1,000 | 1,000 | 45 |
| `pitted_surface` | 1,000 | 1,000 | 1,000 | 45 |
| `rolled-in_scale` | 1,000 | 1,000 | 1,000 | 45 |
| `scratches` | 1,000 | 0,978 | 0,989 | 45 |

Los datos se dividieron en 70 % entrenamiento, 15 % validación y 15 % test, manteniendo juntas las imágenes consecutivas para que las casi idénticas no quedaran repartidas. `inclusion` y `scratches` son las clases que más se confunden, también en la validación cruzada (F1 de 0,96 en ambas).

![Curvas de entrenamiento del clasificador](entrenamiento/results/classifier/curvas_entrenamiento.png)

### Detector: YOLOv8s

| Métrica (validación) | Valor |
|---|---|
| **mAP@50** | **0,733** |
| mAP@50-95 | 0,42 |
| Precisión | 0,72 |
| Recall | 0,69 |
| Parámetros | 11,1 millones |

| Clase | AP@50 | Lectura |
|---|---:|---|
| `scratches` | 0,957 | Excelente |
| `patches` | 0,920 | Excelente |
| `inclusion` | 0,825 | Bueno |
| `pitted_surface` | 0,749 | Aceptable |
| `rolled-in_scale` | 0,527 | Débil |
| `crazing` | 0,417 | Débil |

Detecta bien los defectos de bordes definidos. Le cuestan `crazing` y `rolled-in_scale`, que son texturas difusas sin un límite claro. La matriz de confusión lo confirma: casi nunca confunde una clase con otra; su fallo habitual es **no marcar** la región (44 % de las de `crazing`).

| Curva precisión-recall | Matriz de confusión |
|:---:|:---:|
| ![Curva precisión-recall](entrenamiento/results/detector/BoxPR_curve.png) | ![Matriz de confusión](entrenamiento/results/detector/confusion_matrix_normalized.png) |

### Velocidad

Unos **14 ms por imagen** entre ambas redes (7,3 ms el clasificador y 6,6 ms el detector) en una NVIDIA RTX 5060, sin contar la interfaz.

<details>
<summary><b>¿Qué significa cada métrica?</b></summary>

- **Accuracy**: porcentaje de imágenes clasificadas correctamente.
- **Precisión**: de lo que el modelo señaló, cuánto era correcto.
- **Recall**: de los defectos que había, cuántos encontró.
- **F1**: equilibrio entre precisión y recall; 1 es perfecto.
- **IoU**: cuánto se solapan el recuadro predicho y el real.
- **mAP@50**: calidad media de la detección, dando por bueno un recuadro con IoU de al menos 0,50.
- **mAP@50-95**: lo mismo, pero promediando exigencias de IoU de 0,50 a 0,95. Mide lo ajustados que son los recuadros.

</details>

## Limitaciones

- **Siempre responde uno de los seis defectos.** No existe la clase «sin defecto»: ante una lámina sana o una foto cualquiera, también elegirá una.
- **Pierde rendimiento fuera de NEU.** En 1.297 imágenes externas, el detector no encontró nada en el 24 %. Como no estaban etiquetadas, no se puede calcular su accuracy.
- **Las métricas del detector son de validación, no de test.** El mismo conjunto sirvió para elegir la mejor versión del modelo, así que pueden ser algo optimistas. Volver a evaluarlo con las divisiones actuales da cerca de 0,90, pero no es válido: se entrenó con una división anterior y ya vio muchas de esas imágenes.
- **Es un proyecto académico**, no un sistema de control de calidad certificado.

## Estructura del repositorio

```
├── Abrir_App.bat          ← Doble clic para usar la app (Windows)
├── Instalar.bat           ← Instala las dependencias
├── app.py                 ← La aplicación
├── requirements.txt
├── models/
│   ├── classifier/        ← efficientnet_b0_neu.pth
│   └── detector/          ← best.pt (YOLOv8s)
├── ejemplos/              ← Una imagen de prueba por clase
├── docs/img/              ← Imágenes de este README
└── entrenamiento/         ← Código y resultados del entrenamiento (consulta)
```

## Entrenamiento

Todo el proceso, desde preparar los datos hasta validar los modelos, está en [`entrenamiento/`](entrenamiento/). **No es necesario para usar la app.**
