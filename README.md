[English](README.en.md)

# Detector de defectos en acero

Esta app recibe la foto de una lámina de acero, identifica el tipo de defecto y marca dónde está. Usa dos redes neuronales y avisa cuando no se ponen de acuerdo. Es el proyecto de suficiencia del curso de Inteligencia Artificial.

![Resultado de un análisis en la app](docs/img/interfaz_resultado.png)

| Tarea | Modelo | Resultado |
|---|---|---|
| Clasificar el defecto | EfficientNet-B0 | 99,63 % de accuracy en test (269 de 270 imágenes) |
| Localizarlo | YOLOv8s | mAP@50 de 0,733 en validación |

## Instalación

Los modelos entrenados ya están en el repositorio, así que no necesitas el dataset.

### Windows

1. Instala [Python](https://www.python.org/downloads/) 3.10, 3.11, 3.12 o 3.13.
2. Descarga el repositorio desde **Code > Download ZIP** y descomprímelo, o clónalo:
   ```bash
   git clone https://github.com/JoseH1105/NeuDefect_Classifier_Detector.git
   ```
3. Haz doble clic en `Abrir_App.bat`.

La primera vez tarda varios minutos porque instala las dependencias en la carpeta `.venv` (unos 3 GB si tienes una GPU NVIDIA). Al terminar abre la app en `http://localhost:7860`. Para cerrarla, cierra la ventana negra.

### Linux y macOS

Estos pasos también sirven para instalarla a mano en Windows.

```bash
python3 -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Si PyTorch no detecta una GPU, la app trabaja con la CPU.

## Uso

![Pantalla inicial de la app](docs/img/interfaz_inicio.png)

Arrastra, sube o pega una imagen, o elige uno de los ejemplos. Después pulsa **Analizar imagen**.

El clasificador elige uno de los seis defectos y muestra la probabilidad de cada uno. El detector busca las regiones defectuosas y las dibuja con su confianza y sus coordenadas. Al final, la app compara las dos respuestas:

| Aviso | Significado |
|---|---|
| ✅ Coinciden | Al menos una región detectada es de la clase que eligió el clasificador |
| ❌ Discrepancia | Todas las regiones son de otras clases. Conviene revisar la imagen |
| ⚠️ Sin región | El detector no encontró nada |

El umbral de confianza viene en 0,40. Si lo bajas, el detector marca más regiones y también se equivoca más.

### Defectos

| Clase | Descripción |
|---|---|
| `crazing` | Red de microfisuras superficiales |
| `inclusion` | Partículas extrañas incrustadas durante el laminado |
| `patches` | Manchas o zonas de textura irregular |
| `pitted_surface` | Cavidades o picaduras puntuales |
| `rolled-in_scale` | Óxido o cascarilla incrustada en caliente |
| `scratches` | Rayaduras lineales por fricción |

## Ejemplos

Estas imágenes salen de la app con el umbral en 0,40. El porcentaje es la confianza del clasificador. Los originales están en [`ejemplos/`](ejemplos/).

| `crazing` | `inclusion` | `patches` |
|:---:|:---:|:---:|
| ![crazing](docs/img/detecciones/crazing.png) | ![inclusion](docs/img/detecciones/inclusion.png) | ![patches](docs/img/detecciones/patches.png) |
| 99,5 % | 86,4 % | 99,9 % |
| **`pitted_surface`** | **`rolled-in_scale`** | **`scratches`** |
| ![pitted_surface](docs/img/detecciones/pitted_surface.png) | ![rolled-in_scale](docs/img/detecciones/rolled-in_scale.png) | ![scratches](docs/img/detecciones/scratches.png) |
| 98,9 % | 99,0 % | 99,6 % |

El clasificador no vio ninguna de estas imágenes durante el entrenamiento. El detector pudo haber visto algunas, por lo que no sirven para medir su precisión.

<details>
<summary>Ver un análisis de <code>scratches</code> en la interfaz</summary>

![Análisis de una rayadura en la app](docs/img/interfaz_scratches.png)

</details>

### Un error

<img src="docs/img/detecciones/caso_dificil.png" width="320" alt="Imagen con rayaduras e inclusiones detectadas">

Esta es la única imagen de test que el clasificador falló. Es `scratches` y respondió `inclusion`, con un 53 % de confianza. El detector encontró las dos rayaduras, pero añadió dos inclusiones. Como eso bastó para coincidir con el clasificador, la app mostró ✅. Las dos redes pueden estar de acuerdo y equivocarse.

## Resultados

Los modelos se entrenaron con [NEU Surface Defect Database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database), que tiene 1.800 imágenes de 200×200 píxeles, 300 por clase.

### Clasificador

| Métrica | Valor |
|---|---:|
| Accuracy en test | 99,63 % |
| F1 macro en test | 0,9963 |
| Accuracy en validación cruzada (5 particiones) | 98,30 % ± 0,76 % |
| Parámetros | 4,0 millones |

Resultados en test por clase:

| Clase | Precisión | Recall | F1 | Imágenes |
|---|---:|---:|---:|---:|
| `crazing` | 1,000 | 1,000 | 1,000 | 45 |
| `inclusion` | 0,978 | 1,000 | 0,989 | 45 |
| `patches` | 1,000 | 1,000 | 1,000 | 45 |
| `pitted_surface` | 1,000 | 1,000 | 1,000 | 45 |
| `rolled-in_scale` | 1,000 | 1,000 | 1,000 | 45 |
| `scratches` | 1,000 | 0,978 | 0,989 | 45 |

El 70 % de las imágenes se usó para entrenar, el 15 % para validar y el 15 % para test. Las imágenes consecutivas de NEU se parecen mucho, así que se mantuvieron en el mismo grupo.

La validación cruzada usó una versión más simple del modelo, con el encoder congelado. Su resultado indica que el accuracy no depende de una partición favorable. También ahí las clases más difíciles fueron `inclusion` y `scratches`, con un F1 de 0,96.

![Curvas de entrenamiento del clasificador](entrenamiento/results/classifier/curvas_entrenamiento.png)

### Detector

| Métrica en validación | Valor |
|---|---:|
| mAP@50 | 0,733 |
| mAP@50-95 | 0,42 |
| Precisión | 0,72 |
| Recall | 0,69 |
| Parámetros | 11,1 millones |

| Clase | AP@50 |
|---|---:|
| `scratches` | 0,957 |
| `patches` | 0,920 |
| `inclusion` | 0,825 |
| `pitted_surface` | 0,749 |
| `rolled-in_scale` | 0,527 |
| `crazing` | 0,417 |

Funciona mejor con defectos de borde definido. `crazing` y `rolled-in_scale` son texturas difusas y no siempre está claro dónde terminan. Según la matriz de confusión, el detector casi nunca confunde una clase con otra. Lo habitual es que deje regiones sin marcar, como el 44 % de las de `crazing`.

| Precisión y recall | Matriz de confusión |
|:---:|:---:|
| ![Curva de precisión y recall](entrenamiento/results/detector/BoxPR_curve.png) | ![Matriz de confusión](entrenamiento/results/detector/confusion_matrix_normalized.png) |

### Velocidad

En una NVIDIA RTX 5060, las dos redes tardan unos 14 ms por imagen: 7,3 ms el clasificador y 6,6 ms el detector. La interfaz no está incluida.

<details>
<summary>Qué mide cada métrica</summary>

| Métrica | Qué mide |
|---|---|
| Accuracy | Porcentaje de imágenes bien clasificadas |
| Precisión | De lo que el modelo señaló, cuánto era correcto |
| Recall | De los defectos que había, cuántos encontró |
| F1 | Media armónica de precisión y recall. El máximo es 1 |
| IoU | Cuánto se solapan el recuadro predicho y el real |
| mAP@50 | Calidad media de la detección si se acepta un IoU de 0,50 o más |
| mAP@50-95 | La misma media con umbrales de IoU de 0,50 a 0,95 |

</details>

## Límites

- La app siempre elige uno de los seis defectos, aunque la lámina esté sana o la foto sea de otra cosa.
- Fuera de NEU rinde peor. En 1.297 imágenes externas, el detector no encontró nada en el 24 %. No estaban etiquetadas, así que no hay accuracy.
- Las cifras del detector pueden ser algo optimistas, porque la validación también se usó para elegir la mejor versión del modelo. Con las divisiones actuales el mAP@50 sube a cerca de 0,90, pero ese valor no es válido: el detector se entrenó con otra división y ya vio muchas de esas imágenes.
- Es un trabajo académico y no está certificado para control de calidad.

## Archivos

| Ruta | Contenido |
|---|---|
| `Abrir_App.bat` | Abre la app en Windows |
| `Instalar.bat` | Instala las dependencias |
| `app.py` | Código de la app |
| `models/` | Los dos modelos entrenados |
| `ejemplos/` | Una imagen de prueba por clase |
| `docs/img/` | Imágenes de este README |
| [`entrenamiento/`](entrenamiento/) | Código y resultados del entrenamiento. La app no lo necesita |
