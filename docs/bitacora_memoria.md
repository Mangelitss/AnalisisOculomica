# Bitácora técnica del proyecto Oculómica (material para la memoria)

> **Qué es este documento.** Un registro detallado de todo lo que se ha construido, ejecutado y decidido en el repositorio `AnalisisOculomica`, desde la estructura inicial (5 de diciembre de 2026) hasta el posproceso de arteria/vena (12 de diciembre de 2026). Está pensado como **fuente para redactar la memoria**: cada apartado explica *qué se hizo*, *por qué*, *cómo* y *qué salió*, con las cifras tal y como las dieron los notebooks.
>
> **Reglas que sigue:** todas las cifras salen de ficheros del repositorio (`results/`, `splits/`, `checkpoints/…/history.csv`) o de las salidas de los notebooks en Kaggle; no hay valores estimados ni redondeados a ojo. Cuando algo **no se ha ejecutado todavía** o **no está verificado**, se dice explícitamente. Las secciones marcadas con *(estado: pendiente)* describen código que existe pero cuyos resultados aún no tenemos.
>
> **Cómo usarlo:** cada sección de la memoria puede apoyarse en el apartado correspondiente. Las tablas del final (anexos) tienen los números completos para copiar a LaTeX. El apartado 16 resume las decisiones de diseño con su justificación, que es lo que más se pregunta en una defensa.

---

## Índice

1. [El proyecto en breve](#1-el-proyecto-en-breve)
2. [Cronología de cambios](#2-cronología-de-cambios)
3. [Infraestructura y forma de trabajar](#3-infraestructura-y-forma-de-trabajar)
4. [Datos y particiones (notebook 00)](#4-datos-y-particiones-notebook-00)
5. [Preprocesado común (`src/preprocess.py`)](#5-preprocesado-común-srcpreprocesspy)
6. [Filtro de calidad (notebook 00b, `src/quality.py`)](#6-filtro-de-calidad-notebook-00b-srcqualitypy)
7. [Método clásico: filtro de Frangi (notebook 04, `src/classic.py`)](#7-método-clásico-filtro-de-frangi-notebook-04-srcclassicpy)
8. [U-Net estándar: entrenamiento (notebook 01)](#8-u-net-estándar-entrenamiento-notebook-01)
9. [U-Net estándar: inferencia, umbral y test (notebook 02, `src/segmentation.py`)](#9-u-net-estándar-inferencia-umbral-y-test-notebook-02-srcsegmentationpy)
10. [Experimento E1: Frangi frente a U-Net](#10-experimento-e1-frangi-frente-a-u-net)
11. [Arteria/vena: U-Net de 3 clases (notebook 03)](#11-arteriavena-u-net-de-3-clases-notebook-03)
12. [Arteria/vena coherente por segmentos y vecinos (notebook 03b, `src/av_refine.py`)](#12-arteriavena-coherente-por-segmentos-y-vecinos-notebook-03b-srcav_refinepy)
13. [Disco óptico (notebook 05)](#13-disco-óptico-notebook-05)
14. [Copias de seguridad en Google Drive (`src/drive_backup.py`)](#14-copias-de-seguridad-en-google-drive-srcdrive_backuppy)
15. [Estado de los experimentos frente al plan](#15-estado-de-los-experimentos-frente-al-plan)
16. [Decisiones de diseño y su justificación](#16-decisiones-de-diseño-y-su-justificación)
17. [Incidencias y lecciones aprendidas](#17-incidencias-y-lecciones-aprendidas)
18. [Dónde está cada fichero](#18-dónde-está-cada-fichero)
19. [Pendientes y siguientes pasos](#19-pendientes-y-siguientes-pasos)
20. [Preguntas probables en la defensa (con respuesta)](#20-preguntas-probables-en-la-defensa-con-respuesta)
- [Anexo A · Tabla completa de la selección de Frangi en validación](#anexo-a--tabla-completa-de-la-selección-de-frangi-en-validación)
- [Anexo B · Historial de entrenamiento de la U-Net estándar](#anexo-b--historial-de-entrenamiento-de-la-u-net-estándar)
- [Anexo C · Historial de entrenamiento de la U-Net arteria/vena](#anexo-c--historial-de-entrenamiento-de-la-u-net-arteriavena)
- [Anexo D · Métricas por imagen de arteria/vena en test](#anexo-d--métricas-por-imagen-de-arteriavena-en-test)
- [Anexo E · Interfaces de `src/` (estado actual)](#anexo-e--interfaces-de-src-estado-actual)

---

## 1. El proyecto en breve

**Título:** *Oculómica: extracción de parámetros vasculares y riesgo microvascular* (asignatura Análisis y Procesado de Imágenes Clínicas). Grupo: Miguel Ángel Amorós (Mangel), Joel Gomaríz, Jorge Viudes y Francisco Vivancos (Paco).

**Pregunta de investigación** (del plan del grupo): *¿Los biomarcadores vasculares (tortuosidad y AVR), medidos automáticamente con IA, cambian con la gravedad de la retinopatía diabética y aportan información interpretable para clasificarla?*

**Hipótesis:**

| | Enunciado | Qué la responde |
|---|---|---|
| **H1** | Una U-Net segmenta los vasos mejor que un método clásico (Frangi), y la mejora se nota en los biomarcadores, no solo en el Dice. | E1 (segmentación) + E4 (biomarcadores) |
| **H2** | Los biomarcadores calculados con la máscara de la IA coinciden con los de la máscara manual (ICC ≥ 0,75). | E4 |
| **H3** | La tortuosidad y/o el AVR cambian significativamente con el grado de RD en EyePACS. | E6 |
| **H4** | Un clasificador solo con biomarcadores predice el grado de RD mejor que el azar, y combinado con una CNN aporta interpretabilidad. | E8, E9 |

**Cadena del sistema:** retinografía → preprocesado (FOV, recorte, verde + CLAHE, normalización de tamaño) → filtro de calidad → segmentación de vasos (U-Net propia, Frangi como referencia clásica) → arteria/vena y disco óptico → biomarcadores (tortuosidad, AVR, densidad, dimensión fractal) → validación (métricas, ICC, Bland-Altman) → análisis en EyePACS y clasificador → aplicación web.

**Reparto según el plan:** Paco (datos, preprocesado, calidad y Frangi), Mangel (segmentación de vasos, arteria/vena, disco y EyePACS), Joel (biomarcadores), Jorge (validación y estadística); app web entre Paco, Joel y Jorge.

> **Nota sobre autoría en el repositorio.** Los commits de este documento se hicieron desde la cuenta de Mangel (`Mangelitss`), con asistencia de Claude Code (por eso aparece la línea `Co-Authored-By: Claude` en los mensajes). Que un fichero esté en el repositorio no implica quién lo diseñó: el reparto de responsabilidades es el del plan.

---

## 2. Cronología de cambios

Fechas de los commits (`git log`). Los PR son los de GitHub (`Mangelitss/AnalisisOculomica`).

| Fecha | Commit / PR | Cambio | Detalle en |
|---|---|---|---|
| 05/12 | `7b71f66` | **Estructura inicial**: `src/` (preprocess, quality, datasets, segmentation, av_disc, classic), notebooks 00, 00b, 01, 02, 03 (A/V con RITE), 04 (Frangi), `.gitignore` (sin pesos, cachés ni predicciones), `.gitattributes` (finales de línea LF), `docs/explicacion_unet.pdf`. | §3–§9 |
| 05/12 | `f993c0d` | **Disco óptico**: `predict_disc` (U-Net + respaldo clásico por brillo y convergencia de vasos), `fit_disc`, `disc_zone` (zona B de Knudtson), `disc_overlay`, `load_disc_model`; notebook 05. | §13 |
| 05/12 | `26903dd` | **Particiones oficiales**: `splits/split_fives.csv` (800 imágenes) y `splits/split_dr_resized.csv` (35 126 imágenes de EyePACS, por paciente). | §4 |
| 10/12 | `0212948` | **Copias en Google Drive** (`src/drive_backup.py`, `docs/drive_kaggle.md`); notebook 01 con **paciencia 5** y vuelta a la mejor época; notebook 03 renombrado a `03_arteria_vena` con cargador para **LES-AV (SMDG), RITE y RAV**, cruces ignorados y `splits/split_av.csv`. | §8, §11, §14 |
| 10/12 | `efbb1ba` | **Frangi v2**: normalización por **percentil** (`normalize_response`), respuesta de validación guardada en `.npy` float32, comparación de normalizaciones (max, p99,5, p99) y barrido fino de umbrales con aviso de extremo; mensajes claros si falta el repositorio como input (notebooks 00b, 03, 04, 05). | §7 |
| 11/12 | `1064201` → **PR #1** (`f374b31`) | **Frangi v3**: umbral por **histéresis** y **barrido de dos juegos de sigmas** (1–7 y 0,5–6), `binarize_frangi`; nuevos valores por defecto de `frangi_segment` (p99 / 0,18). | §7 |
| 11/12 | `c9d112d` → **PR #2** (`10d3a49`) | **Resultados de E1**: `results/frangi_umbral.json`, `results/seg_frangi_fives.csv`, `results/seg_unet_std_fives.csv`. | §7, §9, §10 |
| 12/12 | `c619ac0` → **PR #3** (`8b7f2cf`) | **Resultados de arteria/vena**: `results/av_unet_test.csv` y `splits/split_av.csv`. | §11 |
| 12/12 | `2f63919` → **PR #4** (`eebc69e`) | **A/V coherente por segmentos y vecinos**: `src/av_refine.py`, opción `refine` en `src/av_disc.py`, notebook `03b_av_coherencia`. | §12 |

**Ejecuciones en Kaggle (no quedan en git, pero sus salidas sí):**

| Fecha | Notebook (nombre en Kaggle) | Modo | Resultado principal |
|---|---|---|---|
| 10–11/12 | `Filtro Frangi 04` (v2, percentiles) | interactivo, CPU | Dice val 0,456 (p99, umbral 0,18); test 0,426 |
| 11/12 | `Filtro Frangi 04` (v3, histéresis + sigmas) | interactivo, CPU | Dice val 0,459 (sigmas 0,5–6, p99, global 0,54); test **0,439** |
| 11/12 | `01_unet_estandar_fives` | interactivo, GPU T4 ×2 | 13 épocas, mejor Dice val **0,9239** (época 7) |
| 11/12 | `02 · Inferencia y evaluación…` | interactivo, GPU | umbral 0,49; Dice test **0,892** |
| 12/12 | `03_arteria_vena` | versión guardada (*Save & Run All*), GPU | 168 épocas, acc A/V test **0,898** |
| 12/12 | `03_arteria_vena` con el contenido de 03b | interactivo, GPU | coherencia A/V: λ = 0,3; saltos en FIVES 13,19 → 3,36 por 1000 px (−74,5 %); acc A/V test 0,894 |

---

## 3. Infraestructura y forma de trabajar

### 3.1 Repositorio

```
AnalisisOculomica/
├── src/                      módulos comunes (interfaces del grupo)
│   ├── preprocess.py         FOV, recorte, verde + CLAHE, normalización de tamaño
│   ├── quality.py            métricas de calidad y decisión is_gradable
│   ├── datasets.py           cargadores de FIVES, DRIVE, CHASE_DB1, EyePACS y particiones
│   ├── classic.py            Frangi: respuesta, normalización, binarización (global/histéresis)
│   ├── segmentation.py       U-Net, inferencia por ventanas solapadas, predict_vessels
│   ├── av_disc.py            arteria/vena (AVSegmenter) y disco óptico (DiscSegmenter)
│   ├── av_refine.py          coherencia A/V por segmentos y vecinos (posproceso)
│   └── drive_backup.py       copia de checkpoints en Google Drive
├── notebooks/                00, 00b, 01, 02, 03, 03b, 04, 05
├── splits/                   split_fives.csv, split_dr_resized.csv, split_av.csv
├── results/                  CSV/JSON de resultados (formato largo)
├── docs/                     drive_kaggle.md, explicacion_unet.pdf, esta bitácora
├── .gitignore                pesos (*.pt), cachés, predicciones y checkpoints fuera de git
└── .gitattributes            finales de línea LF (los notebooks se editan en Windows y Kaggle)
```

**Flujo de cambios:** cada cambio va en una rama y entra en `main` por *pull request* (PR #1 a #4). Así queda registro de qué cambió, por qué y con qué resultados.

### 3.2 Kaggle

- **Recursos:** GPU T4 (las sesiones interactivas llegaron a usar T4 ×2), máximo 12 h por sesión, 30 h de GPU por semana y persona, 20 GB en `/kaggle/working`.
- **Código en Kaggle:** la carpeta `src/` (más `splits/` y los notebooks) se sube como **dataset** de Kaggle. En la cuenta de Mangel se llama `Frangi004`. Los notebooks localizan `src/` buscando en `/kaggle/input`, así que el nombre del dataset no importa.
- **Pesos entre notebooks:** el `best.pt` de la U-Net se publicó como dataset privado `oculomica-pesos-unet` para usarlo en los notebooks 02 y 03. El notebook 03b usa además la **salida del notebook 03** como input (Kaggle permite añadir la salida de otro notebook).
- **Dos modos de ejecución** (aprendido a la fuerza, ver §17):
  - *Sesión interactiva* (Run All en el editor): los ficheros solo existen mientras la sesión está viva.
  - *Versión guardada* (Save Version → Save & Run All): corre en segundo plano y deja los ficheros en la pestaña **Output** de forma permanente. Es la forma recomendada para entrenamientos y evaluaciones finales.

### 3.3 Normas comunes (del plan) que se han respetado

- **Formato largo** en todos los resultados: `imagen, dataset, subconjunto, metodo, metrica, valor`. Permite juntar CSV de distintos métodos sin transformar nada.
- **Semilla 42** en particiones, muestreos y entrenamiento.
- **Métricas siempre dentro del FOV**: el fondo negro es trivial de acertar e inflaría especificidad y accuracy.
- **Nunca se toca el test** para elegir nada: umbrales, normalizaciones, sigmas y λ se eligen en validación.
- **Pesos y máscaras grandes fuera de git**: van a datasets de Kaggle.

---

## 4. Datos y particiones (notebook 00)

### 4.1 Datasets

| Dataset | Imágenes | Qué tiene | Uso en el proyecto |
|---|---|---|---|
| **FIVES** | 800 (2048 × 2048) | máscara de vasos manual; enfermedad (A = DMAE, D = RD, G = glaucoma, N = sano) | entrenar y evaluar la U-Net y Frangi |
| **EyePACS** (*Diabetic Retinopathy (resized)*) | 35 126 | grado de RD 0–4, dos ojos por paciente, sin máscaras | análisis clínico y clasificador (pendiente) |
| **DRIVE**, **CHASE_DB1** | 40 y 28 | máscaras de 2 observadores (DRIVE con FOV) | test externo (pendiente, E3) |
| **LES-AV** (dentro de SMDG) | 22 (512 × 512 en SMDG) | máscaras de arteria y de vena por separado | entrenar y evaluar la U-Net A/V |
| RITE, RAV | 40 y 206 | máscaras A/V en color | soportados por el código; aún no usados |
| Datasets de disco (IDRiD, ORIGA, REFUGE…) | — | máscaras de disco | notebook 05 (pendiente) |

### 4.2 `splits/split_fives.csv`

- **Test:** las 200 imágenes de la partición oficial de FIVES. No se usan hasta la evaluación final.
- **Validación:** 15 % del train oficial (**90** imágenes), estratificado por enfermedad con `train_test_split(..., stratify=enfermedad, random_state=42)`.
- **Entrenamiento:** las **510** restantes.
- Columnas: `image, split, enfermedad`.
- Los notebooks 01 y 02 tienen una partición *provisional* con exactamente el mismo código y semilla por si el CSV no está; produce las mismas listas.

### 4.3 `splits/split_dr_resized.csv` (EyePACS, por paciente)

- **70/15/15 por paciente**: 24 588 train, 5 268 val, 5 270 test.
- **Por qué por paciente:** los dos ojos de una persona se parecen mucho. Si un ojo cae en train y el otro en test, el clasificador "reconoce" al paciente y el resultado de test sale inflado. La versión anterior de la partición tenía **8 097 pacientes repartidos entre particiones**; esta lo corrige.
- **Estratificado por el grado máximo del paciente**, porque el 74 % de EyePACS es grado 0 y hay que mantener la proporción de grados en cada parte.
- Columnas: `imagen, fichero, paciente, grado_rd, enfermedad, split`.

### 4.4 `src/datasets.py`

Cada cargador devuelve registros con las mismas claves (`imagen, fichero, ruta_img, ruta_mask, ruta_mask2, ruta_fov, dataset, subconjunto, paciente, enfermedad, grado_rd`), para que el resto del código no dependa de cómo organiza las carpetas cada dataset. Incluye `split_fives` y `split_by_patient`.

---

## 5. Preprocesado común (`src/preprocess.py`)

Todos los métodos (Frangi, U-Net de vasos, U-Net A/V, disco y filtro de calidad) usan el mismo preprocesado. Es la base para que las comparaciones sean justas.

| Paso | Función | Cómo | Por qué |
|---|---|---|---|
| Campo de visión | `fov_mask` | umbral sobre el canal **rojo** = 0,4 × umbral de Otsu, recortado a [8, 30]; componente conexa más grande; relleno de agujeros; **erosión de 5 px** con disco | la retina es rojiza y el fondo casi negro; el umbral adaptativo funciona con imágenes oscuras (EyePACS); la erosión quita el borde brillante del FOV, que daría falsos vasos |
| Recorte | `crop_to_fov` | rectángulo que contiene el FOV; devuelve el `bbox` | encuadre igual entre cámaras; permite deshacer el recorte |
| Normalización de tamaño | `crop_resize` | reescala para que el **diámetro del FOV mida 1024 px** (`INTER_AREA` al reducir, `INTER_LINEAR` al ampliar); devuelve `scale` | un vaso tiene el mismo grosor en píxeles en FIVES (2048), EyePACS (~1024) o DRIVE (565): el modelo y los biomarcadores se pueden comparar entre datasets |
| Contraste | `green_clahe` | canal **verde** + CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`); fuera del FOV se rellena con la **mediana** del FOV antes de aplicar CLAHE y se pone a 0 después | la hemoglobina absorbe el verde, así que los vasos tienen más contraste en ese canal; CLAHE corrige la iluminación desigual; rellenar con la mediana evita que el borde negro distorsione los histogramas locales |
| Todo junto | `preprocess(img, size=1024)` | devuelve `image` (RGB recortado y reescalado), `green_clahe`, `fov`, `bbox`, `scale` | la red de vasos usa `green_clahe`; la de A/V y la de disco usan `image` (el color importa) |

**Vuelta al tamaño original:** `segmentation.to_original` reescala cualquier mapa al tamaño del recorte y lo pega en su `bbox`. Todas las predicciones se devuelven al tamaño original de la imagen, para que coincidan píxel a píxel con la máscara manual.

---

## 6. Filtro de calidad (notebook 00b, `src/quality.py`)

*(Estado: código terminado; en el repositorio no hay todavía resultados de calibración: los ficheros `results/e0_*` no están subidos.)*

**Métricas** (`quality_metrics`), calculadas sobre la imagen **normalizada** (FOV de 1024 px):

| Métrica | Definición | Defecto que detecta | Umbral por defecto |
|---|---|---|---|
| `brillo` | media del canal verde en el FOV | muy oscura / quemada | < 25 o > 215 |
| `contraste` | desviación típica del verde en el FOV | imagen "lavada" | < 12 |
| `nitidez` | varianza del Laplaciano (FOV erosionado) | desenfoque | < 15 |
| `saturacion` | fracción de píxeles casi negros (≤ 5) o quemados (≥ 250) | saturación | > 0,25 |
| `fov_frac` | fracción de la foto ocupada por la retina (imagen original) | retina incompleta | < 0,35 |

**Cambio importante respecto a la versión anterior:** antes las métricas se calculaban sobre la imagen original. La nitidez y el contraste dependen de la resolución, así que el mismo umbral no significaba lo mismo en FIVES (2048 px) que en EyePACS (~1024 px). Ahora se calculan a la misma escala para todos los datasets.

**Diseño del notebook 00b:**
1. Calcula las métricas de todo EyePACS y de FIVES (en paralelo, CPU) y **guarda las métricas, no solo el sí/no**, para poder recalibrar sin releer 35 000 imágenes (`reasons_from_metrics`).
2. Si la copia de FIVES en Kaggle trae etiquetas de calidad, calcula el **AUC** de cada métrica y el umbral de **Youden** (E0).
3. Galerías de revisión visual: descartadas por motivo y aceptadas justo por encima del umbral.
4. **Sesgo por grado de RD:** porcentaje de descarte por grado, chi-cuadrado de independencia y **V de Cramér** (con 35 000 imágenes cualquier diferencia mínima sale significativa; V < 0,1 se considera despreciable). Si el filtro descartara más en unos grados que en otros, H3 estaría sesgada.

**Relación con los resultados de segmentación:** las dos imágenes de test en las que fallan tanto Frangi como la U-Net (`122_G`, `123_G`, §10) son candidatas claras a "baja calidad". Cruzarlas con este filtro es un análisis pendiente muy útil para la memoria.

---

## 7. Método clásico: filtro de Frangi (notebook 04, `src/classic.py`)

### 7.1 Qué hace

El filtro de Frangi realza estructuras tubulares a partir de los autovalores de la **matriz Hessiana** (segundas derivadas) calculada a varias escalas σ. Con `black_ridges=True` busca tubos **oscuros sobre fondo claro**, que es como se ven los vasos en el canal verde.

**Cadena de `compute_frangi_response`:** recorte al FOV → reescalado a FOV de 1024 px → verde + CLAHE → relleno con la mediana fuera del FOV (para que el borde no responda como un vaso) → `skimage.filters.frangi(sigmas, black_ridges=True)` → **normalización** dentro del FOV → vuelta al tamaño original. **Binarización** (`binarize_frangi`): umbral global o histéresis, eliminación de objetos de menos de 80 px (`remove_small_objects`) y recorte al FOV.

### 7.2 Evolución en tres versiones

**v1 (estructura inicial, `7b71f66`).** Sigmas 1–7, respuesta normalizada dividiendo por su **máximo** en el FOV, umbral global elegido en validación.

**v2 (`efbb1ba`, 10/12) — normalización por percentil.**
- *Problema detectado:* dividir por el máximo es frágil. Un solo punto con respuesta muy alta (típicamente el **borde del disco óptico**) aplasta todos los vasos hacia 0 y el umbral óptimo cambia mucho de una imagen a otra.
- *Cambio:* `normalize_response` admite `norm='max'`, un **percentil** (99,5 o 99, recortando a 1) o `None`. Se guarda la respuesta cruda de validación en `.npy` float32 (sin pérdida) y se comparan las tres normalizaciones con un barrido fino de umbrales, con aviso si el óptimo cae en un extremo del barrido.
- *Resultado (validación, umbral global, sigmas 1–7):*

| Normalización | Mejor umbral | Dice val |
|---|---|---|
| max | 0,03 | 0,4365 |
| p99,5 | 0,14 | 0,4537 |
| **p99** | **0,18** | **0,4560** |

- *Test con p99 / 0,18:* Dice **0,426 ± 0,148**, sensibilidad 0,43, especificidad 0,938, clDice 0,39. Por enfermedad (Dice): DMAE 0,51, sano 0,46, RD 0,38, glaucoma 0,35.
- *Lectura:* línea base válida pero débil. Con una especificidad de 0,938 y ~10 % de píxeles de vaso, Frangi produce aproximadamente tantos falsos positivos como verdaderos positivos. La accuracy (0,89) no dice nada, porque "todo fondo" ya daría ~0,90.

**v3 (`1064201`, PR #1, 11/12) — histéresis y barrido de sigmas.**
- *Motivación:* que la comparación con la U-Net (H1) no se pueda criticar como un rival débil puesto a propósito (*strawman*). Hay que darle a Frangi sus mejores opciones razonables.
- *Cambios:*
  - **Dos juegos de sigmas:** 1–7 (el del plan) y **0,5–6 en pasos de 0,5** (escalas más finas, pensadas para capilares).
  - **Umbral por histéresis** (`apply_hysteresis_threshold`): los píxeles por encima del umbral alto son semillas seguras; los que están entre el bajo y el alto solo se aceptan si están conectados a una semilla. Sigue los vasos finos que salen de un vaso claro sin aceptar manchas sueltas. Umbral bajo = 0,3 / 0,5 / 0,7 × alto; umbral alto de 0,06 a 0,80 en pasos de 0,02.
  - **Fase A:** umbral global con todas las normalizaciones y ambos juegos de sigmas. **Fase B:** histéresis con la mejor normalización de cada juego. Se elige por Dice medio de validación y se guarda en `results/frangi_umbral.json`.
  - `frangi_segment` pasa a tener por defecto p99 / 0,18 (la mejor configuración global de v2); `binarize_frangi` la comparten la librería y el notebook.
- *Resultado de la selección (validación):* gana **sigmas 0,5–6, p99, umbral global 0,54** con Dice val **0,4589**. La histéresis queda prácticamente empatada (0,4589 frente a 0,4589 con ratio 0,7), y ninguna configuración buena quedó en el borde del barrido. Tabla completa en el **Anexo A**.
- *Test (200 imágenes):*

| Métrica | Media ± desv. |
|---|---|
| Dice | **0,439 ± 0,160** |
| IoU | 0,294 ± 0,127 |
| Sensibilidad | 0,410 ± 0,168 |
| Especificidad | 0,958 ± 0,028 |
| Accuracy | 0,908 ± 0,024 |
| clDice | 0,405 ± 0,146 |

| Enfermedad | Dice | clDice | Sens. | Espec. |
|---|---|---|---|---|
| DMAE (A) | 0,519 ± 0,148 | 0,483 | 0,491 | 0,960 |
| Sano (N) | 0,479 ± 0,090 | 0,438 | 0,412 | 0,963 |
| RD (D) | 0,401 ± 0,146 | 0,368 | 0,391 | 0,952 |
| Glaucoma (G) | 0,357 ± 0,189 | 0,330 | 0,347 | 0,957 |

### 7.3 Conclusiones sobre Frangi (para la memoria)

- **La histéresis no aporta** frente al umbral global. Que la búsqueda amplia no encuentre nada mejor **refuerza** que la línea base está bien ajustada: el límite es del propio filtro, no de nuestros parámetros.
- **Las escalas finas (0,5–6) ayudan un poco** (0,4589 frente a 0,4560 en validación; en test de 0,426 a 0,439).
- **El fallo principal es la sensibilidad (0,41):** Frangi pierde la mayoría de los píxeles de vaso, sobre todo capilares y vasos de bajo contraste. También responde a bordes (disco óptico, borde del FOV) y a lesiones, como ya avisaba el plan.
- **Glaucoma y RD son los peores grupos.** En RD la especificidad es la más baja (0,952): las lesiones (hemorragias, exudados) generan falsos vasos. Glaucoma tiene la mayor dispersión (± 0,189); las peores imágenes del test son de glaucoma (`122_G` 0,009; `123_G` 0,019; `103_G` 0,041; `121_G` 0,045).

---

## 8. U-Net estándar: entrenamiento (notebook 01)

### 8.1 Diseño

| Elemento | Elección | Justificación |
|---|---|---|
| Arquitectura | U-Net (Ronneberger 2015) con **BatchNorm**, profundidad 4, **32 filtros base** (32-64-128-256-512) | el benchmark de FIVES indica que la U-Net estándar rinde casi igual que variantes más complejas; 32 filtros en vez de 64 para que quepa en la T4 con batch 8 |
| Entrada | `green_clahe` (1 canal) de `preprocess()`, FOV a 1024 px | máximo contraste vaso/fondo; misma escala que el resto del grupo |
| Máscara manual | recortada con el mismo `bbox` y reescalada con `INTER_AREA` + umbral 0,5 | conserva mejor los vasos finos que `INTER_NEAREST` |
| Parches | **512 × 512** aleatorios con el centro dentro del FOV; 8 por imagen y época | la imagen entera no cabe en GPU; muchos ejemplos por imagen |
| Aumento | giros H/V, rotaciones de 90°, rotación ±30°, brillo/contraste ±0,2 (albumentations) | ~500 imágenes de train; los vasos no tienen orientación preferida; el brillo simula distintos retinógrafos |
| Pérdida | **DiceBCE** (calculada en float32) | la BCE da gradientes estables por píxel; el Dice compensa que los vasos son ~10 % de los píxeles |
| Optimización | Adam, lr 1e-4, batch 8, hasta 100 épocas, **AMP** (float16 con `GradScaler`) | más rápido y menos memoria en la T4 |
| Validación | rejilla fija de teselas; Dice global dentro del FOV con umbral 0,5 | comparable entre épocas |
| Parada temprana | **paciencia 5** (una época igual a la mejor cuenta como "no mejora"); al terminar **se recargan los pesos de la mejor época** | se guarda el modelo que mejor generaliza |
| Checkpoints | `last.pt` (todo para reanudar) y `best.pt`, con escritura atómica; `MAX_HOURS = 11,3` | si la sesión se corta, no se pierde nada ni se corrompe el fichero |
| Copia externa | Google Drive cada 5 épocas (§14) | sobrevivir al cierre de la sesión |
| Caché | las imágenes preprocesadas se guardan una vez en PNG | no repetir el preprocesado en cada época |

El notebook tiene un modo `DEBUG` (16 imágenes de train, 4 de validación, 2 épocas) para probar de principio a fin antes de gastar GPU.

### 8.2 Resultado del entrenamiento

- **13 épocas** (0–12), ~191 s por época, ~43 min en total. Parada temprana tras 5 épocas sin superar a la mejor.
- **Mejor Dice de validación: 0,9239 en la época 7** (sobre teselas de 512, umbral 0,5). El objetivo del Hito 1 era ≥ 0,85.
- La pérdida de validación siguió bajando hasta el final (de 1,004 a 0,177) mientras el Dice se estancaba en torno a 0,92. **Interpretación:** la red sigue afinando la confianza de sus probabilidades, pero la máscara binarizada ya no mejora. Con más paciencia la ganancia esperable es pequeña; reanudar desde `last.pt` con paciencia 10 es una opción, no una prioridad.
- Tabla completa en el **Anexo B**.

### 8.3 Incidencias

- Una **versión guardada anterior** del notebook falló en la primera celda con `AssertionError: Esperaba 1 carpeta train/Original y encuentro: []`: no tenía FIVES añadido como input. El entrenamiento válido es el de la sesión interactiva del 11/12.
- La copia en Drive **no funcionó** (`No user secrets exist for … GDRIVE_CLIENT_ID`): faltaban los Secrets de Kaggle. Como estaba previsto, el entrenamiento siguió igual. Los pesos se recuperaron empaquetándolos en un zip desde la propia sesión antes de cerrarla (§17).

---

## 9. U-Net estándar: inferencia, umbral y test (notebook 02, `src/segmentation.py`)

### 9.1 `predict_vessels` y la inferencia

- **Interfaz del grupo:** `predict_vessels(img_rgb) -> dict(mask, prob, fov)`, al tamaño original y en CPU o GPU. `VesselSegmenter` carga el checkpoint y lee de su `config` qué entrada usa (`green_clahe` o `image`), el tamaño y el parche: el modelo se usa exactamente igual que se entrenó.
- **Ventanas solapadas al 50 % con peso gaussiano:** el centro de cada ventana pesa más que sus bordes. Elimina la "cruz" que aparece al juntar teselas sin solapamiento, porque la red ve menos contexto en los bordes del parche.
- `segment_folder` guarda `masks/`, `probs/` (`.npy` float32 o PNG de 8 bits) y `fov/` de una carpeta entera.
- `build_model` admite también `smp_unet` (encoder ResNet34 de `segmentation_models_pytorch`) para la U-Net mejorada del plan (M2), todavía no entrenada.

### 9.2 Notebook 02

1. Predice las **90 imágenes de validación** y guarda las probabilidades en `.npy` float32 (~16 MB por imagen) para barrer el umbral **sin volver a ejecutar la red**.
2. **Barre el umbral de 0,30 a 0,70** en pasos de 0,01 con el Dice medio por imagen en validación. **Mejor umbral: 0,49.**
3. Guarda `unet_std_final.pt` = pesos + configuración + umbral + Dice de validación. Es el fichero que cargan la app y el resto del grupo con `load_model()`.
4. Predice el test con ese umbral y calcula las métricas por imagen (versión provisional de `seg_metrics` con la misma firma que la de Jorge).
5. Tablas por enfermedad y **mapas de diferencias** (blanco acierto, rojo vaso inventado, azul vaso perdido) de las 3 peores y 3 mejores imágenes.

### 9.3 Resultados

**Validación (90 imágenes, imagen completa, umbral 0,49):** Dice 0,912, IoU 0,848, sensibilidad 0,902, especificidad 0,993, clDice 0,919.

**Test (200 imágenes):**

| Métrica | Media ± desv. | Mediana |
|---|---|---|
| **Dice** | **0,892 ± 0,099** | 0,920 |
| IoU | 0,816 ± 0,117 | 0,851 |
| Sensibilidad | 0,880 ± 0,119 | 0,908 |
| Especificidad | 0,992 ± 0,005 | 0,992 |
| Accuracy | 0,983 ± 0,007 | 0,985 |
| **clDice** | **0,900 ± 0,101** | 0,929 |

| Enfermedad | Dice | clDice |
|---|---|---|
| DMAE (A) | 0,922 ± 0,041 | 0,927 |
| Sano (N) | 0,902 ± 0,043 | 0,918 |
| RD (D) | 0,898 ± 0,054 | 0,904 |
| Glaucoma (G) | 0,849 ± 0,175 | 0,853 |

- Validación 0,912 frente a test 0,892: una bajada pequeña y esperable. No hay señal de sobreajuste preocupante.
- **Solo 6 de 200 imágenes bajan de 0,70**, y 5 de ellas son de glaucoma. Las peores: `122_G` (0,094), `123_G` (0,096), `136_G` (0,614), `119_G` (0,666), `113_G` (0,679), `114_G` (0,691). Las mejores rondan 0,956 (`50_A`, `70_D`, `106_G`).
- **Objetivo del plan (E1: Dice ≥ 0,88): cumplido** (0,892).

---

## 10. Experimento E1: Frangi frente a U-Net

### 10.1 Tabla principal (test de FIVES, 200 imágenes)

| Métrica | Frangi (v3) | U-Net estándar | Diferencia |
|---|---|---|---|
| Dice | 0,439 ± 0,160 | **0,892 ± 0,099** | +0,453 |
| IoU | 0,294 ± 0,127 | **0,816 ± 0,117** | +0,522 |
| Sensibilidad | 0,410 ± 0,168 | **0,880 ± 0,119** | +0,469 |
| Especificidad | 0,958 ± 0,028 | **0,992 ± 0,005** | +0,034 |
| Accuracy | 0,908 ± 0,024 | **0,983 ± 0,007** | +0,075 |
| clDice | 0,405 ± 0,146 | **0,900 ± 0,101** | +0,496 |

### 10.2 Contraste estadístico

- **Test de Wilcoxon de rangos con signo, pareado por imagen** (los dos métodos se evalúan sobre las mismas imágenes): p < 1e-10 en las seis métricas, y también dentro de cada enfermedad (50 imágenes por grupo, p < 1e-9; en todos los grupos las 50 diferencias tienen el mismo signo).
- **La U-Net gana en las 200 imágenes, una a una** (Dice).

| Enfermedad | Dice Frangi | Dice U-Net | Diferencia |
|---|---|---|---|
| DMAE | 0,519 | 0,922 | +0,403 |
| Sano | 0,479 | 0,902 | +0,422 |
| RD | 0,401 | 0,898 | +0,497 |
| Glaucoma | 0,357 | 0,849 | +0,492 |

### 10.3 Interpretación

- **La mayor ganancia es en sensibilidad (0,41 → 0,88) y en clDice (0,41 → 0,90).** La U-Net recupera los vasos que Frangi pierde y, sobre todo, los mantiene **conectados**. Para los biomarcadores esto es clave: un vaso cortado en trozos da tortuosidades y calibres falsos. Es el argumento para enlazar E1 con E4 en H1.
- **La ganancia es mayor donde Frangi sufre más** (RD y glaucoma, ~+0,49) que en DMAE (+0,40): la U-Net aprende a no confundir lesiones con vasos.
- **Glaucoma es el peor grupo para los dos métodos.** Las dos imágenes que hunden ambos (`122_G` y `123_G`: U-Net 0,09, Frangi 0,01–0,02) apuntan a un problema de **imagen**, no de método (probablemente oscuras o desenfocadas). Hipótesis a comprobar con el filtro de calidad (§6).
- **Estado de H1:** la parte de segmentación está demostrada. La parte de "la mejora se nota en los biomarcadores" depende de E4 (biomarcadores de Joel e ICC de Jorge), aún pendiente.

---

## 11. Arteria/vena: U-Net de 3 clases (notebook 03)

### 11.1 Por qué una U-Net propia

Sin arteria/vena no hay AVR. El plan proponía como opción principal un modelo externo (AutoMorph o RRWNet) y, si había tiempo, una U-Net propia. Se ha hecho la U-Net propia porque reutiliza todo lo ya construido (preprocesado, inferencia, pesos de vasos) y es defendible de principio a fin.

### 11.2 Diseño

- **Clases:** 0 fondo, 1 arteria, 2 vena, **255 ignorar**.
- **Fuentes de datos** que el cargador detecta solas en `/kaggle/input`:
  - **LES-AV dentro de SMDG** (`full-fundus/`, `vessel-artery/`, `vessel-vein/`): dos máscaras binarias por imagen. Es lo que se ha usado.
  - **RITE** (carpeta `AV/`, máscara en color, partición oficial) y **RAV** (rutas a mano en la configuración): soportados, no usados todavía.
- **Conversión de etiquetas:**
  - Máscara en color: rojo → arteria, azul → vena; **magenta** (cruce marcado en las dos capas, como en RAV), **verde** (cruce en RITE) y **blanco** (dudoso) → ignorar.
  - Dos máscaras: blanco en la de arterias → arteria; en la de venas → vena; **en las dos a la vez (cruce) → ignorar**.
  - Los píxeles ignorados no cuentan ni en la pérdida ni en las métricas, porque no tienen una única respuesta correcta.
- **Partición** (`splits/split_av.csv`): sin partición oficial, 70/15/15 por imagen con semilla 42 → **14 train / 4 val / 4 test** de las 22 de LES-AV (test: `LES-AV-1`, `-10`, `-17`, `-21`).
- **Escala:** el mismo `preprocess()` con el **mismo tamaño que el modelo de vasos** (FOV de 1024 px), para que ambas redes vean los vasos con el mismo grosor. La etiqueta se recorta con el mismo `bbox` y se reescala con `INTER_NEAREST` (son clases: la media entre arteria y vena no es nada).
- **Entrada:** RGB recortado (`image`), no el verde, porque **el color es una pista clave**: las arterias son más claras y rojizas que las venas. Por eso el aumento de datos **no cambia el tono** (hue).
- **Transfer learning:** se copian de la U-Net de vasos **todas las capas con la misma forma**. Solo se inicializan al azar la primera (1 canal → 3 canales RGB) y la última (1 salida → 3). La red ya sabe dónde hay vasos y solo tiene que aprender a distinguirlos, lo que importa mucho con 14 imágenes.
- **Pérdida:** entropía cruzada (ignorando 255) + (1 − Dice medio de arteria y vena). El Dice solo de las clases de vaso evita que domine el fondo.
- **Entrenamiento:** parches de 512 (16 por imagen), Adam lr 1e-4, batch 8, AMP, hasta 200 épocas con **paciencia 30** (con tan pocas imágenes el Dice de validación oscila mucho de una época a otra), `best.pt` por Dice medio A/V en validación.
- **Evaluación** con `av_disc.AVSegmenter` (ventanas solapadas, tamaño original), por imagen, dentro del FOV y sin cruces ni dudosos:
  - `dice_arteria`, `dice_vena`: la red decide fondo, arteria o vena.
  - `acc_av`: de los píxeles que son vaso en la máscara manual, fracción bien clasificada como arteria o vena. Mide la **separación A/V por sí sola**, sin mezclarla con la detección del vaso.
  - `sens_arteria`, `sens_vena`.
- **Dos modos de uso** de `predict_av`: la red decide también qué es vaso (argmax), o se le pasan los vasos de la U-Net de vasos (entrenada con 510 imágenes) y solo clasifica cada píxel de vaso.

### 11.3 Resultados (ejecución del 12/12, versión guardada)

- **Entrenamiento:** 168 épocas (~11 s cada una). Mejor época **137**: Dice de validación arteria 0,811, vena 0,817 (media 0,814). Partir de los pesos de vasos aceleró mucho: en ~20 épocas el Dice ya estaba en ~0,73–0,75. Train y validación bajan juntas con una separación pequeña: no hay sobreajuste fuerte pese a las 14 imágenes. Anexo C.
- **Test (LES-AV, 4 imágenes):**

| Métrica | Media ± desv. | Rango |
|---|---|---|
| **acc A/V** | **0,898 ± 0,021** | 0,878 – 0,928 |
| Dice arteria | 0,753 ± 0,012 | 0,743 – 0,769 |
| Dice vena | 0,809 ± 0,022 | 0,782 – 0,835 |
| Sensibilidad arteria | 0,869 ± 0,035 | |
| Sensibilidad vena | 0,924 ± 0,018 | |

### 11.4 Interpretación

- **La separación A/V funciona:** casi 9 de cada 10 píxeles de vaso reciben la clase correcta.
- **Las venas se clasifican mejor que las arterias** (0,924 frente a 0,869), coherente con que las venas son más gruesas y oscuras y las arterias finas se confunden más.
- **El Dice es menor que `acc_av` por la detección, no por la clasificación:** el Dice también castiga los vasos no detectados, y en las figuras se ve que faltan sobre todo los capilares finos. En los vasos grandes la clasificación coincide casi entera con la manual.
- **La figura de control** confirma que la conversión de etiquetas es correcta (arterias en rojo, venas en azul, cruces en verde).

### 11.5 Limitaciones

1. **Test muy pequeño:** 4 imágenes de un único dataset. La desviación es pequeña, pero con n = 4 no se pueden sacar conclusiones fuertes ni hacer contrastes con significación.
2. **SMDG trae LES-AV reducido a 512 px:** el preprocesado lo amplía al doble y los vasos llegan más gruesos y borrosos que los de FIVES.
3. **Falta de coherencia en FIVES (sin etiquetas A/V):** al aplicar el modelo a FIVES, un mismo vaso cambia de color a mitad de recorrido (en `100_D`, un vaso grueso sale mitad rojo y mitad azul) y alrededor del disco de `102_G` casi todo sale rojo. Es efecto del **cambio de dominio** (otra cámara y otra resolución). Motiva el §12.

---

## 12. Arteria/vena coherente por segmentos y vecinos (notebook 03b, `src/av_refine.py`)

*(Estado: código terminado, probado con casos sintéticos y **ejecutado en Kaggle con el modelo real el 12/12** (sesión interactiva del notebook `03_arteria_vena`, al que se le pegó el contenido de 03b). Resultados en §12.5.)*

### 12.1 Idea

La red A/V decide **píxel a píxel**, pero un vaso **no cambia de tipo** a lo largo de su recorrido: solo se **bifurca** (las ramas siguen siendo del mismo tipo) o se **cruza** con otro vaso. Se aprovecha esa estructura con un posproceso clásico de procesado de imagen, **sin reentrenar**, que trabaja sobre las probabilidades que ya da la red.

### 12.2 Algoritmo

**Paso 1 · Segmentos del árbol vascular** (`vessel_graph`):
- Esqueleto de la máscara de vasos (`skimage.morphology.skeletonize`).
- **Uniones** = píxeles del esqueleto con **número de cruce ≥ 3** (transiciones 0→1 al recorrer sus 8 vecinos en círculo). Contar vecinos confundiría los escalones diagonales del esqueleto con uniones; el número de cruce no.
- Un cruce de dos vasos gruesos aparece en el esqueleto como **dos bifurcaciones cercanas** unidas por un trozo corto. Las uniones a menos de `merge_radius` se fusionan en una sola (por defecto ≈ 1,2 × el radio de los vasos gruesos, medido con la transformada de distancia).
- **Segmentos** = trozos de esqueleto entre uniones (componentes 8-conexas). Cada píxel de vaso se asigna al segmento cuyo esqueleto le queda más cerca (transformada de distancia con índices).

**Paso 2 · Voto por segmento** (`refine='segment'`):
- Cada segmento recibe **una sola clase**: el signo del **log-odds medio** log(p_arteria / p_vena) de sus píxeles, recortado a ±6 para que un píxel muy seguro no domine.
- Los píxeles cuyo esqueleto más cercano es una unión **no votan**, porque ahí se mezclan arteria y vena.

**Paso 3 · Vecinos** (`refine='graph'`):
- **Grafo de segmentos:** dos segmentos son vecinos si son **continuación** uno del otro en una unión. La dirección de cada rama se mide desde su punto de contacto con la unión (a lo largo de `dir_radius` px de esqueleto) y dos ramas son continuación si forman un ángulo ≥ 140°.
  - **Unión de 2 ramas:** es el mismo vaso → se unen (peso 1).
  - **Cruce (4 ramas):** se emparejan las ramas **opuestas** (el vaso sigue recto al cruzar). Así nunca se une una arteria con la vena que la cruza.
  - **Bifurcación en Y** (3 ramas sin ninguna pareja recta): las tres son del mismo vaso → se unen todas (peso 0,5).
  - **3 ramas con una pareja recta:** solo se une esa pareja; la tercera puede ser una rama o un vaso que cruza, y no se sabe.
- **Suavizado en el grafo:** se resuelve el sistema lineal disperso

  **(W + λL) x = W s**

  donde *s* es el log-odds medio de cada segmento, *W* = diag(área del segmento / mediana de áreas) y *L* = D − A es la **laplaciana** del grafo. Es la solución de minimizar Σ wᵢ (xᵢ − sᵢ)² + λ Σ₍ᵢ,ⱼ₎ aᵢⱼ (xᵢ − xⱼ)²: cada segmento se queda cerca de su propia evidencia, pero se parece a sus vecinos. Un segmento **corto o dudoso** se deja arrastrar por sus vecinos; uno **largo y seguro**, no. Con λ = 0 equivale al voto por segmento.
- La clase final de cada píxel de vaso es el signo de *x* en su segmento.

**Integración:** `AVSegmenter.predict(img, vessel_mask=None, refine=None, lam=1.0)` y `predict_av(..., refine=..., lam=...)`. Con `refine=None` el comportamiento es **idéntico al anterior**.

### 12.3 Validación sintética (local)

- Escena con una arteria con bifurcación que **cruza** una vena con rama, probabilidades ruidosas y un tramo de vena **entero** (de cruce a bifurcación) mal clasificado por la "red":

| Variante | acc A/V |
|---|---|
| Por píxel | 0,829 |
| Voto por segmento | 0,866 |
| Vecinos, λ = 0,3 | 0,866 |
| **Vecinos, λ ≥ 1** | **0,9999** |

- El voto por segmento no puede arreglar un tramo que está mal entero; la propagación entre vecinos sí, gracias a los segmentos que lo continúan a ambos lados. En el cruce emparejó arteria con arteria y vena con vena, sin mezclarlas.
- Casos límite comprobados: máscara vacía, mancha sin esqueleto, línea recta sin uniones; cada píxel de vaso recibe exactamente una clase.
- **Coste:** ~2 s por imagen de 2048 × 2048 (≈ 900 segmentos).

### 12.4 Evaluación prevista en el notebook 03b

- **LES-AV, clasificación pura:** `acc_av` sobre los vasos de la máscara **manual** (estándar en la literatura A/V), para píxel, segmento y vecinos con λ ∈ {0,3; 1; 3; 10; 30}. **λ se elige en validación** (con aviso si queda en el borde) y se informa en test.
- **LES-AV, de extremo a extremo:** Dice de arteria y vena con los vasos que detecta la propia red.
- **FIVES (sin etiquetas A/V):** **saltos de clase por cada 1000 px de esqueleto** (cambios de clase entre píxeles vecinos del esqueleto). Mide la coherencia sin necesitar etiquetas; los cruces reales cuentan igual para todos los métodos. Se calcula por enfermedad sobre 40 imágenes de test (10 por grupo), con figuras de antes y después.
- **Resultados:** `results/av_refine_lesav.csv` y `results/av_refine_fives_saltos.csv`.

**Para la memoria:** con 4 + 4 imágenes de LES-AV la mejora en `acc_av` será orientativa. El argumento más fuerte será la reducción de saltos en FIVES junto con las figuras. Es además una aportación **clásica** (esqueleto, grafos, laplaciana) encima de un modelo de IA, que encaja muy bien con la asignatura.

### 12.5 Resultados con el modelo real (Kaggle, 12/12)

Ficheros: `results/av_refine_lesav.csv` (8 imágenes × 7 variantes × 7 métricas = 392 filas) y `results/av_refine_fives_saltos.csv` (40 imágenes × 3 variantes = 120 filas). "Saltos" = cambios de clase por cada 1000 px de esqueleto; `saltos_gt` se mide sobre los vasos manuales y `saltos_red` sobre los vasos que detecta la red.

**LES-AV, validación (4 imágenes; aquí se elige λ):**

| Variante | acc_av | Dice art. | Dice vena | Saltos (GT) | Saltos (red) |
|---|---|---|---|---|---|
| Píxel (red sola) | 0,9290 | 0,8318 | 0,8314 | 26,61 | 12,75 |
| **Segmento** | **0,9398** | **0,8375** | **0,8349** | 14,72 | 11,26 |
| Vecinos λ = 0,3 | 0,9335 | 0,8359 | 0,8329 | 14,15 | 10,85 |
| Vecinos λ = 1 | 0,9314 | 0,8325 | 0,8302 | 14,09 | 10,90 |
| Vecinos λ = 3 | 0,9232 | 0,8296 | 0,8272 | 14,62 | 10,52 |
| Vecinos λ = 10 | 0,8962 | 0,8208 | 0,8181 | 14,26 | 10,84 |
| Vecinos λ = 30 | 0,8838 | 0,7861 | 0,7862 | 13,73 | 10,08 |

El notebook elige λ entre las variantes de vecinos y se quedó con **λ = 0,3**, el extremo inferior del barrido; el propio notebook avisó de que el óptimo cae en el borde. Ojo: en validación el **voto por segmento** (que equivale a λ = 0) supera a todas las variantes de vecinos en `acc_av`. La tendencia es clara: **cuanto mayor es λ, peor `acc_av`**.

**LES-AV, test (4 imágenes):**

| Variante | acc_av | Dice art. | Dice vena | Sens. art. | Sens. vena | Saltos (GT) | Saltos (red) |
|---|---|---|---|---|---|---|---|
| Píxel (red sola) | **0,8978** | 0,7535 | 0,8094 | 0,8687 | 0,9240 | 31,38 | 16,65 |
| Segmento | 0,8968 | **0,7584** | **0,8103** | 0,8654 | 0,9255 | 14,56 | 11,56 |
| Vecinos λ = 0,3 (elegida) | 0,8940 | **0,7584** | **0,8103** | 0,8596 | 0,9257 | 14,49 | 11,56 |
| Vecinos λ = 1 | 0,8953 | 0,7557 | 0,8081 | 0,8640 | 0,9242 | 13,79 | 11,00 |
| Vecinos λ = 30 | 0,8653 | 0,7272 | 0,7848 | 0,8657 | 0,8639 | 14,30 | 11,39 |

`acc_av` por imagen de test (píxel → segmento → vecinos λ = 0,3): LES-AV-1 0,888 → 0,895 → 0,891; LES-AV-10 0,878 → 0,840 → 0,838; LES-AV-17 0,928 → 0,937 → 0,922; LES-AV-21 0,896 → 0,915 → 0,924. Mejora en 3 de las 4 imágenes, pero **LES-AV-10 empeora 4 puntos**: cuando la red se equivoca en la mayoría de un segmento, el voto convierte el segmento entero en error. Por eso la media no sube.

**FIVES, saltos por cada 1000 px de esqueleto (40 imágenes de test, 10 por enfermedad):**

| Grupo | Píxel | Segmento | Vecinos λ = 0,3 |
|---|---|---|---|
| A (DMAE) | 14,15 | 4,12 | **3,79** |
| D (RD) | 13,11 | 3,53 | **3,14** |
| G (glaucoma) | 12,32 | 3,36 | **3,10** |
| N (normal) | 13,18 | 3,78 | **3,41** |
| **Total (media ± DE)** | 13,19 ± 4,63 | 3,70 ± 0,94 | **3,36 ± 0,83** |

Contrastes pareados (Wilcoxon, calculados localmente con los CSV):
- Píxel → segmento: **−72,0 %** de saltos; mejora en 40/40 imágenes; p = 1,8·10⁻¹².
- Píxel → vecinos λ = 0,3: **−74,5 %**; 40/40; p = 1,8·10⁻¹².
- Segmento → vecinos λ = 0,3: **−9,0 %** adicional; 29/40; p = 2,3·10⁻⁴.
- La fracción de vaso clasificada como arteria no cambia (0,503 → 0,501 → 0,500): el posproceso no sesga la decisión hacia una clase.

### 12.6 Interpretación (para la memoria)

1. **El objetivo se cumple en coherencia.** Los saltos arteria↔vena bajan alrededor de un 72–75 % en FIVES (en todas las imágenes y en todos los grupos de enfermedad) y más de la mitad en LES-AV sobre los vasos manuales (31,4 → 14,5). Las figuras del notebook lo muestran: vasos de un solo color de principio a fin. Los saltos que quedan incluyen los cruces reales, que cuentan igual en todos los métodos.
2. **La exactitud píxel a píxel no mejora de forma apreciable.** En test `acc_av` se mantiene en 0,894–0,898 y el Dice de arteria sube muy poco (0,7535 → 0,7584). Con 4 imágenes de test las diferencias de unas milésimas no son significativas. En validación el voto por segmento sí sube +1,1 puntos (0,929 → 0,940).
3. **Casi toda la ganancia la da el voto por segmento.** Los vecinos añaden un 9 % más de reducción de saltos en FIVES, estadísticamente significativo, pero a partir de λ ≈ 3 empiezan a propagar errores: una arteria y una vena unidas por error en el grafo terminan del mismo color, y en LES-AV `acc_av` cae hasta 0,865 con λ = 30. Con imágenes reales conviene un **λ pequeño (0,3–1)**, al contrario que en el caso sintético, donde hacía falta λ ≥ 1 (allí el error era un tramo entero bien rodeado de vecinos correctos, un caso más favorable).
4. **Recomendación para el pipeline:** usar `refine='graph', lam=0.3` (o `refine='segment'`, prácticamente equivalente) para calcular biomarcadores que dependen de la identidad del vaso (calibres arteriolar y venular, AVR). Ahí importa más que cada vaso tenga un único tipo que ganar unas décimas de `acc_av`.
5. **Limitaciones:** n = 4 + 4 en LES-AV; los saltos de FIVES miden coherencia, no corrección (un vaso entero mal clasificado tiene 0 saltos); LES-AV viene a 512 px en SMDG, así que el esqueleto es corto y los saltos por 1000 px salen más altos que en FIVES (2048 px). Siguiente paso posible: ampliar el barrido hacia λ < 0,3, ya que la elección quedó en el borde.

---

## 13. Disco óptico (notebook 05)

*(Estado: código terminado (`f993c0d`); **sin ejecutar** todavía.)*

- **Para qué:** el AVR de Knudtson se mide en la **zona B**, un anillo de 0,5 a 1 diámetro de disco desde el borde del disco, es decir, **de 2r a 3r desde el centro** (`disc_zone`).
- **Modelo:** la misma U-Net, con entrada RGB normalizada a **512 px** de FOV (el disco es grande y la red ve la imagen entera de una vez) y 1 salida. Si están los pesos de vasos, se copian las capas compatibles.
- **Datos:** busca solo en `/kaggle/input` carpetas de máscaras de disco (nombre con `disc`, `optic` u `OD`; descarta versiones recortadas y máscaras solo de copa) y empareja cada máscara con su imagen. Entiende máscaras de fondo blanco estilo REFUGE (255 fondo, 128 disco, 0 copa) y de fondo negro.
- **Plausibilidad:** se mide en train el cociente diámetro del disco / diámetro del FOV y se guarda en el checkpoint. Si la predicción no es plausible, se usa el **respaldo clásico** (`disc_classic`): la zona más brillante (L de L\*a\*b\* suavizada con una gaussiana del tamaño del disco), combinada con la **densidad de vasos** si se pasa la máscara (los grandes vasos salen del disco), dentro del FOV erosionado, con radio típico. `out['method']` indica qué se usó.
- **Evaluación prevista:** Dice/IoU, **error de centro / radio real** (lo que más importa para colocar bien la zona B) y error relativo del radio, comparando U-Net, clásico y combinación; aplicación a FIVES y a una muestra de EyePACS contando cuántas veces hace falta el respaldo.
- **Aviso para la memoria:** los datasets de disco no siempre identifican al paciente; la partición 70/15/15 es por imagen.

---

## 14. Copias de seguridad en Google Drive (`src/drive_backup.py`)

- **Problema:** si una sesión de Kaggle se corta, `/kaggle/working` se pierde (salvo que se guarde la versión).
- **Solución:** subir `last.pt`, `best.pt` e `history.csv` a `Mi unidad/oculomica_checkpoints/<modelo>/` cada N épocas y al terminar.
- **Seguridad:** OAuth de la propia cuenta con el permiso mínimo `drive.file` (la app solo ve lo que ella crea). Las credenciales van **solo** en los Secrets de Kaggle (`GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`, `GDRIVE_REFRESH_TOKEN`); nunca en el código, en git ni en un chat. La app debe estar publicada "en producción" para que el token no caduque a los 7 días. Guía paso a paso en `docs/drive_kaggle.md`.
- **Robustez:** si falta algo o falla la subida, **avisa y el entrenamiento sigue**. Eso es exactamente lo que pasó en el notebook 01 (§8.3).
- **Reanudar:** subir `last.pt` y `best.pt` como dataset y poner la ruta en `RESUME_FROM`.

---

## 15. Estado de los experimentos frente al plan

| Exp. | Qué mide | Criterio del plan | Estado | Resultado |
|---|---|---|---|---|
| E0 | Filtro de calidad vs. etiquetas | AUC ≥ 0,8 | código listo; sin resultados en el repo | — |
| **E1** | Segmentación en el test de FIVES | U-Net Dice ≥ 0,88 y mejor que Frangi | **hecho** (U-Net estándar y Frangi; faltan U-Net mejorada y AutoMorph) | **Dice 0,892 frente a 0,439; Wilcoxon p < 1e-10; gana en 200/200** |
| E2 | Segmentación por subgrupos | ver dónde falla | **hecho por enfermedad**; falta por calidad | glaucoma es el peor grupo para ambos métodos |
| E3 | Generalización a DRIVE/CHASE | Dice ≥ 0,75 | pendiente | — |
| E4 | ICC de biomarcadores | ICC ≥ 0,75 | pendiente (Joel/Jorge) | — |
| E5 | A/V, disco y AVR | ICC del AVR ≥ 0,6 | **A/V hecho en LES-AV** (el plan decía RITE), con posproceso de coherencia; disco y AVR pendientes | acc A/V 0,898 (n = 4); saltos −74,5 % con coherencia |
| E6 | Biomarcadores vs. grado de RD | p < 0,05 corregido | pendiente; partición por paciente lista | — |
| E7 | U-Net vs. AutoMorph en EyePACS | informativo | pendiente | — |
| E8 | Clasificador de RD | biomarcadores > azar | pendiente | — |
| E9 | Interpretabilidad | cualitativo | pendiente | — |

**Hitos del plan:** Hito 1 (U-Net con Dice de validación ≥ 0,85) superado con 0,924. Del Hito 2: U-Net con Dice test ≥ 0,88 cumplido con la U-Net estándar, sin necesidad de ResNet34; arteria/vena con modelo propio hecho; disco pendiente.

---

## 16. Decisiones de diseño y su justificación

1. **Normalizar el tamaño por el diámetro del FOV (1024 px)** y no por el tamaño de la imagen: los vasos tienen el mismo grosor en píxeles en todos los datasets, así que un modelo entrenado en FIVES puede aplicarse a EyePACS/DRIVE y los biomarcadores en píxeles son comparables.
2. **Métricas siempre dentro del FOV:** fuera del FOV todo es fondo y se acierta trivialmente; incluirlo inflaría especificidad y accuracy.
3. **Accuracy no se usa como métrica principal:** con ~10 % de vaso, "todo fondo" da ~0,90. Frangi tiene accuracy 0,908 con un Dice de 0,439.
4. **Elegir todo en validación, nunca en test:** umbral de la U-Net (0,49), normalización, sigmas y umbral de Frangi, λ de la coherencia A/V. Elegirlo en test inflaría el resultado final.
5. **Darle a Frangi sus mejores opciones** (percentil, histéresis, escalas finas) antes de compararlo: evita la crítica de rival débil puesto a propósito y hace más creíble la conclusión de H1.
6. **Normalizar Frangi por percentil y no por máximo:** un único pico (borde del disco) no debe decidir la escala de todos los vasos.
7. **Wilcoxon pareado** para comparar métodos: las mismas 200 imágenes con los dos métodos; las diferencias por imagen no son normales.
8. **DiceBCE** como pérdida: la BCE estabiliza; el Dice combate el desequilibrio vaso/fondo.
9. **Ventanas solapadas con peso gaussiano** en inferencia: sin solapamiento aparecen discontinuidades en los bordes de las teselas.
10. **Volver a la mejor época al parar:** la última época no es la mejor; se usa la de mayor Dice de validación.
11. **Partición de EyePACS por paciente:** los dos ojos de un paciente no son independientes.
12. **RGB para arteria/vena (no el verde) y sin cambiar el tono en el aumento:** el color es la pista principal para distinguir arterias de venas.
13. **Transfer learning desde la U-Net de vasos** para A/V y disco: con 14 imágenes de A/V, empezar de cero sería mucho peor; la red ya sabe dónde hay vasos.
14. **Ignorar cruces y dudosos** en la pérdida y en las métricas A/V: no tienen una única respuesta correcta.
15. **`acc_av` sobre los vasos manuales** además del Dice: separa "¿clasifica bien arteria/vena?" de "¿detecta el vaso?".
16. **Coherencia A/V como posproceso sin reentrenar:** usa conocimiento anatómico (un vaso no cambia de tipo) con técnicas clásicas (esqueleto, grafo, laplaciana), es barato y se puede activar o desactivar con un parámetro.
17. **Guardar métricas y probabilidades intermedias** (`.npy`, métricas de calidad): permite recalibrar umbrales sin repetir lo caro.
18. **Pesos fuera de git** y en datasets de Kaggle; **credenciales solo en Secrets**.
19. **Formato largo** en todos los CSV: un solo formato para todos los métodos y métricas.

---

## 17. Incidencias y lecciones aprendidas

- **Sesión interactiva frente a versión guardada.** El 01, el 02 y el Frangi se ejecutaron en sesiones interactivas; sus ficheros solo existían mientras la sesión estaba viva y la pestaña *Output* del notebook salía vacía. Hubo que recuperar los pesos y resultados desde la propia sesión antes de apagarla (una celda que empaqueta `checkpoints/`, `results/`, `weights/` y las máscaras de test en un zip con enlace de descarga). El 03 ya se lanzó como versión guardada y sus ficheros quedaron en *Output*. **Lección:** entrenamientos y evaluaciones finales siempre con *Save & Run All*.
- **Las copias en Drive no estaban activas** (faltaban los Secrets). El diseño de "avisar y seguir" evitó perder el entrenamiento, pero los pesos solo estuvieron a salvo cuando se descargaron. **Lección:** configurar los Secrets antes del próximo entrenamiento largo.
- **Una versión guardada del 01 falló** por no tener FIVES como input. Los mensajes de error claros (`Esperaba 1 carpeta train/Original…`, `No encuentro src/…`) hicieron el diagnóstico inmediato.
- **Cuota de GPU:** las sesiones interactivas siguen consumiendo GPU aunque el entrenamiento haya terminado. Se pararon manualmente al acabar.
- **Descargas desde Kaggle:** el explorador de ficheros del editor no siempre lista las carpetas; la solución fiable fue empaquetar en zip desde una celda.
- **Finales de línea:** los notebooks editados en Windows y en Kaggle generaban cambios CRLF/LF; `.gitattributes` fuerza LF.

---

## 18. Dónde está cada fichero

| Qué | Dónde | En git |
|---|---|---|
| Código común | `src/` | sí |
| Notebooks | `notebooks/` | sí |
| Particiones | `splits/split_fives.csv`, `split_dr_resized.csv`, `split_av.csv` | sí |
| Selección y resultados de Frangi | `results/frangi_umbral.json`, `results/seg_frangi_fives.csv` | sí |
| Resultados de la U-Net estándar (val y test) | `results/seg_unet_std_fives.csv` | sí |
| Resultados A/V en test | `results/av_unet_test.csv` | sí |
| Coherencia A/V (LES-AV y saltos en FIVES) | `results/av_refine_lesav.csv`, `results/av_refine_fives_saltos.csv` | sí |
| Pesos U-Net de vasos | `checkpoints/unet_std/` (`best.pt`, `last.pt`, `history.csv`, `unet_std_final.pt`) y dataset de Kaggle `oculomica-pesos-unet` | **no** (`.gitignore`) |
| Pesos U-Net A/V | `checkpoints/av_unet/` (`best.pt`, `last.pt`, `history.csv`) y salida del notebook `03_arteria_vena` en Kaggle | **no** |
| Máscaras de test de la U-Net | `predicciones/unet_std/fives_test/masks/` (200 PNG) | **no** |
| Zips originales descargados de Kaggle | `checkpoints/*.zip` | **no** |
| Guía de Drive | `docs/drive_kaggle.md` | sí |

---

## 19. Pendientes y siguientes pasos

**Inmediatos (Mangel):**
1. ~~Ejecutar el notebook 03b con el modelo real~~ **hecho el 12/12** (§12.5). Opcional: ampliar el barrido a λ < 0,3, porque la elección quedó en el borde.
2. Publicar `unet_std_final.pt` (y el modelo A/V) como datasets de Kaggle compartidos con el grupo.
3. Ejecutar el **notebook 05** (disco óptico).
4. **U-Net mejorada** (ResNet34 + clDice) para la ablación de E1, si da tiempo (el objetivo de 0,88 ya se cumple con la estándar).
5. EyePACS: AutoMorph y nuestra U-Net (E6, E7), clasificador (E8, E9).

**Del resto del grupo / conjuntos:**
- Filtro de calidad (E0) y cruce de las imágenes que fallan (`122_G`, `123_G`, …) con sus métricas de calidad.
- Biomarcadores (Joel) y su validación ICC/Bland-Altman (Jorge, E4): completan H1 y H2.
- Generalización a DRIVE/CHASE (E3).
- Más datos de A/V (RAV, o LES-AV a resolución original desde *Retinal Vessel Fundus Dataset Collection*) para un test de A/V con más peso.

---

## 20. Preguntas probables en la defensa (con respuesta)

**¿Por qué la U-Net y no algo más moderno?** El benchmark de FIVES muestra que la U-Net estándar rinde casi igual que variantes más complejas; con ella ya superamos el objetivo (0,892 ≥ 0,88). La ablación con ResNet34 + clDice es la siguiente mejora planificada.

**¿No es injusto comparar con Frangi?** Le dimos sus mejores opciones: dos normalizaciones por percentil, dos juegos de escalas (incluido uno fino para capilares), umbral global y por histéresis, todo elegido en validación. Ninguna configuración pasó de 0,459 en validación y ninguna quedó en el borde del barrido.

**¿Por qué el Dice y no la accuracy?** Porque ~90 % de los píxeles del FOV son fondo: Frangi tiene accuracy 0,908 con Dice 0,439.

**¿Cómo sabéis que la diferencia es significativa?** Wilcoxon pareado por imagen: p < 1e-10 en todas las métricas y en cada enfermedad, y la U-Net gana en las 200 imágenes.

**¿Por qué falla en glaucoma?** Es el grupo con más dispersión para ambos métodos; las dos peores imágenes fallan con los dos, lo que apunta a la calidad de imagen. Lo comprobaremos con el filtro de calidad.

**¿Hay sobreajuste?** Validación 0,912 frente a test 0,892 (imagen completa); la pérdida de validación siguió bajando junto con la de train. En A/V, las curvas de train y validación también van juntas.

**¿Cómo se eligió el umbral 0,49?** Barriendo de 0,30 a 0,70 en validación y quedándonos con el máximo Dice medio por imagen. El test no se usó.

**¿Qué aporta la coherencia por segmentos si ya hay una red?** La red decide píxel a píxel y no sabe que un vaso no cambia de tipo. El posproceso impone esa regla anatómica con técnicas clásicas (esqueleto, grafo y regularización con la laplaciana) y en el caso sintético recupera un tramo entero mal clasificado (0,83 → 0,9999). Con el modelo real reduce los saltos arteria↔vena un 74,5 % en FIVES (40/40 imágenes, p = 1,8·10⁻¹²) sin cambiar la exactitud (`acc_av` en test 0,898 → 0,894, n = 4). No vende más acierto, sino vasos coherentes, que es lo que necesita el cálculo de calibres y del AVR.

**¿Por qué λ tan pequeño?** Se eligió en validación. Con λ grande, un error del grafo (una arteria y una vena unidas por error) propaga el color de un vaso al otro y `acc_av` cae (0,865 con λ = 30). La mayor parte de la ganancia ya la da el voto por segmento.

**¿Por qué no se cuentan los cruces en A/V?** En un cruce el píxel pertenece a la vez a una arteria y a una vena: no hay una única respuesta correcta.

**¿Por qué 4 imágenes de test en A/V?** LES-AV solo tiene 22 imágenes. Lo decimos como limitación; el siguiente paso es añadir RAV (206 imágenes).

---

## Anexo A · Tabla completa de la selección de Frangi en validación

`results/frangi_umbral.json` → `comparacion_val` (notebook 04, v3). Dice medio en validación (90 imágenes). `en_extremo` = el óptimo cayó en el borde del barrido de umbrales.

| Sigmas | Normalización | Binarización | Ratio bajo | Umbral alto | Umbral bajo | Dice val | En extremo |
|---|---|---|---|---|---|---|---|
| **0,5–6** | **p99** | **global** | — | **0,54** | — | **0,4589** | no |
| 0,5–6 | p99 | histéresis | 0,7 | 0,76 | 0,532 | 0,4589 | no |
| 1–7 | p99 | histéresis | 0,3 | 0,58 | 0,174 | 0,4578 | no |
| 1–7 | p99 | global | — | 0,18 | — | 0,4561 | no |
| 1–7 | p99 | histéresis | 0,7 | 0,26 | 0,182 | 0,4561 | no |
| 1–7 | p99 | histéresis | 0,5 | 0,36 | 0,180 | 0,4561 | no |
| 1–7 | p99,5 | global | — | 0,14 | — | 0,4537 | no |
| 0,5–6 | p99,5 | global | — | 0,52 | — | 0,4509 | no |
| 1–7 | max | global | — | 0,03 | — | 0,4365 | no |
| 0,5–6 | max | global | — | 0,50 | — | 0,4313 | no |
| 0,5–6 | p99 | histéresis | 0,5 | 0,80 | 0,400 | 0,4285 | **sí** |
| 0,5–6 | p99 | histéresis | 0,3 | 0,80 | 0,240 | 0,3613 | **sí** |

Configuración final guardada: `sigmas = 0,5…6`, `norm = 99`, `threshold = 0,54`, `threshold_low = None`, `min_size = 80`.

---

## Anexo B · Historial de entrenamiento de la U-Net estándar

`checkpoints/unet_std/history.csv`. Dice de validación sobre teselas de 512, umbral 0,5, dentro del FOV.

| Época | Pérdida train | Pérdida val | Dice val | s/época |
|---|---|---|---|---|
| 0 | 1,1211 | 1,0038 | 0,8770 | 184 |
| 1 | 0,8966 | 0,8438 | 0,8900 | 191 |
| 2 | 0,7505 | 0,6974 | 0,9024 | 191 |
| 3 | 0,6090 | 0,5836 | 0,9096 | 191 |
| 4 | 0,4943 | 0,4558 | 0,9191 | 191 |
| 5 | 0,4057 | 0,3518 | 0,9176 | 191 |
| 6 | 0,3378 | 0,2975 | 0,9125 | 190 |
| **7** | **0,2897** | **0,2448** | **0,9239** | 191 |
| 8 | 0,2566 | 0,2228 | 0,9219 | 191 |
| 9 | 0,2337 | 0,2028 | 0,9205 | 191 |
| 10 | 0,2216 | 0,1886 | 0,9208 | 191 |
| 11 | 0,2106 | 0,1768 | 0,9237 | 191 |
| 12 | 0,2054 | 0,1781 | 0,9193 | 191 |

Parada tras la época 12 (5 épocas sin superar 0,9239). Se recargaron los pesos de la época 7.

---

## Anexo C · Historial de entrenamiento de la U-Net arteria/vena

`checkpoints/av_unet/history.csv` (168 épocas, ~11 s cada una). Selección de épocas.

| Época | Pérdida train | Pérdida val | Dice arteria (val) | Dice vena (val) |
|---|---|---|---|---|
| 0 | 1,894 | 1,969 | 0,030 | 0,116 |
| 5 | 1,258 | 1,275 | 0,242 | 0,553 |
| 10 | 1,047 | 1,061 | 0,544 | 0,642 |
| 20 | 0,737 | 0,725 | 0,733 | 0,749 |
| 40 | 0,447 | 0,468 | 0,765 | 0,786 |
| 60 | 0,358 | 0,387 | 0,781 | 0,801 |
| 80 | 0,308 | 0,368 | 0,787 | 0,801 |
| 100 | 0,285 | 0,358 | 0,785 | 0,801 |
| 120 | 0,269 | 0,349 | 0,790 | 0,807 |
| **137** | **0,251** | **0,320** | **0,811** | **0,817** |
| 150 | 0,253 | 0,340 | 0,795 | 0,806 |
| 167 | 0,230 | 0,365 | 0,772 | 0,797 |

Parada en la época 167 (30 épocas sin superar la 137, paciencia 30).

---

## Anexo D · Métricas por imagen de arteria/vena en test

`results/av_unet_test.csv` (LES-AV, sin posproceso).

| Imagen | Dice arteria | Dice vena | acc A/V | Sens. arteria | Sens. vena |
|---|---|---|---|---|---|
| LES-AV-1 | 0,758 | 0,782 | 0,888 | 0,876 | 0,899 |
| LES-AV-10 | 0,744 | 0,803 | 0,878 | 0,836 | 0,921 |
| LES-AV-17 | 0,769 | 0,818 | 0,928 | 0,914 | 0,940 |
| LES-AV-21 | 0,743 | 0,835 | 0,896 | 0,849 | 0,936 |
| **Media** | **0,753** | **0,809** | **0,898** | **0,869** | **0,924** |

---

## Anexo E · Interfaces de `src/` (estado actual)

```python
# src/preprocess.py
fov_mask(img_rgb, threshold=None, erode_px=5) -> bool (H, W)
crop_to_fov(img, mask) -> (img_crop, mask_crop, bbox)          # bbox = (y0, y1, x0, x1)
green_clahe(img_rgb, fov=None, clip_limit=2.0, tile_grid_size=(8, 8)) -> uint8 (H, W)
crop_resize(img_rgb, fov, size=1024) -> (img, fov, bbox, scale)
preprocess(img_rgb, size=1024) -> dict(image, green_clahe, fov, bbox, scale)

# src/quality.py
quality_metrics(img_rgb, fov=None, size=1024) -> dict(brillo, contraste, nitidez, saturacion, fov_frac)
reasons_from_metrics(metrics, thresholds=None) -> list[str]
is_gradable(img_rgb, fov=None, thresholds=None) -> (bool, dict)

# src/classic.py
compute_frangi_response(img_rgb, fov=None, norm_size=1024, sigmas=range(1, 8), norm='max') -> float32 (H, W)
binarize_frangi(resp, fov, threshold, threshold_low=None, min_size=80) -> bool (H, W)
frangi_segment(img_rgb, fov=None, threshold=0.18, threshold_low=None, min_size=80,
               sigmas=range(1, 8), norm=99.0) -> bool (H, W)

# src/segmentation.py
load_model(weights) -> VesselSegmenter
predict_vessels(img_rgb) -> dict(mask, prob, fov)               # al tamaño original
segment_folder(in_dir, out_dir, segmenter=None, prob_format='npy', limit=None) -> list[str]

# src/av_disc.py
load_av_model(weights) -> AVSegmenter
predict_av(img_rgb, vessel_mask=None, refine=None, lam=1.0)
    -> dict(artery, vein, prob_artery, prob_vein, fov)
av_to_rgb(artery, vein, background=None) -> uint8 (H, W, 3)
load_disc_model(weights) -> DiscSegmenter
predict_disc(img_rgb, vessel_mask=None) -> dict(mask, center, radius, prob, fov, method)
disc_zone(center, radius, shape, inner=2.0, outer=3.0) -> bool (H, W)   # zona B: 2r–3r
disc_overlay(img_rgb, disc, zone=True) -> uint8 (H, W, 3)

# src/av_refine.py
refine_av(prob_artery, prob_vein, vessel_mask, mode='graph', lam=1.0, return_info=False)
    -> (artery, vein)  [+ info: grafo, s, x, area]
vessel_graph(vessel_mask, merge_radius=None, dir_radius=None, angle_min=140.0) -> dict

# src/drive_backup.py
DriveBackup(folder, subfolder=None, enabled=True).upload_many(paths, tag=None)
```

> **Diferencia con el plan:** el plan pedía `predict_disc -> dict(mask, center, diameter)`; la implementación devuelve `radius` (diámetro = 2 × radio). Joel debe tenerlo en cuenta al construir la zona B, o usar directamente `disc_zone`.
