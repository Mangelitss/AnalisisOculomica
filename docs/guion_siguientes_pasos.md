# Guion: qué queda y en qué orden (parte de Mangel)

Estado a 12/12/2026: segmentación de vasos (M1–M4), arteria/vena con coherencia (M5, 03b) y biomarcadores de Joel integrados en `src/pipeline.py` están hechos. El disco óptico (notebook 05) se está entrenando en Kaggle.

```
05 disco ──► pesos a Kaggle ──► 07 EyePACS (M7) ──► 08 estadística (M8 / E6) ──► 09 clasificador (M9 / E8–E9)
                                     │
                                     └──► muestra_eyepacs.csv a Joel ──► AutoMorph con las mismas imágenes (M6) ──► E7
```

---

## Paso 1 · Cerrar el disco óptico (notebook 05)

1. Descargar de la pestaña Output: `weights/disc_unet_final.pt`, `results/disc_test.csv`, `splits/split_disco.csv`.
2. Comprobar en `disc_test.csv` que la U-Net mejora al clásico (Dice y error del centro) y que el error del radio es pequeño. Es lo que se cuenta en la memoria (E5, disco).
3. Commit + PR de la rama `disco/smdg-emparejado` (arreglo del emparejamiento de SMDG + resultados + notebook 07).

## Paso 2 · Subir los pesos que faltan a Kaggle

El notebook 07 necesita los tres modelos. En Kaggle abre **`oculomica-pesos-unet` → New Version** y añade, manteniendo `unet_std/best.pt`:

| Fichero local | Dónde ponerlo en el dataset |
|---|---|
| `checkpoints/av_unet/best.pt` | `av_unet/best.pt` |
| `weights/disc_unet_final.pt` (del paso 1) | `disc_unet_final.pt` |

Sin `av_unet` el AVR sale NaN. Sin el disco se usa el clásico, peor.

Comprueba también que el dataset con `src/` (`Frangi004`) está en la **versión nueva** (con `pipeline.py` y `biomarkers.py`). Si puedes, sube también `splits/split_dr_resized.csv` y, si existe, `results/umbrales_calidad.json` (notebook 00b).

## Paso 3 · EyePACS con nuestros modelos (notebook 07, M7)

1. Kaggle → **Code → New Notebook → File → Import Notebook** → `notebooks/07_eyepacs_biomarcadores.ipynb`.
2. **Add Input:** `Frangi004` (src), `oculomica-pesos-unet` (nueva versión), `diabetic-retinopathy-resized`.
3. **Settings → Accelerator → GPU T4**.
4. Prueba rápida: ejecuta a mano las secciones 1 y 2. Debe salir:
   - las tres rutas de pesos (vasos, A/V y disco) y `GPU: True`;
   - `grado 0..4: 300 elegidas` (si algún grado no llega, sale un aviso: no pasa nada, se usa lo que haya);
   - la tabla de descartes por calidad. **Apunta si un grado pierde muchas más imágenes que otro**: hay que comentarlo en la memoria.
5. Si todo cuadra: **Save Version → Save & Run All**. Unos 40–60 min para 1500 imágenes. Apaga la sesión interactiva.
6. Al terminar, descargar: `results/` (biomarcadores, info, calidad, resumen, figuras de revisión), `splits/muestra_eyepacs.csv` y `mascaras_eyepacs.zip`.
7. **Revisión a ojo** (lo pide el plan): mira las 5 figuras `revision_mascaras_grado*.png` y rellena `revision_mascaras_eyepacs.csv` (`ok` = 1/0 y comentario). Guarda 2–3 ejemplos buenos y 2–3 malos para la memoria.
8. Si se corta la sesión: sube `results/biomarcadores_eyepacs.csv` y `results/pipeline_eyepacs_info.csv` como input y relanza; retoma donde se quedó.

**Mándale a Joel `splits/muestra_eyepacs.csv`** para que AutoMorph (M6) procese exactamente las mismas imágenes; así E7 (acuerdo U-Net vs AutoMorph) compara imagen a imagen.

## Paso 4 · Estadística en EyePACS (notebook 08, M8 / E6)

Hace falta antes:
- de **Jorge**: `stats_utils.py` y la tabla de ICC de la validación (E4). Solo se analizan los biomarcadores con **ICC ≥ 0,75**;
- de **Paco**: nada nuevo; las métricas de calidad ya salen del notebook 07 (`calidad_muestra_eyepacs.csv`).

El notebook 08 hará, por biomarcador:
1. un ojo por paciente (ya garantizado por la muestra del 07);
2. Kruskal-Wallis entre los 5 grados, con corrección de Holm entre biomarcadores;
3. post-hoc de Dunn con Holm (qué grados difieren);
4. Spearman con el grado (tendencia);
5. tamaño del efecto ε²;
6. control: ¿cambian las métricas de calidad con el grado? Si cambian, un biomarcador podría reflejar calidad y no enfermedad.

Salidas: tabla con H, p corregido, ε², ρ y boxplots por grado (figura para la memoria). Criterio del plan: p < 0,05 corregido en al menos un biomarcador.

## Paso 5 · Clasificador del grado de RD (notebook 09, M9 / E8–E9)

Es lo primero que se recorta si no hay tiempo.

1. **Partición 70/30 por paciente** (semilla 42); el test es solo de la muestra del 07.
2. Tres modelos:
   - (a) **CNN** con la imagen. Se puede entrenar con el resto de EyePACS, **excluyendo a los pacientes del test**. Necesita GPU: unas 2–3 h;
   - (b) **regresión logística / random forest** solo con los biomarcadores validados (CPU, segundos);
   - (c) **combinación**: salida de la CNN + biomarcadores.
3. Métricas: **kappa cuadrático** (5 grados) y **AUC de RD referible** (grado ≥ 2), con IC 95 % por bootstrap.
4. **Grad-CAM** de la CNN superpuesto a la máscara de vasos (¿mira los vasos o las lesiones?) e **importancia por permutación** de los biomarcadores, junto con Joel (J9).

Criterio del plan: los biomarcadores, mejor que el azar.

## Paso 6 · Memoria y bitácora

Después de cada paso, actualizar `docs/bitacora_memoria.md` con las tablas y su interpretación (como en §12 para A/V).

---

## Cosas que hay que decirle al grupo

- **Joel**: (1) el calibre como 2·EDT sobreestima el grosor real en ~1 px (en sintéticas, AVR 0,666 en vez de 0,636); se corrige restando 1. (2) La dimensión fractal sobre el **esqueleto** da 1,18–1,31 en máscaras reales de FIVES, por debajo del 1,4–1,7 de su comentario. Puede deberse a que faltan vasos finos a 1024 px o al recorte de la caja del box-counting. Que lo revise antes de usarla (y que cite de dónde sale el rango de referencia). (3) La muestra de EyePACS para AutoMorph es `splits/muestra_eyepacs.csv`.
- **Jorge**: necesitamos su `stats_utils.py` y la lista de biomarcadores con ICC ≥ 0,75.
- **Paco**: el filtro de calidad se aplica al elegir la muestra; si tiene umbrales calibrados (`umbrales_calidad.json`), que los suba.
