"""
Filtro de calidad de retinografías.

Las métricas se calculan sobre la imagen NORMALIZADA (recortada al FOV y reescalada a un FOV
de `size` píxeles de diámetro, como en preprocess()). Así la nitidez y el contraste no dependen
de la resolución de cada dataset (FIVES 2048, EyePACS ~1024, DRIVE 565) y un mismo umbral vale
para todos. fov_frac se mide en la imagen original (qué parte de la foto ocupa la retina).

Los umbrales por defecto se revisan y ajustan en el notebook 00b (calibración del filtro).
"""
import cv2
import numpy as np

from src.preprocess import crop_resize, fov_mask

DEFAULT_THRESHOLDS = {
    "brillo_min": 25.0, "brillo_max": 215.0,
    "contraste_min": 12.0, "nitidez_min": 15.0,
    "saturacion_max": 0.25, "fov_frac_min": 0.35,
}


def quality_metrics(img_rgb: np.ndarray, fov: np.ndarray | None = None, size: int = 1024) -> dict:
    fov0 = fov_mask(img_rgb) if fov is None else fov.astype(bool)
    fov_frac = float(fov0.mean()) if fov0.size else 0.0
    if not np.any(fov0):
        return {"brillo": 0.0, "contraste": 0.0, "nitidez": 0.0, "saturacion": 1.0, "fov_frac": 0.0}

    img, fov, _, _ = crop_resize(img_rgb, fov0, size)        # misma escala para todos los datasets

    green = img[:, :, 1]
    vals = green[fov].astype(np.float32)
    brillo = float(np.mean(vals))
    contraste = float(np.std(vals))

    # Nitidez: varianza del Laplaciano dentro del FOV (sin el borde, que daría falsos bordes)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fov_inner = cv2.erode(fov.astype(np.uint8), kernel, iterations=1) > 0
    if not np.any(fov_inner):
        fov_inner = fov
    lap = cv2.Laplacian(green, cv2.CV_64F, ksize=3)
    nitidez = float(np.var(lap[fov_inner]))

    # Saturación: fracción de píxeles del FOV casi negros o quemados
    rgb_fov = img[fov]
    saturacion = float(np.mean(np.all(rgb_fov <= 5, axis=1) | np.any(rgb_fov >= 250, axis=1)))

    return {"brillo": brillo, "contraste": contraste, "nitidez": nitidez, "saturacion": saturacion,
            "fov_frac": fov_frac}


def reasons_from_metrics(metrics: dict, thresholds: dict | None = None) -> list:
    """Motivos de descarte a partir de unas métricas ya calculadas (permite recalibrar sin recalcular)."""
    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    reasons = []
    if metrics["brillo"] < t["brillo_min"]:
        reasons.append("muy_oscura")
    elif metrics["brillo"] > t["brillo_max"]:
        reasons.append("muy_quemada")
    if metrics["contraste"] < t["contraste_min"]:
        reasons.append("bajo_contraste")
    if metrics["nitidez"] < t["nitidez_min"]:
        reasons.append("desenfocada")
    if metrics["saturacion"] > t["saturacion_max"]:
        reasons.append("saturada")
    if metrics["fov_frac"] < t["fov_frac_min"]:
        reasons.append("fov_incompleto")
    return reasons


def is_gradable(img_rgb: np.ndarray, fov: np.ndarray | None = None, thresholds: dict | None = None) -> tuple[bool, dict]:
    fov = fov_mask(img_rgb) if fov is None else fov
    metrics = quality_metrics(img_rgb, fov)
    reasons = reasons_from_metrics(metrics, thresholds)
    gradable = len(reasons) == 0
    return gradable, {**metrics, "gradable": gradable, "reasons": reasons}
