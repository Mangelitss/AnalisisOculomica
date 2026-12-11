import cv2
import numpy as np
from skimage.filters import apply_hysteresis_threshold, frangi
from skimage.morphology import remove_small_objects
from src.preprocess import fov_mask, crop_to_fov, green_clahe


def normalize_response(resp: np.ndarray, fov: np.ndarray, norm="max") -> np.ndarray:
    """Lleva la respuesta de Frangi a [0, 1].
    norm='max'  -> divide entre el máximo dentro del FOV (versión original). Un solo punto muy
                   fuerte (p. ej. el borde del disco) aplasta todos los vasos hacia 0.
    norm=99.5   -> divide entre ese percentil dentro del FOV y recorta a 1: robusto a esos picos.
    norm=None   -> respuesta cruda, sin normalizar."""
    if norm is None or not np.any(fov):
        return resp.astype(np.float32)
    ref = float(resp[fov].max()) if norm == "max" else float(np.percentile(resp[fov], float(norm)))
    return np.clip(resp / ref, 0.0, 1.0).astype(np.float32) if ref > 0 else resp.astype(np.float32)


def compute_frangi_response(img_rgb: np.ndarray, fov: np.ndarray | None = None, norm_size: int = 1024, sigmas=range(1, 8),
                            norm="max") -> np.ndarray:
    """Respuesta de Frangi al tamaño original. `norm`: ver normalize_response() ('max' por defecto,
    como antes; un número = percentil dentro del FOV; None = sin normalizar)."""
    h_orig, w_orig = img_rgb.shape[:2]
    fov = fov_mask(img_rgb) if fov is None else fov.astype(bool)
    if not np.any(fov):
        return np.zeros((h_orig, w_orig), dtype=np.float32)

    img_crop, fov_crop, (y_min, y_max, x_min, x_max) = crop_to_fov(img_rgb, fov)
    h_crop, w_crop = fov_crop.shape
    fov_diam = max(h_crop, w_crop)

    scale = float(norm_size) / float(fov_diam) if fov_diam > 0 else 1.0
    new_w = max(1, int(round(w_crop * scale)))
    new_h = max(1, int(round(h_crop * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    img_norm = cv2.resize(img_crop, (new_w, new_h), interpolation=interp)
    fov_norm = cv2.resize(fov_crop.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST) > 0

    g_clahe = green_clahe(img_norm, fov=fov_norm)
    median_bg = int(np.median(g_clahe[fov_norm])) if np.any(fov_norm) else 0
    g_padded = np.where(fov_norm, g_clahe, median_bg).astype(np.float32) / 255.0

    resp_norm = frangi(g_padded, sigmas=sigmas, black_ridges=True)
    resp_norm = normalize_response(np.where(fov_norm, resp_norm, 0.0), fov_norm, norm)

    resp_crop = cv2.resize(resp_norm.astype(np.float32), (w_crop, h_crop), interpolation=cv2.INTER_LINEAR)
    resp_full = np.zeros((h_orig, w_orig), dtype=np.float32)
    resp_full[y_min:y_max, x_min:x_max] = resp_crop
    return np.where(fov, resp_full, 0.0)


def binarize_frangi(resp: np.ndarray, fov: np.ndarray, threshold: float, threshold_low: float | None = None,
                    min_size: int = 80) -> np.ndarray:
    """Pasa la respuesta normalizada de Frangi a máscara.
    threshold_low=None -> umbral global: vaso = resp >= threshold (lo de siempre).
    threshold_low < threshold -> histéresis: los píxeles >= threshold son semillas seguras y los que
        están entre threshold_low y threshold solo se aceptan si tocan una semilla. Así se siguen los
        vasos finos (respuesta baja) que salen de un vaso claro, sin aceptar manchas débiles sueltas.
    Después se quitan objetos de menos de min_size píxeles y se recorta al FOV."""
    fov = fov.astype(bool)
    if threshold_low is None or threshold_low >= threshold:
        mask = resp >= threshold
    else:
        mask = apply_hysteresis_threshold(resp, threshold_low, threshold)
    mask &= fov
    if min_size > 0 and np.any(mask):
        mask = remove_small_objects(mask, min_size=min_size)
    return mask.astype(bool)


def frangi_segment(img_rgb: np.ndarray, fov: np.ndarray | None = None, threshold: float = 0.18,
                   threshold_low: float | None = None, min_size: int = 80, sigmas=range(1, 8),
                   norm=99.0) -> np.ndarray:
    """Segmentación completa con Frangi. Los valores por defecto son los elegidos en validación con el
    umbral global (notebook 04: p99, umbral 0,18). Si el notebook 04 elige otra configuración, pásala
    aquí (la guarda en results/frangi_umbral.json)."""
    fov = fov_mask(img_rgb) if fov is None else fov.astype(bool)
    resp = compute_frangi_response(img_rgb, fov=fov, sigmas=sigmas, norm=norm)
    return binarize_frangi(resp, fov, threshold, threshold_low, min_size)
