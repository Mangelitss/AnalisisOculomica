import cv2
import numpy as np
from skimage.filters import frangi
from skimage.morphology import remove_small_objects
from src.preprocess import fov_mask, crop_to_fov, green_clahe


def compute_frangi_response(img_rgb: np.ndarray, fov: np.ndarray | None = None, norm_size: int = 1024, sigmas=range(1, 8)) -> np.ndarray:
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
    resp_norm = np.where(fov_norm, resp_norm, 0.0)
    max_val = float(resp_norm.max())
    if max_val > 0:
        resp_norm = resp_norm / max_val

    resp_crop = cv2.resize(resp_norm.astype(np.float32), (w_crop, h_crop), interpolation=cv2.INTER_LINEAR)
    resp_full = np.zeros((h_orig, w_orig), dtype=np.float32)
    resp_full[y_min:y_max, x_min:x_max] = resp_crop
    return np.where(fov, resp_full, 0.0)


def frangi_segment(img_rgb: np.ndarray, fov: np.ndarray | None = None, threshold: float = 0.12, min_size: int = 80) -> np.ndarray:
    fov = fov_mask(img_rgb) if fov is None else fov.astype(bool)
    resp = compute_frangi_response(img_rgb, fov=fov)
    mask = (resp >= threshold) & fov
    if min_size > 0 and np.any(mask):
       mask = remove_small_objects(mask, min_size=min_size)
    return (mask & fov).astype(bool)
