import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes


def fov_mask(img_rgb: np.ndarray, threshold: int | None = None, erode_px: int = 5) -> np.ndarray:
    red = img_rgb[:, :, 0]
    if threshold is None:
        otsu_val, _ = cv2.threshold(red, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh_val = int(np.clip(otsu_val * 0.4, 8, 30))
    else:
        thresh_val = threshold

    binary = (red > thresh_val).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return np.zeros(red.shape, dtype=bool)

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = binary_fill_holes(labels == largest_label)

    if erode_px > 0:
        kernel_size = 2 * erode_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.erode(mask.astype(np.uint8), kernel, iterations=1).astype(bool)

    return mask.astype(bool)


def crop_to_fov(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    ys, xs = np.where(mask)
    if len(ys) == 0 or len(xs) == 0:
        h, w = mask.shape[:2]
        return img.copy(), mask.copy(), (0, h, 0, w)
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    return img[y_min:y_max, x_min:x_max].copy(), mask[y_min:y_max, x_min:x_max].copy(), (y_min, y_max, x_min, x_max)


def green_clahe(img_rgb: np.ndarray, fov: np.ndarray | None = None, clip_limit: float = 2.0, tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    green = img_rgb[:, :, 1].copy()
    if fov is None:
        fov = fov_mask(img_rgb)
    if np.any(fov):
        median_val = int(np.median(green[fov]))
        green_padded = np.where(fov, green, median_val).astype(np.uint8)
    else:
        green_padded = green
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced = clahe.apply(green_padded)
    return np.where(fov, enhanced, 0).astype(np.uint8)


def crop_resize(img_rgb: np.ndarray, fov: np.ndarray, size: int = 1024):
    """Recorta al FOV y reescala para que el diámetro del FOV mida `size` píxeles.
    Devuelve (img_resized, fov_resized, bbox, scale). La usan preprocess() y quality_metrics()."""
    img_crop, fov_crop, bbox = crop_to_fov(img_rgb, fov)
    h_crop, w_crop = fov_crop.shape
    fov_diameter = max(h_crop, w_crop)

    if fov_diameter == 0:
        return img_crop, fov_crop, bbox, 1.0
    scale = float(size) / float(fov_diameter)
    new_w = max(1, int(round(w_crop * scale)))
    new_h = max(1, int(round(h_crop * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    img_resized = cv2.resize(img_crop, (new_w, new_h), interpolation=interp)
    fov_resized = cv2.resize(fov_crop.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST) > 0
    return img_resized, fov_resized, bbox, scale


def preprocess(img_rgb: np.ndarray, size: int = 1024) -> dict:
    fov_orig = fov_mask(img_rgb)
    img_resized, fov_resized, bbox, scale = crop_resize(img_rgb, fov_orig, size)
    g_clahe = green_clahe(img_resized, fov=fov_resized)
    return {"image": img_resized, "green_clahe": g_clahe, "fov": fov_resized, "bbox": bbox, "scale": scale}
