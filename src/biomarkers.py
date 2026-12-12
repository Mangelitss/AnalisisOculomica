"""Biomarcadores vasculares — Joel.

Código original del notebook `notebooks/calculos.ipynb` (celda %%writefile), movido aquí para que
lo use todo el grupo con `from src.biomarkers import ...`. Interfaz del plan (sección 7.3):

    vessel_biomarkers(mask, fov) -> dict(dm_mean, dm_median, dm_wmean, soam_mean,
                                         density, fractal_dim, n_segments)
    vessel_widths(mask)          -> array con el calibre (px) de cada segmento
    avr(artery_mask, vein_mask, disc_center, disc_diameter)
                                 -> dict(crae, crve, avr, n_arteries, n_veins)

disc_center = (x, y) en píxeles; la zona B va de 1·DD a 1,5·DD del centro (= 2r a 3r, igual que
src.av_disc.disc_zone). Las medidas en píxeles (SOAM, calibres, segmentos mínimos de 10 px)
dependen de la resolución: calcularlas sobre imágenes normalizadas (FOV de 1024 px, ver
src.pipeline).
"""
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.morphology import remove_small_holes, skeletonize
from skan import Skeleton, summarize

# convierte la mascara de vasos con grosor variable en unhilo de 1 pixel
def clean_and_skeletonize(mask: np.ndarray, hole_area: int = 16, spur_length: int = 8) -> np.ndarray:
    mask_bool = np.asarray(mask, dtype=bool)
    if not np.any(mask_bool):
        return np.zeros_like(mask_bool, dtype=bool)

    filled = remove_small_holes(mask_bool, area_threshold=hole_area) #rellena agujeros internosd e menos de 16 pixeles
    skel = skeletonize(filled)

    for _ in range(3):
        if np.sum(skel) < 10:
            break
        try:
            skel_obj = Skeleton(skel)
            branch_data = summarize(skel_obj, separator='-')
        except ValueError:
            break

        spurs = branch_data[
            (branch_data['branch-type'] == 1) &
            (branch_data['branch-distance'] < spur_length)
        ]
        if spurs.empty:
            break

        for idx in spurs.index:
            coords = skel_obj.path_coordinates(idx)
            for r, c in coords[:-1]:
                skel[int(r), int(c)] = False

        skel = skeletonize(skel) #adelgaza morfologicamente erosionando las capas exteriores de fuera hacia dentro sin romper conectividad

    return skel

#se usa para convertir la matriz de pixeles en un grafo
# - un pixel con 1 vecino es un extremo (punta)
# - un pixel con 2 vecinos es parte del cuerpo del segemnto
# - un pixel con 3 o max vecinos es una bifurcación
def extract_segments(skel: np.ndarray, min_length: int = 10):
    if np.sum(skel) < min_length:
        return [], pd.DataFrame()

    try:
        skel_obj = Skeleton(skel)
        branch_data = summarize(skel_obj, separator='-')
    except ValueError:
        return [], pd.DataFrame()

    valid_branches = branch_data[branch_data['branch-distance'] >= min_length].copy()
    segments = [skel_obj.path_coordinates(idx) for idx in valid_branches.index]
    return segments, valid_branches


    
def compute_dm(coords: np.ndarray) -> float:
    if len(coords) < 2:
        return np.nan
    diffs = np.diff(coords, axis=0)
    arc_length = np.sum(np.linalg.norm(diffs, axis=1))
    chord_length = np.linalg.norm(coords[-1] - coords[0])
    if chord_length < 1e-6:
        return np.nan
    return float(arc_length / chord_length)


def compute_soam(coords: np.ndarray, smooth_window: int = 5) -> float:
    n = len(coords)
    if n < 5:
        return np.nan

    if n >= smooth_window:
        kernel = np.ones(smooth_window) / smooth_window
        pad = smooth_window // 2
        y_pad = np.pad(coords[:, 0], pad, mode='edge')
        x_pad = np.pad(coords[:, 1], pad, mode='edge')
        y_smooth = np.convolve(y_pad, kernel, mode='valid')[:n]
        x_smooth = np.convolve(x_pad, kernel, mode='valid')[:n]
        pts = np.column_stack([y_smooth, x_smooth])
    else:
        pts = coords.astype(float)

    vecs = np.diff(pts, axis=0)
    norms = np.linalg.norm(vecs, axis=1)
    arc_length = np.sum(norms)
    if arc_length < 1e-6:
        return np.nan

    valid = norms > 1e-6
    vecs = vecs[valid]
    norms = norms[valid]
    if len(vecs) < 2:
        return 0.0

    unit_vecs = vecs / norms[:, None]
    dot_products = np.sum(unit_vecs[:-1] * unit_vecs[1:], axis=1)
    dot_products = np.clip(dot_products, -1.0, 1.0)
    angles = np.arccos(dot_products)
    return float(np.sum(angles) / arc_length)

# densidad vascular sin contar las esquinas negras de la retinografía
# (fractal_dim) mide la complejidad y capacidad de llenado del espacio del árbol vascular (en retinas sanas suele estar entre 1,4 y 1,7; en retinopatía diabética avanzada puede alterarse por pérdida capilar o neovascularización)
def fractal_dimension_boxcount(skel: np.ndarray, fov: np.ndarray = None) -> float:
    img = skel.astype(bool)
    if fov is not None:
        img = img & fov.astype(bool)

    if np.sum(img) < 10:
        return np.nan

    rows = np.any(img, axis=1)
    cols = np.any(img, axis=0)
    img = img[rows][:, cols]

    min_dim = min(img.shape)
    if min_dim < 16:
        return np.nan

    max_exp = int(np.floor(np.log2(min_dim / 2)))
    if max_exp < 2:
        return np.nan

    sizes = 2 ** np.arange(1, max_exp + 1)
    counts = []
    for size in sizes:
        h = (img.shape[0] // size) * size
        w = (img.shape[1] // size) * size
        sub = img[:h, :w]
        blocks = sub.reshape(h // size, size, w // size, size)
        n_boxes = np.sum(np.any(blocks, axis=(1, 3)))
        counts.append(n_boxes)

    counts = np.array(counts, dtype=float)
    valid = counts > 0
    if np.sum(valid) < 2:
        return np.nan

    coeffs = np.polyfit(np.log(sizes[valid]), np.log(counts[valid]), 1)
    return float(-coeffs[0])


def vessel_biomarkers(mask: np.ndarray, fov: np.ndarray) -> dict:
    mask_bool = np.asarray(mask, dtype=bool)
    fov_bool = np.asarray(fov, dtype=bool) if fov is not None else np.ones_like(mask_bool, dtype=bool)

    fov_area = np.sum(fov_bool)
    if fov_area == 0 or not np.any(mask_bool & fov_bool):
        return {
            "dm_mean": np.nan, "dm_median": np.nan, "dm_wmean": np.nan,
            "soam_mean": np.nan, "density": 0.0, "fractal_dim": np.nan,
            "n_segments": 0
        }

    density = float(np.sum(mask_bool & fov_bool) / fov_area)
    skel = clean_and_skeletonize(mask_bool & fov_bool)
    segments, _ = extract_segments(skel, min_length=10)

    n_segments = len(segments)
    if n_segments == 0:
        return {
            "dm_mean": np.nan, "dm_median": np.nan, "dm_wmean": np.nan,
            "soam_mean": np.nan, "density": density,
            "fractal_dim": fractal_dimension_boxcount(skel, fov_bool),
            "n_segments": 0
        }

    dms, lengths, soams = [], [], []
    for coords in segments:
        diffs = np.diff(coords, axis=0)
        arc_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
        dm = compute_dm(coords)
        soam = compute_soam(coords)
        if not np.isnan(dm):
            dms.append(dm)
            lengths.append(arc_len)
        if not np.isnan(soam):
            soams.append(soam)

    dms = np.array(dms, dtype=float)
    lengths = np.array(lengths, dtype=float)
    soams = np.array(soams, dtype=float)

    return {
        "dm_mean": float(np.mean(dms)) if len(dms) > 0 else np.nan,
        "dm_median": float(np.median(dms)) if len(dms) > 0 else np.nan,
        "dm_wmean": float(np.sum(dms * lengths) / np.sum(lengths)) if np.sum(lengths) > 0 else np.nan,
        "soam_mean": float(np.mean(soams)) if len(soams) > 0 else np.nan,
        "density": density,
        "fractal_dim": fractal_dimension_boxcount(skel, fov_bool),
        "n_segments": int(n_segments),
    }


def vessel_widths(mask: np.ndarray) -> np.ndarray:
    mask_bool = np.asarray(mask, dtype=bool)
    if not np.any(mask_bool):
        return np.array([], dtype=float)

    dist_map = ndimage.distance_transform_edt(mask_bool)
    skel = clean_and_skeletonize(mask_bool)
    segments, _ = extract_segments(skel, min_length=10)

    calibres = []
    for coords in segments:
        rows = np.round(coords[:, 0]).astype(int)
        cols = np.round(coords[:, 1]).astype(int)
        diameters = 2.0 * dist_map[rows, cols]
        calibres.append(float(np.median(diameters)))

    return np.array(calibres, dtype=float)


#
def _knudtson_iterative(widths: np.ndarray, factor: float) -> float:
    w = np.sort(np.asarray(widths, dtype=float))[::-1]
    if len(w) == 0:
        return np.nan

    while len(w) > 1:
        next_round = []
        n = len(w)
        pairs = n // 2
        for i in range(pairs):
            w1 = w[i]
            w2 = w[n - 1 - i]
            next_round.append(factor * np.sqrt(w1**2 + w2**2))
        if n % 2 == 1:
            next_round.append(w[pairs])
        w = np.sort(np.array(next_round, dtype=float))[::-1]

    return float(w[0])


def _zone_b_calibres(mask: np.ndarray, disc_center: tuple, disc_diameter: float, top_k: int = 6) -> np.ndarray:
    mask_bool = np.asarray(mask, dtype=bool)
    if not np.any(mask_bool) or disc_diameter <= 0:
        return np.array([], dtype=float)

    dist_map = ndimage.distance_transform_edt(mask_bool)
    skel = clean_and_skeletonize(mask_bool)
    segments, _ = extract_segments(skel, min_length=10)

    if not segments:
        return np.array([], dtype=float)

    cx, cy = disc_center
    r_inner = 1.0 * disc_diameter
    r_outer = 1.5 * disc_diameter

    zone_b_calibres = []
    for coords in segments:
        rows = np.round(coords[:, 0]).astype(int)
        cols = np.round(coords[:, 1]).astype(int)
        dists_to_center = np.sqrt((cols - cx)**2 + (rows - cy)**2)

        in_zone_b = (dists_to_center >= r_inner) & (dists_to_center <= r_outer)
        if np.any(in_zone_b):
            diameters = 2.0 * dist_map[rows[in_zone_b], cols[in_zone_b]]
            zone_b_calibres.append(float(np.median(diameters)))

    if not zone_b_calibres:
        return np.array([], dtype=float)

    zone_b_calibres = np.sort(np.array(zone_b_calibres, dtype=float))[::-1]
    return zone_b_calibres[:top_k]


def avr(artery_mask: np.ndarray, vein_mask: np.ndarray, disc_center: tuple, disc_diameter: float) -> dict:
    art_widths = _zone_b_calibres(artery_mask, disc_center, disc_diameter, top_k=6)
    vein_widths = _zone_b_calibres(vein_mask, disc_center, disc_diameter, top_k=6)

    crae = _knudtson_iterative(art_widths, factor=0.88)
    crve = _knudtson_iterative(vein_widths, factor=0.95)

    if np.isnan(crae) or np.isnan(crve) or crve == 0:
        avr_val = np.nan
    else:
        avr_val = float(crae / crve)

    return {
        "crae": crae,
        "crve": crve,
        "avr": avr_val,
        "n_arteries": int(len(art_widths)),
        "n_veins": int(len(vein_widths)),
    }