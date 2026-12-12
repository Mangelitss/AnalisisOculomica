"""
Pipeline completo de una retinografía: modelos de Mangel -> biomarcadores de Joel.

    from src.pipeline import load_models, analyze_image, to_long
    load_models(vessel='/ruta/unet_std/best.pt', av='/ruta/av_unet/best.pt', disc='/ruta/disc_unet/best.pt')
    r = analyze_image(img_rgb)                 # img_rgb: (H, W, 3) uint8 RGB, cualquier tamaño
    r['metrics']  -> dict con los 14 biomarcadores (mismos nombres que el notebook calculos de Joel):
                     dm_mean, dm_median, dm_wmean, soam_mean, density, fractal_dim, n_segments,
                     width_mean, width_median, crae, crve, avr, n_arteries, n_veins
                     + disc_method (unet / clasico / unet_vacio)
    r['vessel'], r['artery'], r['vein'], r['fov'], r['disc']   máscaras a la escala normalizada
    filas = to_long(r['metrics'], imagen='10_left.jpeg', dataset='EyePACS', subconjunto='muestra',
                    metodo='unet_std')        # formato largo: imagen, dataset, subconjunto, metodo, metrica, valor

Pasos:
1. **Normalización de escala**: se recorta al FOV y se reescala para que el FOV mida `size` px (1024,
   igual que en el entrenamiento). Así los biomarcadores en píxeles (SOAM, calibres, longitud mínima
   de segmento de 10 px) son comparables entre FIVES (2048 px), EyePACS (tamaños variados) o DRIVE.
2. Vasos con la U-Net (predict_vessels).
3. Arteria/vena **solo sobre los vasos de la U-Net** (así los calibres del AVR salen de la misma
   máscara que el resto de biomarcadores), con coherencia por segmentos y vecinos (graph, lam=0.3,
   el valor elegido en validación en el notebook 03b).
4. Disco óptico (U-Net de disco o, si no hay modelo o la predicción no es plausible, el clásico).
5. Biomarcadores con src/biomarkers.py de Joel: vessel_biomarkers, vessel_widths y avr (zona B).

Sin modelos cargados de A/V o de disco se calculan igualmente los biomarcadores de vasos y el AVR
queda en NaN (o se usa el disco clásico). Se puede pasar una máscara de vasos ya hecha
(`vessel_mask`, p. ej. la manual o la de Frangi) para medir biomarcadores de otro método con
exactamente el mismo código.
"""
import numpy as np

from src.preprocess import crop_resize, fov_mask
from src import segmentation as seg
from src import av_disc
from src.biomarkers import vessel_biomarkers, vessel_widths, avr

SIZE = 1024
AV_REFINE, AV_LAM = 'graph', 0.3
METRICS = ('dm_mean', 'dm_median', 'dm_wmean', 'soam_mean', 'density', 'fractal_dim', 'n_segments',
           'width_mean', 'width_median', 'crae', 'crve', 'avr', 'n_arteries', 'n_veins')

_MODELS = dict(vessel=None, av=None, disc=None)


def load_models(vessel=None, av=None, disc=None, **kwargs):
    """Carga los modelos que se pasen (rutas a checkpoints). Los que no se pasen quedan como estaban."""
    if vessel:
        _MODELS['vessel'] = seg.VesselSegmenter(vessel, **kwargs)
    if av:
        _MODELS['av'] = av_disc.AVSegmenter(av, **kwargs)
    if disc:
        _MODELS['disc'] = av_disc.DiscSegmenter(disc, device=kwargs.get('device'))
    return dict(_MODELS)


def normalize(img_rgb, size=SIZE, mask=None):
    """Recorta al FOV y reescala (FOV = size px). Si se da una máscara de la imagen original, se lleva
    a la misma escala (vecino más próximo). Devuelve (img_n, fov_n, mask_n o None, scale)."""
    fov0 = fov_mask(img_rgb)
    img_n, fov_n, (y0, y1, x0, x1), scale = crop_resize(img_rgb, fov0, size)
    mask_n = None
    if mask is not None:
        import cv2
        m = mask[y0:y1, x0:x1].astype(np.uint8)
        mask_n = cv2.resize(m, (img_n.shape[1], img_n.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return img_n, fov_n, mask_n, scale


def biomarkers_from_masks(vessel, fov, artery=None, vein=None, disc_center=None, disc_diameter=None):
    """Los 14 biomarcadores de Joel a partir de máscaras ya hechas (todas a la misma escala)."""
    m = dict(vessel_biomarkers(vessel, fov))
    w = vessel_widths(vessel & fov)
    m['width_mean'] = float(np.mean(w)) if len(w) else np.nan
    m['width_median'] = float(np.median(w)) if len(w) else np.nan
    res = dict(crae=np.nan, crve=np.nan, avr=np.nan, n_arteries=0, n_veins=0)
    if artery is not None and vein is not None and disc_center is not None and disc_diameter:
        res = avr(artery, vein, disc_center, float(disc_diameter))
    m.update(res)
    return m


def analyze_image(img_rgb, vessel_mask=None, size=SIZE, refine=AV_REFINE, lam=AV_LAM, models=None):
    """Imagen RGB -> máscaras normalizadas + biomarcadores. vessel_mask (opcional, tamaño original)
    sustituye a la U-Net de vasos; A/V y disco se siguen calculando con los modelos."""
    M = models or _MODELS
    img_n, fov_n, vmask_n, scale = normalize(img_rgb, size, vessel_mask)
    if vmask_n is None:
        if M['vessel'] is None:
            raise RuntimeError('No hay modelo de vasos: llama a load_models(vessel=...) o pasa vessel_mask')
        vmask_n = M['vessel'].predict(img_n)['mask']
    vmask_n = vmask_n & fov_n

    artery = vein = None
    if M['av'] is not None:
        av = M['av'].predict(img_n, vessel_mask=vmask_n, refine=refine, lam=lam)
        artery, vein = av['artery'], av['vein']

    disc = (M['disc'].predict(img_n, vessel_mask=vmask_n) if M['disc'] is not None
            else av_disc.disc_classic(img_n, vmask_n))
    diameter = disc.get('diameter') or (2 * disc['radius'] if disc.get('radius') else None)

    metrics = biomarkers_from_masks(vmask_n, fov_n, artery, vein, disc.get('center'), diameter)
    metrics['disc_method'] = disc.get('method')
    return dict(metrics=metrics, image=img_n, fov=fov_n, vessel=vmask_n, artery=artery, vein=vein,
                disc=disc, scale=scale)


def to_long(metrics, imagen, dataset, subconjunto, metodo):
    """dict de biomarcadores -> filas en formato largo (el formato de results/ del grupo)."""
    return [dict(imagen=imagen, dataset=dataset, subconjunto=subconjunto, metodo=metodo,
                 metrica=k, valor=metrics[k]) for k in METRICS if k in metrics]
