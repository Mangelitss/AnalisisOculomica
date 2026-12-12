"""
Arteria/vena y disco óptico — Mangel.

Interfaz del grupo:
    predict_av(img_rgb) -> dict(artery, vein)      (+ prob_artery, prob_vein, fov)
    predict_disc(img_rgb) -> dict(mask, center, radius, diameter)   (+ prob, fov, method)
    disc_zone(center, radius, shape)  -> anillo de la zona B de Knudtson (2r-3r del centro)

DISCO ÓPTICO (notebook 05)
    U-Net de 1 salida sobre el RGB de preprocess() a 512 px de FOV (el disco es grande: no
    hace falta 1024). De la máscara se queda la componente conexa más grande y se resume
    como un círculo: centro = centroide, radio = radio del círculo de igual área.
    Si la red no da un disco plausible (nada, o un tamaño fuera del rango visto en
    entrenamiento), se usa el método CLÁSICO: zona más brillante del FOV (+ convergencia de
    vasos si se pasa vessel_mask) y un círculo de tamaño típico. out['method'] dice cuál se usó.

        from src.av_disc import load_disc_model, predict_disc, disc_zone
        load_disc_model('/ruta/disc_unet_final.pt')
        d = predict_disc(img_rgb, vessel_mask=vasos)       # vessel_mask opcional (solo respaldo)
        zona_b = disc_zone(d['center'], d['radius'], img_rgb.shape)

    Sin load_disc_model(), predict_disc() usa solo el método clásico.

--- Arteria/vena ---

Modelo: U-Net de 3 clases (0 fondo, 1 arteria, 2 vena) con softmax, inicializada con los
pesos de la U-Net de vasos y ajustada con RITE (notebook 03).

Dos modos:
    predict_av(img)                      -> la propia red decide fondo/arteria/vena (argmax)
    predict_av(img, vessel_mask=mask)    -> se usan los vasos de la U-Net de vasos (mejor
                                            entrenada, 510 imágenes) y la red A/V solo decide
                                            si cada píxel de vaso es arteria o vena.

Entrada de la red: out['image'] de preprocess() (RGB recortado al FOV), porque el color es una
pista clave para distinguir arteria de vena.

Uso (con la carpeta PADRE de src/ en sys.path):
    from src.av_disc import load_av_model, predict_av, av_to_rgb
    load_av_model('/ruta/av_unet_best.pt')
    out = predict_av(img_rgb, vessel_mask=predict_vessels(img_rgb)['mask'])
    plt.imshow(av_to_rgb(out['artery'], out['vein']))
"""
from contextlib import nullcontext

import cv2
import numpy as np
import torch

from scipy.ndimage import binary_fill_holes

from src.av_refine import refine_av
from src.preprocess import crop_resize, fov_mask
from src.segmentation import VesselSegmenter, build_model, prepare, to_original, _starts, _gaussian_weight

CLASSES = ('fondo', 'arteria', 'vena')


class AVSegmenter:
    """Carga un checkpoint de 3 clases y separa arterias y venas en imágenes RGB de cualquier tamaño."""

    def __init__(self, weights, device=None, stride=None, batch_size=8):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        ck = torch.load(weights, map_location='cpu', weights_only=False)
        self.config = ck.get('config', {})
        assert self.config.get('out_ch') == 3, 'Este checkpoint no es de arteria/vena (out_ch != 3)'
        self.model = build_model(self.config)
        self.model.load_state_dict(ck['model'])
        self.model.to(self.device).eval()
        self.size = self.config.get('size', 1024)
        self.patch = self.config.get('patch', 512)
        self.input_key = self.config.get('input', 'image')
        self.stride = stride or self.patch // 2
        self.batch_size = batch_size
        self._w = _gaussian_weight(self.patch)

    @torch.inference_mode()
    def probs_at_model_scale(self, x):
        """Probabilidades (H, W, 3) de fondo/arteria/vena, por ventanas solapadas con peso gaussiano."""
        P, H, W = self.patch, x.shape[0], x.shape[1]
        xp = np.pad(x, ((0, max(0, P - H)), (0, max(0, P - W)), (0, 0)))
        Hp, Wp = xp.shape[:2]
        coords = [(y, x0) for y in _starts(Hp, P, self.stride) for x0 in _starts(Wp, P, self.stride)]
        acc = np.zeros((Hp, Wp, 3), np.float32)
        wsum = np.zeros((Hp, Wp, 1), np.float32)
        w = self._w[..., None]
        for i in range(0, len(coords), self.batch_size):
            cb = coords[i:i + self.batch_size]
            batch = np.stack([xp[y:y + P, x0:x0 + P] for y, x0 in cb])
            t = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div(255).to(self.device)
            amp = (torch.autocast(device_type='cuda', dtype=torch.float16)
                   if self.device.type == 'cuda' else nullcontext())
            with amp:
                logits = self.model(t)
            probs = torch.softmax(logits.float(), dim=1).permute(0, 2, 3, 1).cpu().numpy()
            for (y, x0), p in zip(cb, probs):
                acc[y:y + P, x0:x0 + P] += p * w
                wsum[y:y + P, x0:x0 + P] += w
        return (acc / wsum)[:H, :W]

    def predict(self, img_rgb, vessel_mask=None, refine=None, lam=1.0):
        """img_rgb (H, W, 3) uint8 RGB -> dict(artery, vein, prob_artery, prob_vein, fov) al tamaño original.
        refine: None/'pixel' (decisión por píxel), 'segment' (una clase por segmento de vaso) o
        'graph' (segmentos + suavizado con los vecinos, intensidad lam). Ver src/av_refine.py."""
        x, fov_r, bbox = prepare(img_rgb, self.size, self.input_key)
        probs = to_original(self.probs_at_model_scale(x), bbox, img_rgb.shape)
        probs[..., 0][probs.sum(-1) == 0] = 1   # fuera del recorte: fondo
        fov = fov_mask(img_rgb)
        p_a, p_v = probs[..., 1], probs[..., 2]
        if vessel_mask is None:                      # la red decide también qué es vaso
            cls = probs.argmax(axis=-1)
            artery, vein = cls == 1, cls == 2
        else:                                        # solo clasifica los vasos que se le dan
            vessel_mask = vessel_mask.astype(bool)
            artery = vessel_mask & (p_a >= p_v)
            vein = vessel_mask & (p_v > p_a)
        if refine not in (None, 'pixel'):            # coherencia por segmentos del árbol vascular
            artery, vein = refine_av(p_a, p_v, (artery | vein) & fov, mode=refine, lam=lam)
        return dict(artery=artery & fov, vein=vein & fov,
                    prob_artery=p_a.astype(np.float32), prob_vein=p_v.astype(np.float32), fov=fov)

    __call__ = predict


_DEFAULT_AV = None


def load_av_model(weights, **kwargs):
    """Carga el modelo A/V por defecto que usará predict_av()."""
    global _DEFAULT_AV
    _DEFAULT_AV = AVSegmenter(weights, **kwargs)
    return _DEFAULT_AV


def predict_av(img_rgb, vessel_mask=None, segmenter=None, refine=None, lam=1.0):
    """Interfaz común: (H, W, 3) uint8 RGB -> dict(artery, vein) (+ probabilidades y fov).
    refine='graph' da clases coherentes a lo largo de cada vaso (ver src/av_refine.py)."""
    seg = segmenter or _DEFAULT_AV
    if seg is None:
        raise RuntimeError('Llama antes a load_av_model(ruta_de_los_pesos)')
    return seg.predict(img_rgb, vessel_mask=vessel_mask, refine=refine, lam=lam)


def av_to_rgb(artery, vein, background=None):
    """Imagen en color: arteria en rojo, vena en azul (sobre negro o sobre `background` RGB)."""
    out = np.zeros(artery.shape + (3,), np.uint8) if background is None else background.copy()
    out[artery] = (230, 30, 30)
    out[vein] = (30, 80, 255)
    return out


# ============================================================================
# Disco óptico
# ============================================================================
# Valores de reserva si el checkpoint no trae los medidos en el notebook 05
# (provisionales: el notebook los mide en las máscaras de entrenamiento y los guarda).
DEFAULT_DISC_RATIO = 0.12             # diámetro del disco / diámetro del FOV
DEFAULT_DISC_RANGE = (0.05, 0.30)     # rango aceptado para la salida de la red


def fov_diameter(fov):
    """Diámetro del FOV en píxeles (lado mayor de su caja)."""
    ys, xs = np.where(fov)
    return float(max(ys.max() - ys.min(), xs.max() - xs.min()) + 1) if len(ys) else 0.0


def fit_disc(mask):
    """Componente conexa más grande (rellena) -> (mask, (cx, cy), radio) o None si no hay nada.
    Radio = radio del círculo de igual área (equivalente al diámetro equivalente / 2)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    m = binary_fill_holes(lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    ys, xs = np.nonzero(m)
    return m, (float(xs.mean()), float(ys.mean())), float(np.sqrt(m.sum() / np.pi))


def circle_mask(center, radius, shape):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius ** 2


def _norm(a, region):
    v = a[region]
    lo, hi = (float(v.min()), float(v.max())) if v.size else (0.0, 1.0)
    return (a - lo) / (hi - lo + 1e-8)


def disc_classic(img_rgb, vessel_mask=None, size=512, ratio=DEFAULT_DISC_RATIO, w_vessels=0.5):
    """Método clásico (respaldo): el disco es la zona más brillante y donde convergen los vasos.
    1) normaliza la imagen como preprocess() (FOV de `size` px);
    2) brillo = luminancia L*a*b suavizada con una gaussiana del tamaño del disco;
    3) si hay vessel_mask, densidad de vasos suavizada (los grandes vasos salen del disco);
    4) centro = máximo de la combinación dentro del FOV; radio = tamaño típico (ratio)."""
    fov0 = fov_mask(img_rgb)
    img, fov, (y0, y1, x0, x1), scale = crop_resize(img_rgb, fov0, size)
    r_px = ratio * max(fov.shape) / 2
    lum = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    lum[~fov] = np.median(lum[fov]) if fov.any() else 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(r_px) | 1, int(r_px) | 1))
    inner = cv2.erode(fov.astype(np.uint8), k) > 0                # el centro no puede estar en el borde
    inner = inner if inner.any() else fov
    score = _norm(cv2.GaussianBlur(lum, (0, 0), r_px / 2), inner)
    if vessel_mask is not None:
        v = cv2.resize(vessel_mask[y0:y1, x0:x1].astype(np.float32), (img.shape[1], img.shape[0]),
                       interpolation=cv2.INTER_AREA)
        score = (1 - w_vessels) * score + w_vessels * _norm(cv2.GaussianBlur(v, (0, 0), r_px), inner)
    score[~inner] = -np.inf
    cy, cx = np.unravel_index(int(np.argmax(score)), score.shape)
    center = (x0 + cx / scale, y0 + cy / scale)                   # de vuelta a la imagen original
    radius = r_px / scale
    return dict(mask=circle_mask(center, radius, img_rgb.shape) & fov0, center=center, radius=radius,
                diameter=2 * radius, prob=None, fov=fov0, method='clasico')


class DiscSegmenter:
    """U-Net de disco (reutiliza VesselSegmenter: misma inferencia, otra red) + respaldo clásico."""

    def __init__(self, weights, device=None, threshold=None):
        self.net = VesselSegmenter(weights, device=device, threshold=threshold)
        cfg = self.net.config
        assert cfg.get('task') == 'disc', 'Este checkpoint no es de disco óptico (config task != disc)'
        self.ratio = float(cfg.get('disc_ratio', DEFAULT_DISC_RATIO))
        self.ratio_range = tuple(cfg.get('disc_ratio_range', DEFAULT_DISC_RANGE))

    def predict(self, img_rgb, vessel_mask=None, fallback=True):
        out = self.net.predict(img_rgb)
        fit = fit_disc(out['mask'])
        D = fov_diameter(out['fov'])
        ok = fit is not None and D > 0 and self.ratio_range[0] <= 2 * fit[2] / D <= self.ratio_range[1]
        if ok or not fallback:
            if fit is None:
                return dict(mask=out['mask'], center=None, radius=None, diameter=None, prob=out['prob'],
                            fov=out['fov'], method='unet_vacio')
            m, c, r = fit
            return dict(mask=m, center=c, radius=r, diameter=2 * r, prob=out['prob'], fov=out['fov'],
                        method='unet')
        res = disc_classic(img_rgb, vessel_mask, size=self.net.size, ratio=self.ratio)
        res['prob'] = out['prob']
        return res

    __call__ = predict


_DEFAULT_DISC = None


def load_disc_model(weights, **kwargs):
    """Carga el modelo de disco por defecto que usará predict_disc()."""
    global _DEFAULT_DISC
    _DEFAULT_DISC = DiscSegmenter(weights, **kwargs)
    return _DEFAULT_DISC


def predict_disc(img_rgb, vessel_mask=None, segmenter=None):
    """Interfaz común: (H, W, 3) uint8 RGB -> dict(mask, center=(x, y), radius, diameter, prob, fov, method).
    diameter = 2 * radius (DD), el valor que espera avr() de src/biomarkers.py.
    Sin modelo cargado usa el método clásico."""
    seg = segmenter or _DEFAULT_DISC
    if seg is None:
        return disc_classic(img_rgb, vessel_mask)
    return seg.predict(img_rgb, vessel_mask=vessel_mask)


def disc_zone(center, radius, shape, inner=2.0, outer=3.0):
    """Anillo entre inner*r y outer*r del centro del disco (r = radio, DD = 2r).
    Por defecto 2r-3r = de 0,5 a 1 diámetro de disco desde el BORDE del disco (zona B de Knudtson)."""
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    d2 = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
    return (d2 >= (inner * radius) ** 2) & (d2 <= (outer * radius) ** 2)


def disc_overlay(img_rgb, disc, zone=True, thickness=None):
    """Dibuja el contorno del disco (verde) y, opcionalmente, la zona B (amarillo) sobre la imagen."""
    out = img_rgb.copy()
    t = thickness or max(2, img_rgb.shape[0] // 300)
    if disc.get('center') is None:
        return out
    c = tuple(int(round(v)) for v in disc['center'])
    cs, _ = cv2.findContours(disc['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (0, 255, 0), t)
    if zone:
        for f in (2, 3):
            cv2.circle(out, c, int(round(f * disc['radius'])), (255, 220, 0), t)
    cv2.drawMarker(out, c, (255, 0, 255), cv2.MARKER_CROSS, 6 * t, t)
    return out
