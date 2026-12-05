"""
Arteria/vena (y más adelante disco óptico) — Mangel.

Interfaz del grupo:
    predict_av(img_rgb) -> dict(artery, vein)      (+ prob_artery, prob_vein, fov)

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

from src.preprocess import fov_mask
from src.segmentation import build_model, prepare, to_original, _starts, _gaussian_weight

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

    def predict(self, img_rgb, vessel_mask=None):
        """img_rgb (H, W, 3) uint8 RGB -> dict(artery, vein, prob_artery, prob_vein, fov) al tamaño original."""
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
        return dict(artery=artery & fov, vein=vein & fov,
                    prob_artery=p_a.astype(np.float32), prob_vein=p_v.astype(np.float32), fov=fov)

    __call__ = predict


_DEFAULT_AV = None


def load_av_model(weights, **kwargs):
    """Carga el modelo A/V por defecto que usará predict_av()."""
    global _DEFAULT_AV
    _DEFAULT_AV = AVSegmenter(weights, **kwargs)
    return _DEFAULT_AV


def predict_av(img_rgb, vessel_mask=None, segmenter=None):
    """Interfaz común: (H, W, 3) uint8 RGB -> dict(artery, vein) (+ probabilidades y fov)."""
    seg = segmenter or _DEFAULT_AV
    if seg is None:
        raise RuntimeError('Llama antes a load_av_model(ruta_de_los_pesos)')
    return seg.predict(img_rgb, vessel_mask=vessel_mask)


def av_to_rgb(artery, vein, background=None):
    """Imagen en color: arteria en rojo, vena en azul (sobre negro o sobre `background` RGB)."""
    out = np.zeros(artery.shape + (3,), np.uint8) if background is None else background.copy()
    out[artery] = (230, 30, 30)
    out[vein] = (30, 80, 255)
    return out
