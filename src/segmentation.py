"""
Segmentación de vasos retinianos (Mangel).

Interfaz del grupo:
    predict_vessels(img_rgb) -> dict(mask, prob)        (+ 'fov' como clave extra)

Uso típico (con la carpeta PADRE de src/ en sys.path, como el resto de módulos del grupo):
    from src.segmentation import load_model, predict_vessels, segment_folder
    load_model('/ruta/unet_std_final.pt')               # una vez
    out = predict_vessels(img_rgb)                      # img_rgb: (H, W, 3) uint8 RGB
    out['mask']  -> bool (H, W)      máscara final (prob > umbral, solo dentro del FOV)
    out['prob']  -> float32 (H, W)   probabilidad de vaso en [0, 1]
    out['fov']   -> bool (H, W)      campo de visión usado

    segment_folder('/carpeta/imagenes', '/carpeta/salida')   # guarda masks/, probs/ y fov/

Todo se devuelve al tamaño original de la imagen de entrada, para que coincida píxel
a píxel con la máscara manual. Funciona en CPU (app) y en GPU (Kaggle).

Preparación: preprocess() de Paco (recorte al FOV + reescalado a 1024 de diámetro de FOV
+ canal verde con CLAHE). La red recibe out['green_clahe'] o out['image'] según el
'input' guardado en el checkpoint, igual que en el entrenamiento (notebook 01). La
predicción se devuelve al tamaño original deshaciendo el recorte (bbox) y el reescalado.
"""
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.preprocess import fov_mask, preprocess

IMG_EXT = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


# ----------------------------------------------------------------------------
# Arquitectura: idéntica a la del notebook 01 (mismos nombres de capas, para
# poder cargar el state_dict de best.pt)
# ----------------------------------------------------------------------------
class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=32, depth=4):
        super().__init__()
        ch = [base * 2**i for i in range(depth + 1)]
        self.downs = nn.ModuleList([DoubleConv(in_ch, ch[0])] +
                                   [DoubleConv(ch[i], ch[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2)
                                  for i in reversed(range(depth))])
        self.decs = nn.ModuleList([DoubleConv(2 * ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.downs):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        skips.pop()
        for up, dec in zip(self.ups, self.decs):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)


def build_model(config):
    """Crea la red a partir del 'config' guardado en el checkpoint."""
    arch, in_ch = config.get('arch', 'UNet'), config.get('in_ch', 3)
    out_ch = config.get('out_ch', 1)            # 1 = vasos; 3 = fondo/arteria/vena
    if arch == 'UNet':
        return UNet(in_ch=in_ch, out_ch=out_ch, base=config.get('base', 32))
    if arch == 'smp_unet':                      # tarea 3: encoder ResNet34 de segmentation_models_pytorch
        import segmentation_models_pytorch as smp
        return smp.Unet(encoder_name=config['encoder'], encoder_weights=None, in_channels=in_ch, classes=out_ch)
    raise ValueError(f'Arquitectura desconocida: {arch}')


# ----------------------------------------------------------------------------
# Preparación de la imagen (preprocess.py de Paco) y vuelta al tamaño original
# ----------------------------------------------------------------------------
INPUT_KEYS = ('green_clahe', 'image')


def prepare(img_rgb, size=1024, input_key='green_clahe'):
    """preprocess() + elegir la entrada de la red. Devuelve (x HxWxC uint8, fov, bbox)."""
    if input_key not in INPUT_KEYS:
        raise ValueError(f"input '{input_key}' no válido: el modelo debe entrenarse con preprocess() "
                         f"y entrada {INPUT_KEYS}")
    out = preprocess(img_rgb, size=size)
    x = out[input_key]
    if x.ndim == 2:
        x = x[..., None]                      # (H, W) -> (H, W, 1)
    return x, out['fov'], out['bbox']


def to_original(arr, bbox, shape):
    """Lleva un mapa de la escala del modelo al tamaño original: reescala al tamaño del
    recorte (bbox = y_min, y_max, x_min, x_max) y lo pega en su sitio; fuera, ceros."""
    y0, y1, x0, x1 = bbox
    crop = cv2.resize(arr.astype(np.float32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    full = np.zeros(tuple(shape[:2]) + arr.shape[2:], np.float32)
    full[y0:y1, x0:x1] = crop
    return full


# ----------------------------------------------------------------------------
# Inferencia por ventanas solapadas
# ----------------------------------------------------------------------------
def _starts(L, patch, stride):
    """Posiciones de inicio de las ventanas a lo largo de un eje (la última pegada al borde)."""
    if L <= patch:
        return [0]
    s = list(range(0, L - patch + 1, stride))
    if s[-1] != L - patch:
        s.append(L - patch)
    return s


def _gaussian_weight(patch, sigma_frac=1 / 8):
    """Peso gaussiano: el centro de cada ventana cuenta más que sus bordes (menos contexto)."""
    ax = np.arange(patch) - (patch - 1) / 2
    g = np.exp(-ax**2 / (2 * (sigma_frac * patch) ** 2))
    w = np.outer(g, g)
    return np.maximum(w / w.max(), 1e-3).astype(np.float32)


class VesselSegmenter:
    """Carga un checkpoint y segmenta imágenes RGB de cualquier tamaño.

    weights   : .pt con 'model' (state_dict), 'config' y opcionalmente 'threshold'.
    threshold : umbral; si es None se usa el guardado en el checkpoint (o 0.5).
    stride    : paso de las ventanas; por defecto la mitad del parche (50 % de solapamiento).
    """

    def __init__(self, weights, device=None, threshold=None, stride=None, batch_size=8):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        ck = torch.load(weights, map_location='cpu', weights_only=False)
        self.config = ck.get('config', {})
        self.model = build_model(self.config)
        self.model.load_state_dict(ck['model'])
        self.model.to(self.device).eval()                       # modo evaluación
        self.size = self.config.get('size', 1024)
        self.patch = self.config.get('patch', 512)
        self.input_key = self.config.get('input', 'green_clahe')
        self.stride = stride or self.patch // 2
        self.threshold = float(threshold if threshold is not None else ck.get('threshold', 0.5))
        self.batch_size = batch_size
        self._w = _gaussian_weight(self.patch)

    @torch.inference_mode()                                     # sin gradientes
    def prob_at_model_scale(self, x):
        """Probabilidad de vaso para una imagen ya preparada (uint8, H x W x C)."""
        P, H, W = self.patch, x.shape[0], x.shape[1]
        xp = np.pad(x, ((0, max(0, P - H)), (0, max(0, P - W)), (0, 0)))   # por si es menor que el parche
        Hp, Wp = xp.shape[:2]
        coords = [(y, x0) for y in _starts(Hp, P, self.stride) for x0 in _starts(Wp, P, self.stride)]
        acc = np.zeros((Hp, Wp), np.float32)
        wsum = np.zeros((Hp, Wp), np.float32)
        for i in range(0, len(coords), self.batch_size):
            cb = coords[i:i + self.batch_size]
            batch = np.stack([xp[y:y + P, x0:x0 + P] for y, x0 in cb])
            t = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div(255).to(self.device)
            amp = (torch.autocast(device_type='cuda', dtype=torch.float16)      # AMP solo en GPU
                   if self.device.type == 'cuda' else nullcontext())
            with amp:
                logits = self.model(t)
            probs = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
            for (y, x0), p in zip(cb, probs):
                acc[y:y + P, x0:x0 + P] += p * self._w
                wsum[y:y + P, x0:x0 + P] += self._w
        return (acc / wsum)[:H, :W]

    def predict(self, img_rgb, threshold=None):
        """img_rgb (H, W, 3) uint8 RGB -> dict(mask, prob, fov) al tamaño original (H, W)."""
        thr = self.threshold if threshold is None else float(threshold)
        x, fov_r, bbox = prepare(img_rgb, self.size, self.input_key)
        prob_r = self.prob_at_model_scale(x) * fov_r
        # Primero se lleva la PROBABILIDAD al tamaño original (bilineal) y luego se umbraliza
        prob = np.clip(to_original(prob_r, bbox, img_rgb.shape), 0, 1)
        fov = fov_mask(img_rgb)                 # mismo FOV que usa preprocess() internamente
        prob[~fov] = 0
        return dict(mask=prob > thr, prob=prob, fov=fov)

    __call__ = predict


# ----------------------------------------------------------------------------
# Interfaz del grupo
# ----------------------------------------------------------------------------
_DEFAULT = None


def load_model(weights, **kwargs):
    """Carga el modelo por defecto que usará predict_vessels()."""
    global _DEFAULT
    _DEFAULT = VesselSegmenter(weights, **kwargs)
    return _DEFAULT


def predict_vessels(img_rgb, segmenter=None):
    """Interfaz común: (H, W, 3) uint8 RGB -> dict(mask, prob) (+ fov)."""
    seg = segmenter or _DEFAULT
    if seg is None:
        raise RuntimeError('Llama antes a load_model(ruta_de_los_pesos)')
    return seg.predict(img_rgb)


# ----------------------------------------------------------------------------
# Carpeta completa -> ficheros
# ----------------------------------------------------------------------------
def save_prob(path_no_ext, prob, fmt):
    """fmt: 'npy' (float32), 'npy16' (float16, mitad de espacio) o 'png' (uint8 0-255, mínimo espacio)."""
    path_no_ext = Path(path_no_ext)
    if fmt == 'npy':
        np.save(path_no_ext.with_suffix('.npy'), prob.astype(np.float32))
    elif fmt == 'npy16':
        np.save(path_no_ext.with_suffix('.npy'), prob.astype(np.float16))
    elif fmt == 'png':
        cv2.imwrite(str(path_no_ext.with_suffix('.png')), np.round(prob * 255).astype(np.uint8))
    else:
        raise ValueError(fmt)


def load_prob(path):
    """Lee una probabilidad guardada con save_prob (.npy o .png) como float32 en [0, 1]."""
    path = Path(path)
    if path.suffix == '.npy':
        return np.load(path).astype(np.float32)
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.


def segment_folder(in_dir, out_dir, segmenter=None, prob_format='npy', limit=None, verbose=True):
    """Segmenta todas las imágenes de in_dir y guarda, con el mismo nombre base que la imagen:
        out_dir/masks/<stem>.png   máscara 0/255 al tamaño original
        out_dir/probs/<stem>.npy   probabilidad (o .png si prob_format='png')
        out_dir/fov/<stem>.png     FOV 0/255
    Devuelve la lista de stems procesados."""
    seg = segmenter or _DEFAULT
    if seg is None:
        raise RuntimeError('Llama antes a load_model(ruta_de_los_pesos) o pasa segmenter=')
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    for sub in ('masks', 'probs', 'fov'):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in IMG_EXT)[:limit]
    done = []
    for i, p in enumerate(files):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            print('No se puede leer:', p)
            continue
        out = seg.predict(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        cv2.imwrite(str(out_dir / 'masks' / f'{p.stem}.png'), out['mask'].astype(np.uint8) * 255)
        cv2.imwrite(str(out_dir / 'fov' / f'{p.stem}.png'), out['fov'].astype(np.uint8) * 255)
        save_prob(out_dir / 'probs' / p.stem, out['prob'], prob_format)
        done.append(p.stem)
        if verbose and (i % 25 == 0 or i == len(files) - 1):
            print(f'{i + 1}/{len(files)}  {p.name}')
    return done
