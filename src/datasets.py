"""
Carga de datasets y particiones del proyecto.

Cada cargador devuelve una lista de registros (dicts) con las mismas claves:
    imagen       nombre base sin extensión (stem): '1_A', '21_training', 'Image_01L', '10_left'
    fichero      nombre del fichero con extensión
    ruta_img     ruta de la imagen
    ruta_mask    máscara manual de vasos (1er observador) o None
    ruta_mask2   máscara del 2º observador o None
    ruta_fov     máscara de FOV del propio dataset o None (si no, se usa fov_mask())
    dataset      'FIVES', 'DRIVE', 'CHASE_DB1' o 'EyePACS'
    subconjunto  partición oficial del dataset ('train'/'test') o None
    paciente     identificador de paciente (para no mezclar pacientes entre particiones) o None
    enfermedad   etiqueta de enfermedad o None
    grado_rd     grado de RD 0-4 (EyePACS) o None

Particiones:
    split_fives(records)        -> train/val (15 % estratificado por enfermedad) del train oficial + test oficial
    split_by_patient(df, ...)   -> 70/15/15 por PACIENTE, estratificado por el grado máximo del paciente
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXT = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.gif'}
FIVES_DISEASE = {'A': 'DMAE', 'D': 'RD', 'G': 'glaucoma', 'N': 'sano'}


# ----------------------------------------------------------------------------
# Lectura
# ----------------------------------------------------------------------------
def load_image(ruta_img) -> np.ndarray:
    """Imagen RGB uint8 (PIL lee también .tif y .gif)."""
    return np.array(Image.open(ruta_img).convert('RGB'), dtype=np.uint8)


def load_mask(ruta) -> np.ndarray:
    """Máscara binaria (bool) de un PNG/GIF/TIF: > 127 es primer plano."""
    return np.array(Image.open(ruta).convert('L')) > 127


def _record(**kw):
    base = dict(imagen=None, fichero=None, ruta_img=None, ruta_mask=None, ruta_mask2=None, ruta_fov=None,
                dataset=None, subconjunto=None, paciente=None, enfermedad=None, grado_rd=None)
    base.update(kw)
    return base


def _image_files(root):
    """Todas las imágenes bajo root (ignora Thumbs.db y otros ficheros que no son imágenes)."""
    return [Path(d) / f for d, _, fs in os.walk(root) for f in fs if Path(f).suffix.lower() in IMG_EXT]


def _find_dir(root, parent, name):
    """Carpeta <parent>/<name> dentro de root (sin distinguir mayúsculas), o None."""
    for d, subdirs, _ in os.walk(root):
        for s in subdirs:
            if s.lower() == name.lower() and Path(d).name.lower() == parent.lower():
                return Path(d) / s
    return None


# ----------------------------------------------------------------------------
# FIVES
# ----------------------------------------------------------------------------
def load_fives(root):
    """FIVES: train/ y test/, cada una con 'Original' (imágenes) y 'Ground truth' (máscaras).
    Enfermedad según la letra final del nombre: A = DMAE, D = RD, G = glaucoma, N = sano."""
    recs = []
    for sub in ('train', 'test'):
        img_dir, gt_dir = _find_dir(root, sub, 'Original'), _find_dir(root, sub, 'Ground truth')
        if img_dir is None or gt_dir is None:
            raise FileNotFoundError(f'FIVES: no encuentro {sub}/Original o {sub}/Ground truth en {root}')
        gts = {p.stem: p for p in gt_dir.iterdir() if p.suffix.lower() in IMG_EXT}
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            recs.append(_record(imagen=p.stem, fichero=p.name, ruta_img=str(p),
                                ruta_mask=str(gts[p.stem]) if p.stem in gts else None,
                                dataset='FIVES', subconjunto=sub,
                                enfermedad=FIVES_DISEASE.get(p.stem.split('_')[-1], 'desconocida')))
    return recs


# ----------------------------------------------------------------------------
# DRIVE
# ----------------------------------------------------------------------------
def load_drive(root):
    """DRIVE: training/ y test/ con images/ (.tif), 1st_manual/ (.gif), 2nd_manual/ (solo test) y mask/ (FOV).
    Se emparejan por el número inicial del nombre (21_training.tif <-> 21_manual1.gif)."""
    files = _image_files(root)
    num = lambda p: p.stem.split('_')[0]
    by_folder = {}
    for p in files:
        by_folder.setdefault((p.parent.parent, p.parent.name.lower()), {})[num(p)] = p
    recs = []
    for (split_dir, folder), imgs in sorted(by_folder.items()):
        if folder != 'images':
            continue
        sub = 'train' if 'train' in split_dir.name.lower() else 'test'
        get = lambda f, n: str(by_folder.get((split_dir, f), {}).get(n)) if n in by_folder.get((split_dir, f), {}) else None
        for n, p in sorted(imgs.items()):
            recs.append(_record(imagen=p.stem, fichero=p.name, ruta_img=str(p),
                                ruta_mask=get('1st_manual', n), ruta_mask2=get('2nd_manual', n),
                                ruta_fov=get('mask', n), dataset='DRIVE', subconjunto=sub))
    return recs


# ----------------------------------------------------------------------------
# CHASE_DB1
# ----------------------------------------------------------------------------
def load_chase(root):
    """CHASE_DB1: Image_01L.jpg con sus máscaras Image_01L_1stHO.png y Image_01L_2ndHO.png
    (en la misma carpeta o en carpetas distintas). 14 niños, ambos ojos: paciente = número."""
    files = _image_files(root)
    by_stem = {p.stem.lower(): p for p in files}
    recs = []
    for p in sorted(files):
        m = re.fullmatch(r'image_(\d+)([lr])', p.stem.lower())
        if not m:
            continue
        s = p.stem.lower()
        recs.append(_record(imagen=p.stem, fichero=p.name, ruta_img=str(p),
                            ruta_mask=str(by_stem[s + '_1stho']) if s + '_1stho' in by_stem else None,
                            ruta_mask2=str(by_stem[s + '_2ndho']) if s + '_2ndho' in by_stem else None,
                            dataset='CHASE_DB1', paciente=m.group(1)))
    return recs


# ----------------------------------------------------------------------------
# EyePACS ("Diabetic Retinopathy (resized)")
# ----------------------------------------------------------------------------
def find_eyepacs_root(base='/kaggle/input'):
    """Carpeta del dataset que contiene 'resized_train' (o None)."""
    for d, subdirs, _ in os.walk(base):
        if any(s.lower() == 'resized_train' for s in subdirs):
            return Path(d)
    return None


def load_dr_resized(root=None, prefer_cropped=False):
    """EyePACS 'diabetic-retinopathy-resized'. Usa SOLO la carpeta pedida (resized_train o
    resized_train_cropped) dentro de `root`, para no mezclar versiones ni otros datasets.
    paciente = número antes de _left/_right."""
    root = Path(root) if root is not None else find_eyepacs_root()
    if root is None:
        raise FileNotFoundError('No encuentro el dataset diabetic-retinopathy-resized (carpeta resized_train)')
    folder = 'resized_train_cropped' if prefer_cropped else 'resized_train'
    # La carpeta puede estar anidada (resized_train/resized_train): se elige la que tiene más imágenes
    cands = [Path(d) for d, _, _ in os.walk(root) if Path(d).name.lower() == folder]
    count = lambda d: sum(1 for f in os.listdir(d) if Path(f).suffix.lower() in IMG_EXT)
    img_dir = max(cands, key=count)
    csv_name = 'trainlabels_cropped.csv' if prefer_cropped else 'trainlabels.csv'
    csvs = [Path(d) / f for d, _, fs in os.walk(root) for f in fs if f.lower() == csv_name]
    if not csvs:
        raise FileNotFoundError(f'No encuentro {csv_name} en {root}')
    lab = pd.read_csv(csvs[0])
    levels = dict(zip(lab['image'].astype(str).map(lambda s: Path(s).stem), lab['level'].astype(int)))
    recs = []
    for f in sorted(os.listdir(img_dir)):
        p = img_dir / f
        if p.suffix.lower() not in IMG_EXT:
            continue
        g = levels.get(p.stem)
        recs.append(_record(imagen=p.stem, fichero=p.name, ruta_img=str(p), dataset='EyePACS',
                            paciente=p.stem.split('_')[0],
                            enfermedad=None if g is None else ('sano' if g == 0 else f'RD_grado_{g}'),
                            grado_rd=g))
    return recs


# ----------------------------------------------------------------------------
# Particiones
# ----------------------------------------------------------------------------
def split_fives(records, val_frac=0.15, seed=42):
    """train/val del train oficial de FIVES (estratificado por enfermedad) + test oficial.
    Mismo algoritmo que la partición provisional de los notebooks 01/02 (da el mismo resultado)."""
    from sklearn.model_selection import train_test_split
    train = sorted(r['imagen'] for r in records if r['subconjunto'] == 'train')
    test = sorted(r['imagen'] for r in records if r['subconjunto'] == 'test')
    disease = [s.split('_')[-1] for s in train]
    strat = disease if set(disease) <= set(FIVES_DISEASE) else None
    tr, va = train_test_split(train, test_size=val_frac, stratify=strat, random_state=seed)
    df = pd.DataFrame({'image': tr + va + test,
                       'split': ['train'] * len(tr) + ['val'] * len(va) + ['test'] * len(test)})
    df['enfermedad'] = df['image'].map(lambda s: FIVES_DISEASE.get(s.split('_')[-1], 'desconocida'))
    return df


def split_by_patient(df, patient_col='paciente', strat_col='grado_rd', fracs=(0.70, 0.15, 0.15), seed=42):
    """Asigna train/val/test por PACIENTE (los dos ojos siempre en la misma partición),
    estratificando por el grado máximo de cada paciente para mantener la proporción de grados."""
    from sklearn.model_selection import train_test_split
    f_tr, f_va, f_te = fracs
    pat = df.groupby(patient_col)[strat_col].max().reset_index()
    p_tr, p_tmp = train_test_split(pat, test_size=f_va + f_te, stratify=pat[strat_col], random_state=seed)
    p_va, p_te = train_test_split(p_tmp, test_size=f_te / (f_va + f_te), stratify=p_tmp[strat_col],
                                  random_state=seed)
    where = {**dict.fromkeys(p_tr[patient_col], 'train'), **dict.fromkeys(p_va[patient_col], 'val'),
             **dict.fromkeys(p_te[patient_col], 'test')}
    out = df.copy()
    out['split'] = out[patient_col].map(where)
    assert out.groupby(patient_col)['split'].nunique().max() == 1, 'Hay pacientes en varias particiones'
    return out
