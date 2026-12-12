"""
Coherencia arteria/vena por segmentos del árbol vascular (posproceso clásico, sin reentrenar).

Problema: la red A/V decide píxel a píxel, así que un mismo vaso puede cambiar de arteria a vena
a mitad de recorrido (se ve mucho en FIVES, que es otra cámara). Pero un vaso no cambia de tipo:
solo cambia en una BIFURCACIÓN (la rama sigue siendo del mismo tipo) o se CRUZA con otro.

Idea en tres pasos:
  1) Segmentos. Se esqueletiza la máscara de vasos y se corta el esqueleto en las uniones
     (píxeles con 3 o más ramas, por número de cruce). Cada trozo entre uniones es un segmento,
     y cada píxel de vaso se asigna al segmento cuyo esqueleto le queda más cerca.
  2) Voto por segmento (modo 'segment'). Cada segmento toma UNA clase: la del log-odds medio
     log(p_arteria / p_vena) de sus píxeles. Quita los saltos dentro de un mismo trozo.
  3) Vecinos (modo 'graph'). Los segmentos forman un grafo: dos segmentos son vecinos si se
     tocan en una unión y son la continuación uno del otro:
       - unión de 2 ramas: es el mismo vaso;
       - cruce (4 ramas): se emparejan las ramas opuestas (el vaso sigue recto al cruzar);
       - bifurcación en Y (3 ramas sin ninguna continuación recta): las tres son del mismo vaso;
       - 3 ramas con una pareja recta: solo se une esa pareja (la tercera puede ser una
         rama o un vaso que cruza; no se sabe).
     Con ese grafo se suaviza la puntuación de cada segmento con la de sus vecinos resolviendo
         (W + lam * L) x = W s
     donde s es el log-odds medio de cada segmento, W su peso (área relativa: los segmentos
     largos y seguros pesan más) y L la laplaciana del grafo. Es regularización en grafos:
     un segmento corto o dudoso se deja arrastrar por sus vecinos; uno largo y claro, no.
     lam = 0 equivale al modo 'segment'.

Uso:
    from src.av_refine import refine_av
    artery, vein = refine_av(out['prob_artery'], out['prob_vein'], vessel_mask, mode='graph', lam=1.0)
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from skimage.morphology import disk, skeletonize

EPS = 1e-6
_K8 = np.ones((3, 3), bool)
# vecinos en orden circular (N, NE, E, SE, S, SO, O, NO) para el número de cruce
_RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def log_odds(p_a, p_v, clip=6.0):
    """log(p_arteria / p_vena), recortado para que un píxel muy seguro no domine todo un segmento."""
    return np.clip(np.log(p_a + EPS) - np.log(p_v + EPS), -clip, clip)


def _crossing_number(sk):
    """Número de transiciones 0->1 alrededor de cada píxel. >= 3 = unión (bifurcación o cruce).
    A diferencia de contar vecinos, no confunde los escalones diagonales del esqueleto con uniones."""
    p = np.pad(sk, 1).astype(np.int8)
    H, W = sk.shape
    ring = [p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy, dx in _RING]
    return sum(((ring[i] == 0) & (ring[(i + 1) % 8] == 1)).astype(np.int8) for i in range(8))


def vessel_graph(vessel_mask, merge_radius=None, dir_radius=None, angle_min=140.0):
    """Esqueleto -> segmentos, uniones y grafo de vecinos.

    merge_radius: las uniones a menos de esta distancia se tratan como una sola (un cruce de dos
        vasos gruesos sale en el esqueleto como dos bifurcaciones cercanas). Por defecto ~ el
        radio de los vasos más gruesos.
    dir_radius: longitud de esqueleto que se mira desde la unión para medir la dirección de una rama.
    angle_min: ángulo mínimo (grados) entre dos ramas para considerarlas continuación recta.

    Devuelve dict con:
        seg_lab   (H, W) int: segmento de cada píxel de esqueleto (0 = nada, sin uniones)
        pix_seg   (H, W) int: segmento asignado a cada píxel de vaso (0 fuera del vaso)
        in_junc   (H, W) bool: píxeles de vaso cuya parte de esqueleto más cercana es una unión
        n         número de segmentos
        edges     lista de (i, j, peso) con i, j en 1..n
        junctions (H, W) int: zonas de unión etiquetadas
    """
    vm = vessel_mask.astype(bool)
    sk = skeletonize(vm)
    out = dict(seg_lab=np.zeros(vm.shape, np.int32), pix_seg=np.zeros(vm.shape, np.int32),
               in_junc=np.zeros(vm.shape, bool), n=0, edges=[], junctions=np.zeros(vm.shape, np.int32))
    if not sk.any():
        return out

    dt = ndi.distance_transform_edt(vm)
    r_thick = float(np.percentile(dt[sk], 90))           # radio de los vasos gruesos
    if merge_radius is None:
        merge_radius = max(2, int(np.ceil(1.2 * r_thick)))
    if dir_radius is None:
        dir_radius = max(6.0, 4.0 * r_thick)
    cos_min = np.cos(np.deg2rad(angle_min))

    junction = sk & (_crossing_number(sk) >= 3)
    jzone = sk & ndi.binary_dilation(junction, disk(merge_radius)) if junction.any() else np.zeros_like(sk)
    seg_lab, n = ndi.label(sk & ~jzone, structure=_K8)
    junc_lab, nj = ndi.label(jzone, structure=_K8)
    out.update(seg_lab=seg_lab.astype(np.int32), n=int(n), junctions=junc_lab.astype(np.int32))
    if n == 0:
        return out

    # --- cada píxel de vaso -> segmento más cercano (y si su esqueleto más cercano es una unión) ---
    _, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
    near_j = jzone[iy, ix]
    _, (sy, sx) = ndi.distance_transform_edt(seg_lab == 0, return_indices=True)
    pix_seg = np.where(vm, seg_lab[sy, sx], 0)
    out.update(pix_seg=pix_seg.astype(np.int32), in_junc=vm & near_j)

    # --- qué segmentos tocan cada unión, y por dónde ---
    touch = ndi.grey_dilation(junc_lab, footprint=_K8)          # unión vecina de cada píxel
    ys, xs = np.nonzero((seg_lab > 0) & (touch > 0))
    attach = {}                                                  # (unión, segmento) -> píxeles de contacto
    for y, x in zip(ys, xs):
        attach.setdefault((touch[y, x], seg_lab[y, x]), []).append((y, x))
    coords = ndi.find_objects(seg_lab)                           # caja de cada segmento (para buscar rápido)

    def direction(s, pts):
        a = np.mean(pts, axis=0)
        sl = coords[s - 1]
        yy, xx = np.nonzero(seg_lab[sl] == s)
        yy, xx = yy + sl[0].start, xx + sl[1].start
        d2 = (yy - a[0]) ** 2 + (xx - a[1]) ** 2
        near = d2 <= dir_radius ** 2
        v = np.array([yy[near].mean() - a[0], xx[near].mean() - a[1]])
        nv = np.linalg.norm(v)
        return v / nv if nv > 0 else v

    by_junc = {}
    for (j, s), pts in attach.items():
        by_junc.setdefault(j, []).append((s, direction(s, pts)))

    edges = []
    for j, arms in by_junc.items():
        segs = [s for s, _ in arms]
        if len(set(segs)) < 2:
            continue                                             # un segmento que vuelve sobre sí mismo
        dirs = {s: d for s, d in arms}
        segs = sorted(dirs)
        cos = {(a, b): float(dirs[a] @ dirs[b]) for i, a in enumerate(segs) for b in segs[i + 1:]}
        if len(segs) == 2:                                       # unión de 2: mismo vaso
            edges.append((segs[0], segs[1], 1.0))
        elif len(segs) == 3:
            straight = [p for p, c in cos.items() if c <= cos_min]
            if straight:                                         # una pareja recta: solo esa
                edges.append((*min(straight, key=cos.get), 1.0))
            else:                                                # Y: bifurcación, las tres juntas
                edges += [(a, b, 0.5) for a, b in cos]
        else:                                                    # cruce o unión múltiple:
            used = set()                                         # parejas más opuestas, sin repetir
            for (a, b), c in sorted(cos.items(), key=lambda kv: kv[1]):
                if c > cos_min:
                    break
                if a not in used and b not in used:
                    edges.append((a, b, 1.0)); used |= {a, b}
    out['edges'] = edges
    return out


def segment_scores(log_odds_map, graph):
    """Log-odds medio y área de cada segmento (sin contar los píxeles de las uniones, que mezclan clases)."""
    n, ps = graph['n'], graph['pix_seg']
    use = (ps > 0) & ~graph['in_junc']
    area = np.bincount(ps[use], minlength=n + 1)[1:].astype(float)
    tot = np.bincount(ps[use], weights=log_odds_map[use], minlength=n + 1)[1:]
    # segmentos que solo tienen píxeles de unión: se usan igualmente
    empty = area == 0
    if empty.any():
        allp = ps > 0
        area2 = np.bincount(ps[allp], minlength=n + 1)[1:].astype(float)
        tot2 = np.bincount(ps[allp], weights=log_odds_map[allp], minlength=n + 1)[1:]
        area[empty], tot[empty] = area2[empty], tot2[empty]
    return tot / np.maximum(area, 1), np.maximum(area, 1)


def smooth_on_graph(s, area, edges, lam=1.0):
    """Resuelve (W + lam L) x = W s. W = área relativa de cada segmento, L = laplaciana del grafo."""
    n = len(s)
    if lam <= 0 or not edges:
        return s.copy()
    w = area / np.median(area)
    i, j, a = (np.array(v) for v in zip(*edges))
    i, j = i - 1, j - 1
    A = coo_matrix((np.r_[a, a], (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    L = diags(np.asarray(A.sum(1)).ravel()) - A
    return spsolve((diags(w) + lam * L).tocsc(), w * s)


def refine_av(prob_artery, prob_vein, vessel_mask, mode='graph', lam=1.0, return_info=False, **graph_kw):
    """Clasificación A/V coherente por segmentos.

    mode: 'pixel' (sin cambios: p_a >= p_v), 'segment' (voto por segmento) o 'graph' (voto +
          suavizado con los segmentos vecinos, intensidad lam).
    Devuelve (artery, vein) bool del tamaño de la imagen; con return_info=True también un dict
    con el grafo y la puntuación de cada segmento antes (s) y después (x) del suavizado.
    """
    vm = vessel_mask.astype(bool)
    if mode == 'pixel':
        a = vm & (prob_artery >= prob_vein)
        return (a, vm & ~a, {}) if return_info else (a, vm & ~a)
    lo = log_odds(prob_artery, prob_vein)
    g = vessel_graph(vm, **graph_kw)
    if g['n'] == 0:
        a = vm & (lo >= 0)
        return (a, vm & ~a, g) if return_info else (a, vm & ~a)
    s, area = segment_scores(lo, g)
    x = smooth_on_graph(s, area, g['edges'], lam if mode == 'graph' else 0.0)
    lab = np.r_[0.0, x][g['pix_seg']]                 # puntuación final de cada píxel de vaso
    artery = vm & (g['pix_seg'] > 0) & (lab >= 0)
    vein = vm & (g['pix_seg'] > 0) & (lab < 0)
    rest = vm & (g['pix_seg'] == 0)                    # sin segmento (no debería pasar): por píxel
    artery |= rest & (lo >= 0)
    vein |= rest & (lo < 0)
    if return_info:
        g.update(s=s, x=x, area=area)
        return artery, vein, g
    return artery, vein
