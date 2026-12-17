"""Genera poster_web/src/data/realData.ts con los datos reales de results/. uso: python make_poster_data.py <repo>"""
import sys, json, math
from pathlib import Path
import numpy as np, pandas as pd

R = Path(sys.argv[1]); RES = R / 'results'
ENF = {'A': 'DMAE', 'N': 'Sano', 'D': 'RD', 'G': 'Glaucoma'}

def box(x, group, clip=None):
    x = np.asarray(pd.Series(x).dropna(), float)
    q1, med, q3 = np.percentile(x, [25, 50, 75]); iqr = q3 - q1
    lo = x[x >= q1 - 1.5 * iqr].min(); hi = x[x <= q3 + 1.5 * iqr].max()
    if clip is not None:
        hi = min(hi, clip)
    return dict(group=str(group), min=round(lo, 4), q1=round(q1, 4), median=round(med, 4), q3=round(q3, 4), max=round(hi, 4))

out = {}
# --- vasos (test FIVES) ---
for name, met in (('VESSEL_DICE_BOXES', 'dice'), ('VESSEL_CLDICE_BOXES', 'cldice')):
    d = {}
    for key, f in (('frangi', 'seg_frangi_fives.csv'), ('unet', 'seg_unet_std_fives.csv')):
        t = pd.read_csv(RES / f); t = t[(t.subconjunto == 'test') & (t.metrica == met)]
        t['enf'] = t.imagen.str.split('_').str[-1]
        d[key] = [box(t[t.enf == k].valor, v) for k, v in ENF.items()]
    out[name] = d
# --- coherencia A/V ---
s = pd.read_csv(RES / 'av_refine_fives_saltos.csv')
out['AV_COHERENCE_DATA'] = [dict(group=v, **{k: dict(mean=round(s[(s.grupo == g) & (s.metodo == m)].saltos.mean(), 2),
                                                     sd=round(s[(s.grupo == g) & (s.metodo == m)].saltos.std(), 2))
                                             for k, m in (('pixel', 'pixel'), ('segmentVote', 'segment'), ('neighbors', 'graph_l0.3'))})
                            for g, v in (('A', 'DMAE'), ('D', 'RD'), ('G', 'Glaucoma'), ('N', 'Sano'))]
# --- disco por fuente ---
dt = pd.read_csv(RES / 'disc_test.csv')
dt['fuente'] = dt.dataset.str.replace(r'-(train|val|test)$', '', regex=True).str.replace('REFUGE1', 'REFUGE').str.replace('DRISHTI-GS1', 'Drishti-GS')
orden = dt[dt.metodo == 'unet_disco'].groupby('fuente').imagen.nunique().sort_values(ascending=False).index.tolist()
for name, met, clip in (('DISC_DICE_BOXES', 'dice', None), ('DISC_ERROR_BOXES', 'err_centro', 1.0)):
    out[name] = {k: [box(dt[(dt.metodo == m) & (dt.metrica == met) & (dt.fuente == f)].valor,
                         f.replace('Drishti-GS', 'Drishti'), clip) for f in orden]
                 for k, m in (('clasico', 'disco_clasico'), ('unet', 'unet_disco'))}
# --- biomarcadores por grado (EyePACS, ejecución completa) ---
a = pd.read_csv(RES / 'biomarcadores_eyepacs_ancho.csv'); e6 = pd.read_csv(RES / 'e6_biomarcadores_por_grado.csv').set_index('metrica')
def fmt(v, d=3): return f'{v:.{d}f}'.replace('.', ',')
def pfmt(p):
    if p < 1e-3:
        return 'p < 0,001'
    return f'p = {fmt(p, 2)}'
panels = []
for pid, col, label in (('fractal', 'fractal_dim', 'Dim. fractal'), ('densidad', 'density', 'Densidad'), ('segmentos', 'n_segments', 'N.º segmentos'),
                        ('crve', 'crve', 'CRVE (px)'), ('calibre', 'width_mean', 'Calibre medio (px)'), ('avr', 'avr', 'AVR')):
    g = [box(a[a.grado_rd == k][col], k) for k in range(5)]
    lo = min(x['min'] for x in g); hi = max(x['max'] for x in g); pad = (hi - lo) * 0.06
    ymin, ymax = lo - pad, hi + pad
    ticks = [round(t, 4) for t in np.linspace(ymin + (ymax - ymin) * 0.15, ymax - (ymax - ymin) * 0.15, 3)]
    r = e6.loc[col]
    panels.append(dict(id=pid, label=label, statText=f'ε² {fmt(r.eps2, 2)} · {pfmt(r.p_holm)}', yMin=round(ymin, 4), yMax=round(ymax, 4),
                       yTicks=ticks, significant=bool(r.p_holm < 0.05),
                       grades=[dict(grade=x['group'], q1=x['q1'], median=x['median'], q3=x['q3'], min=x['min'], max=x['max']) for x in g]))
out['BIOMARKER_PANELS'] = panels
# --- importancia ---
NOM = {'dm_mean': 'DM media', 'dm_median': 'DM mediana', 'dm_wmean': 'DM ponderada', 'soam_mean': 'SOAM', 'density': 'Densidad',
       'fractal_dim': 'Dim. fractal', 'n_segments': 'N.º segmentos', 'width_mean': 'Calibre medio', 'width_median': 'Calibre mediano',
       'crae': 'CRAE', 'crve': 'CRVE', 'avr': 'AVR', 'n_arteries': 'N.º arterias (zona B)', 'n_veins': 'N.º venas (zona B)'}
e9 = pd.read_csv(RES / 'e9_importancia_permutacion.csv')
out['PERMUTATION_IMPORTANCE'] = [dict(name=NOM[r.metrica], drop=round(max(r.importancia, 0), 4), sd=round(r.de, 4)) for r in e9.itertuples()]
# --- E4 y E8 ---
ic = pd.read_csv(RES / 'e4_icc.csv')
out['ICC_ROWS'] = [dict(name=NOM[b], unet=round(ic[(ic.metodo == 'unet_std') & (ic.biomarcador == b)].icc.iloc[0], 3),
                        unetLo=round(ic[(ic.metodo == 'unet_std') & (ic.biomarcador == b)].icc_lo.iloc[0], 3),
                        unetHi=round(ic[(ic.metodo == 'unet_std') & (ic.biomarcador == b)].icc_hi.iloc[0], 3),
                        frangi=round(ic[(ic.metodo == 'frangi') & (ic.biomarcador == b)].icc.iloc[0], 3))
                   for b in ['density', 'fractal_dim', 'n_segments', 'width_mean', 'width_median', 'dm_wmean', 'dm_mean', 'soam_mean', 'dm_median']]
c = pd.read_csv(RES / 'e8_cnn_combinacion.csv'); c = c[c.metrica.str.startswith('AUC')]
out['CLASSIFIER_AUC'] = [dict(name=n, auc=round(r.valor, 3), lo=round(r.ic_lo, 3), hi=round(r.ic_hi, 3))
                         for n, r in zip(['CNN (imagen)', 'Solo biomarcadores', 'CNN + biomarcadores'], c.itertuples())]

types = {'VESSEL_DICE_BOXES': '{ frangi: BoxStat[]; unet: BoxStat[] }', 'VESSEL_CLDICE_BOXES': '{ frangi: BoxStat[]; unet: BoxStat[] }',
         'AV_COHERENCE_DATA': 'CoherenceGroup[]', 'DISC_DICE_BOXES': '{ clasico: BoxStat[]; unet: BoxStat[] }',
         'DISC_ERROR_BOXES': '{ clasico: BoxStat[]; unet: BoxStat[] }', 'BIOMARKER_PANELS': 'BiomarkerGradePanel[]',
         'PERMUTATION_IMPORTANCE': 'ImportanceItem[]',
         'ICC_ROWS': '{ name: string; unet: number; unetLo: number; unetHi: number; frangi: number }[]',
         'CLASSIFIER_AUC': '{ name: string; auc: number; lo: number; hi: number }[]'}
ts = ['// Generado automáticamente a partir de results/ (make_poster_data.py). No editar a mano.',
      "import type { BoxStat, CoherenceGroup, BiomarkerGradePanel, ImportanceItem } from './posterData';", '']
for k, v in out.items():
    ts.append(f'export const {k}: {types[k]} = {json.dumps(v, ensure_ascii=False, indent=2)};\n')
(R / 'poster_web' / 'src' / 'data' / 'realData.ts').write_text('\n'.join(ts), encoding='utf-8')

# --- posterData.ts: quitar los datos inventados y reexportar los reales ---
p = R / 'poster_web' / 'src' / 'data' / 'posterData.ts'; s = p.read_text(encoding='utf-8')
if 'export const VESSEL_DICE_BOXES' not in s:
    print('posterData ya actualizado'); sys.exit(0)
a0 = s.index('export const VESSEL_DICE_BOXES'); a1 = s.index('export const CONCLUSIONS')
s = s[:a0] + ("export {\n  VESSEL_DICE_BOXES,\n  VESSEL_CLDICE_BOXES,\n  AV_COHERENCE_DATA,\n  DISC_DICE_BOXES,\n  DISC_ERROR_BOXES,\n"
              "  BIOMARKER_PANELS,\n  PERMUTATION_IMPORTANCE,\n  ICC_ROWS,\n  CLASSIFIER_AUC,\n} from './realData';\n\n") + s[a1:]
s = s.replace("'Los biomarcadores predicen la RD referible mejor que el azar (AUC 0,71), con información limitada frente a las lesiones.',",
              "'Densidad, dimensión fractal y n.º de segmentos son fiables (ICC ≥ 0,92 frente a la máscara manual) y son los que más se asocian a la RD.',\n"
              "  'Los biomarcadores predicen la RD referible mejor que el azar (AUC 0,71), pero una CNN sobre la imagen llega a 0,93 y combinarlos no la mejora.',")
s = s.replace("{ name: 'AVR', detail: 'Cociente arteria/vena (CRAE / CRVE), invariante entre grados de RD' }",
              "{ name: 'AVR', detail: 'Cociente arteria/vena (CRAE / CRVE); no cambia entre grados de RD (p = 0,33)' }")
s = s.replace("detail: 'U-Net sobre RGB + Frangi como referencia'", "detail: 'U-Net (verde + CLAHE) + Frangi como referencia'")
p.write_text(s, encoding='utf-8')
print('ok', {k: (len(v) if isinstance(v, list) else list(v)) for k, v in out.items()})
