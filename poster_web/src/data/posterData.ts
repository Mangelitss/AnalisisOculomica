export interface PipelineStep {
  id: string;
  title: string;
  detail: string;
  row: 1 | 2;
  col: number;
  techSpec: string;
}

export interface DatasetRow {
  name: string;
  images: string;
  numericCount: number;
  usage: string;
}

export interface VesselMetricRow {
  metric: string;
  unet: number;
  unetDisplay: string;
  frangi: number;
  frangiDisplay: string;
}

export interface BoxStat {
  group: string;
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
}

export interface CoherenceGroup {
  group: string;
  pixel: { mean: number; sd: number };
  segmentVote: { mean: number; sd: number };
  neighbors: { mean: number; sd: number };
}

export interface BiomarkerGradePanel {
  id: string;
  label: string;
  statText: string;
  yMin: number;
  yMax: number;
  yTicks: number[];
  grades: {
    grade: string;
    q1: number;
    median: number;
    q3: number;
    min: number;
    max: number;
  }[];
  significant: boolean;
}

export interface ImportanceItem {
  name: string;
  drop: number;
  sd: number;
}

export const POSTER_META = {
  kicker: 'Análisis y Procesado de Imágenes Clínicas',
  title: 'Oculómica: extracción automatizada de parámetros vasculares y riesgo microvascular',
  subtitle:
    'De la retinografía a 14 biomarcadores vasculares: segmentación, arteria/vena, disco óptico y análisis por grado de retinopatía diabética',
  authors: [
    'Miguel Ángel Amorós',
    'Joel Gomaríz',
    'Jorge Viudes',
    'Francisco Vivancos',
  ],
  footer:
    'Prototipo académico de investigación, no apto para diagnóstico. Código: repositorio AnalisisOculomica · Kaggle (GPU T4) · Datos: FIVES, LES-AV y SMDG, EyePACS (Diabetic Retinopathy, resized).',
};

export const BIOMARKER_FAMILIES = [
  { name: 'Tortuosidad', detail: 'DM media, mediana, ponderada y SOAM sobre segmentos arteriales y venosos' },
  { name: 'Densidad', detail: 'Fracción de área vascular y número total de segmentos conectados' },
  { name: 'Dimensión fractal', detail: 'Complejidad multiescala del árbol vascular por conteo de cajas' },
  { name: 'Calibres CRAE/CRVE', detail: 'Equivalente arteriolar y venular central medidos en la zona B de Knudtson' },
  { name: 'AVR', detail: 'Cociente arteria/vena (CRAE / CRVE); no cambia entre grados de RD (p = 0,33)' },
];

export const PIPELINE_STEPS: PipelineStep[] = [
  {
    id: 'retinografia',
    title: 'Retinografía',
    detail: 'FIVES · LES-AV · SMDG · EyePACS',
    row: 1,
    col: 1,
    techSpec: 'Entrada RGB de fondo de ojo procedente de 4 cohortes públicas clínicas y de cribado.',
  },
  {
    id: 'preprocesado',
    title: 'Preprocesado',
    detail: 'FOV circular → 1024 × 1024 px · recortes',
    row: 1,
    col: 2,
    techSpec: 'Normalización geométrica del campo de visión circular a escala fija de 1024 px.',
  },
  {
    id: 'calidad',
    title: 'Calidad',
    detail: 'brillo · contraste · nitidez · saturación',
    row: 1,
    col: 3,
    techSpec: 'Cálculo de métricas de control de calidad para descontar artefactos de desenfoque.',
  },
  {
    id: 'vasos',
    title: 'Vasos',
    detail: 'U-Net (verde + CLAHE) + Frangi como referencia',
    row: 1,
    col: 4,
    techSpec: 'Segmentación binaria profunda con preservación de conectividad frente a filtrado clásico.',
  },
  {
    id: 'av',
    title: 'Arteria / vena',
    detail: 'U-Net 3 clases + regularización por grafo',
    row: 2,
    col: 4,
    techSpec: 'Esqueleto → grafo de segmentos → regularización laplaciana (W + λL)x = Ws.',
  },
  {
    id: 'disco',
    title: 'Disco óptico',
    detail: 'U-Net + respaldo clásico · zona B de Knudtson',
    row: 2,
    col: 3,
    techSpec: 'Detección robusta del disco y anillo 1–1,5 diámetros para medida estandarizada.',
  },
  {
    id: 'biomarcadores',
    title: 'Biomarcadores',
    detail: '14 parámetros: tortuosidad, densidad, fractal, calibres',
    row: 2,
    col: 2,
    techSpec: 'Extracción determinista en formato largo sobre máscaras normalizadas.',
  },
  {
    id: 'analisis',
    title: 'Análisis',
    detail: 'EyePACS por grado RD · clasificador RF · permutación',
    row: 2,
    col: 1,
    techSpec: 'Contraste Kruskal-Wallis + Holm y bosque aleatorio con validación cruzada de 5 particiones.',
  },
];

export const DATASETS: DatasetRow[] = [
  { name: 'FIVES', images: '800', numericCount: 800, usage: 'Vasos: 510 / 90 / 200 test' },
  { name: 'LES-AV (SMDG)', images: '22', numericCount: 22, usage: 'Arteria/vena' },
  { name: 'SMDG (disco)', images: '3103', numericCount: 3103, usage: 'Disco óptico (466 test)' },
  { name: 'EyePACS', images: '1500', numericCount: 1500, usage: '300 por grado, 1 ojo/paciente' },
];

export const VESSEL_METRICS: VesselMetricRow[] = [
  { metric: 'Dice', unet: 0.892, unetDisplay: '0,892', frangi: 0.439, frangiDisplay: '0,439' },
  { metric: 'clDice (conectividad)', unet: 0.9, unetDisplay: '0,900', frangi: 0.405, frangiDisplay: '0,405' },
  { metric: 'Sensibilidad', unet: 0.88, unetDisplay: '0,880', frangi: 0.41, frangiDisplay: '0,410' },
];

export {
  VESSEL_DICE_BOXES,
  VESSEL_CLDICE_BOXES,
  AV_COHERENCE_DATA,
  DISC_DICE_BOXES,
  DISC_ERROR_BOXES,
  BIOMARKER_PANELS,
  PERMUTATION_IMPORTANCE,
  ICC_ROWS,
  CLASSIFIER_AUC,
} from './realData';

export const CONCLUSIONS = [
  'Pipeline reproducible que combina deep learning y procesado clásico (grafo, laplaciana).',
  'La U-Net duplica el Dice de Frangi y conserva la conectividad que necesitan los biomarcadores.',
  'La complejidad del árbol vascular (dimensión fractal, densidad) disminuye con la gravedad de la RD; el AVR no.',
  'Densidad, dimensión fractal y n.º de segmentos son fiables (ICC ≥ 0,92 frente a la máscara manual) y son los que más se asocian a la RD.',
  'Los biomarcadores predicen la RD referible mejor que el azar (AUC 0,71), pero una CNN sobre la imagen llega a 0,93 y combinarlos no la mejora.',
];

export const POSTER_SECTIONS = [
  { id: 'sec-1', number: 1, title: 'Pregunta y objetivo' },
  { id: 'sec-2', number: 2, title: 'Sistema implementado' },
  { id: 'sec-3', number: 3, title: 'Datos' },
  { id: 'sec-4', number: 4, title: 'Vasos: U-Net frente a Frangi' },
  { id: 'sec-5', number: 5, title: 'Arteria / vena' },
  { id: 'sec-6', number: 6, title: 'Disco óptico' },
  { id: 'sec-7', number: 7, title: '¿Son fiables los biomarcadores? (E4)' },
  { id: 'sec-8', number: 8, title: 'Biomarcadores por grado de RD' },
  { id: 'sec-9', number: 9, title: 'Clasificar el grado de RD (E8/E9)' },
  { id: 'sec-10', number: 10, title: 'Conclusiones' },
];
