import { useState } from 'react';
import { motion } from 'framer-motion';
import { AnimatedNumber } from './components/AnimatedNumber';
import { PipelineDiagram } from './components/PipelineDiagram';
import {
  AvCoherenceChart,
  BiomarkerGradeGrid,
  ClassifierChart,
  IccChart,
  OpticDiscChart,
  PermutationImportanceChart,
  VesselComparisonChart,
} from './components/PosterCharts';
import { KnudtsonZoneBPreview, RetinaComparator } from './components/RetinaComparator';
import {
  BIOMARKER_FAMILIES,
  CONCLUSIONS,
  DATASETS,
  POSTER_META,
  VESSEL_METRICS,
} from './data/posterData';

function PosterCard({
  id,
  number,
  title,
  subtitle,
  delay,
  dark = false,
  children,
}: {
  id: string;
  number: number;
  title: string;
  subtitle?: string;
  delay: number;
  dark?: boolean;
  children: React.ReactNode;
}) {
  return (
    <motion.section
      id={id}
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, delay, ease: [0.16, 1, 0.3, 1] }}
      className={`rounded-lg border p-4 sm:p-5 transition-colors ${
        dark
          ? 'bg-[#0B1A33] border-slate-800 text-slate-100'
          : 'bg-white border-slate-200/90 text-slate-900 hover:border-slate-300'
      }`}
    >
      <div className="mb-3">
        <h2
          className={`text-[15px] sm:text-base font-bold tracking-tight leading-snug ${
            dark ? 'text-white' : 'text-[#0B1A33]'
          }`}
        >
          {number}. {title}
        </h2>
        {subtitle && (
          <p
            className={`text-[11px] font-mono mt-0.5 ${
              dark ? 'text-slate-300' : 'text-slate-500'
            }`}
          >
            {subtitle}
          </p>
        )}
      </div>

      {children}
    </motion.section>
  );
}

export default function App() {
  const [activeBiomarkerFamily, setActiveBiomarkerFamily] = useState<number>(0);

  const renderSectionBody = (sectionNumber: number) => {
    switch (sectionNumber) {
      case 1:
        return (
          <div className="space-y-3 text-[13px] leading-relaxed text-slate-700">
            <p>
              La retina es la única ventana no invasiva a la microcirculación.{' '}
              <strong className="font-semibold text-slate-900">
                ¿Cambian los biomarcadores vasculares medidos automáticamente con la gravedad de la retinopatía diabética (RD) y ayudan a clasificarla?
              </strong>
            </p>
            <p>
              <strong className="font-semibold text-slate-900">Objetivo:</strong> un sistema reproducible que lleve una retinografía en color hasta 14 biomarcadores (tortuosidad, densidad, dimensión fractal, calibres CRAE/CRVE y AVR).
            </p>

            {/* Interactive 5 biomarker families explorer */}
            <div className="pt-1 space-y-2">
              <div className="flex flex-wrap gap-1.5">
                {BIOMARKER_FAMILIES.map((fam, idx) => (
                  <button
                    key={fam.name}
                    type="button"
                    onClick={() => setActiveBiomarkerFamily(idx)}
                    className={`px-2.5 py-1 text-[11px] font-medium rounded border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                      activeBiomarkerFamily === idx
                        ? 'border-blue-600 bg-blue-50 text-blue-900'
                        : 'border-slate-200 bg-slate-50 text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {fam.name}
                  </button>
                ))}
              </div>
              <p className="text-[11.5px] text-slate-600 rounded border border-slate-200 bg-slate-50/70 px-3 py-2">
                <span className="font-semibold text-slate-800">
                  {BIOMARKER_FAMILIES[activeBiomarkerFamily].name}:
                </span>{' '}
                {BIOMARKER_FAMILIES[activeBiomarkerFamily].detail}
              </p>
            </div>
          </div>
        );

      case 2:
        return <PipelineDiagram />;

      case 3:
        return (
          <div className="space-y-3">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-1.5 pr-2 font-semibold">Conjunto</th>
                    <th className="py-1.5 px-2 font-semibold text-right">Imágenes</th>
                    <th className="py-1.5 pl-2 font-semibold">Uso</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {DATASETS.map((row, idx) => (
                    <motion.tr
                      key={row.name}
                      initial={{ opacity: 0, x: -8 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ duration: 0.35, delay: 0.1 + idx * 0.06 }}
                      className="hover:bg-slate-50/80 transition-colors"
                    >
                      <td className="py-2 pr-2 font-medium text-slate-900 whitespace-nowrap">
                        {row.name}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums font-semibold text-blue-800">
                        <AnimatedNumber
                          value={row.numericCount}
                          decimals={0}
                        />
                      </td>
                      <td className="py-2 pl-2 text-slate-600">{row.usage}</td>
                    </motion.tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-[11.5px] leading-relaxed text-slate-600">
              Particiones por paciente en EyePACS (la versión previa mezclaba 8097 pacientes). Todo se elige en validación; el test se usa una sola vez.
            </p>
          </div>
        );

      case 4:
        return (
          <div className="space-y-3">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-1.5 pr-2 font-semibold">Métrica</th>
                    <th className="py-1.5 px-2 font-semibold text-right">U-Net</th>
                    <th className="py-1.5 pl-2 font-semibold text-right">Frangi</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {VESSEL_METRICS.map((m) => (
                    <tr key={m.metric}>
                      <td className="py-1.5 pr-2 font-medium text-slate-800">{m.metric}</td>
                      <td className="py-1.5 px-2 text-right font-mono tabular-nums font-bold text-blue-700">
                        <AnimatedNumber value={m.unet} decimals={3} />
                      </td>
                      <td className="py-1.5 pl-2 text-right font-mono tabular-nums text-slate-500">
                        <AnimatedNumber value={m.frangi} decimals={3} />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="rounded-md border border-blue-200 bg-blue-50/75 px-3 py-2 text-xs text-slate-800">
              <strong className="font-semibold text-blue-950">
                La U-Net gana en las 200 imágenes
              </strong>{' '}
              (Wilcoxon <span className="font-mono">p &lt; 10⁻¹⁰</span>), con la mayor ventaja en RD y glaucoma.
            </div>

            <VesselComparisonChart />
          </div>
        );

      case 5:
        return (
          <div className="space-y-3.5">
            <div className="grid grid-cols-3 gap-2">
              <div className="rounded-md border border-slate-200 bg-slate-50/80 p-2.5 text-center">
                <div className="text-lg sm:text-xl font-bold text-[#0B1A33]">
                  <AnimatedNumber value={0.898} decimals={3} />
                </div>
                <div className="text-[10.5px] leading-tight text-slate-600 mt-1">
                  exactitud A/V (LES-AV, n = 4)
                </div>
              </div>
              <div className="rounded-md border border-slate-200 bg-slate-50/80 p-2.5 text-center">
                <div className="text-lg sm:text-xl font-bold text-emerald-700">
                  <AnimatedNumber value={74.5} decimals={1} prefix="−" suffix=" %" />
                </div>
                <div className="text-[10.5px] leading-tight text-slate-600 mt-1">
                  cambios de clase espurios (FIVES)
                </div>
              </div>
              <div className="rounded-md border border-slate-200 bg-slate-50/80 p-2.5 text-center">
                <div className="text-lg sm:text-xl font-bold text-blue-700 font-mono tabular-nums">
                  40/40
                </div>
                <div className="text-[10.5px] leading-tight text-slate-600 mt-1">
                  imágenes mejoran · p = 1,8·10⁻¹²
                </div>
              </div>
            </div>

            <p className="text-xs leading-relaxed text-slate-700">
              Posproceso propio: esqueleto → grafo de segmentos → regularización con la laplaciana,{' '}
              <span className="font-mono font-semibold text-slate-900 bg-slate-100 px-1.5 py-0.5 rounded">
                (W + λL)x = Ws
              </span>
              . Impone que un vaso no cambia de tipo a lo largo de su recorrido.
            </p>

            <RetinaComparator />

            <AvCoherenceChart />
          </div>
        );

      case 6:
        return (
          <div className="space-y-3.5">
            <div className="grid grid-cols-3 gap-2">
              <div className="rounded-md border border-slate-200 bg-slate-50/80 p-2.5 text-center">
                <div className="text-lg sm:text-xl font-bold text-[#0B1A33]">
                  <AnimatedNumber value={0.957} decimals={3} />
                </div>
                <div className="text-[10.5px] leading-tight text-slate-600 mt-1">
                  Dice mediano
                </div>
              </div>
              <div className="rounded-md border border-slate-200 bg-slate-50/80 p-2.5 text-center">
                <div className="text-lg sm:text-xl font-bold text-blue-700">
                  <AnimatedNumber value={3.7} decimals={1} suffix=" %" />
                </div>
                <div className="text-[10.5px] leading-tight text-slate-600 mt-1">
                  error del centro (respecto al radio)
                </div>
              </div>
              <div className="rounded-md border border-slate-200 bg-slate-50/80 p-2.5 text-center">
                <div className="text-lg sm:text-xl font-bold text-emerald-700">
                  <AnimatedNumber value={99.4} decimals={1} suffix=" %" />
                </div>
                <div className="text-[10.5px] leading-tight text-slate-600 mt-1">
                  discos con error &lt; medio radio
                </div>
              </div>
            </div>

            <p className="text-xs leading-relaxed text-slate-700">
              Localiza la zona B de Knudtson (1–1,5 diámetros de disco), donde se miden CRAE, CRVE y AVR.{' '}
              <span className="font-medium text-slate-900">Método clásico solo: Dice 0,849.</span>
            </p>

            <KnudtsonZoneBPreview />

            <OpticDiscChart />
          </div>
        );

      case 7:
        return (
          <div className="space-y-3">
            <IccChart />
            <ul className="space-y-1.5 text-xs text-slate-700 list-disc pl-4">
              <li>
                Con la U-Net pasan el criterio <strong className="text-slate-900">densidad (0,98), dimensión fractal (0,93) y n.º de segmentos (0,92)</strong>: justo los que más cambian con la RD.
              </li>
              <li>No pasan los calibres ni la tortuosidad; con Frangi no pasa ninguno.</li>
            </ul>
          </div>
        );

      case 8:
        return (
          <div className="space-y-3">
            <BiomarkerGradeGrid />

            <ul className="space-y-1.5 text-xs text-slate-700 list-disc pl-4">
              <li>
                <strong className="text-slate-900">13 de 14 biomarcadores</strong> cambian con el grado.
              </li>
              <li>
                Efecto grande en dimensión fractal (<span className="font-mono">ε² = 0,24</span>), n.º de segmentos y densidad (<span className="font-mono">0,21</span>): la caída se concentra en la RD proliferativa.
              </li>
              <li>
                El <strong className="text-slate-900">AVR no cambia</strong> (<span className="font-mono">p = 0,33</span>).
              </li>
            </ul>

            <div className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-[11.5px] text-slate-700">
              <strong className="text-slate-900">Control de calidad:</strong> la nitidez empeora con el grado, pero al descontarla la asociación se mantiene (dimensión fractal{' '}
              <span className="font-mono font-medium text-slate-900">ρ = −0,43 → −0,36</span>).
            </div>
          </div>
        );

      case 9:
        return (
          <div className="space-y-3.5">
            <ClassifierChart />
            <p className="text-[11.5px] leading-relaxed text-slate-600">
              Kappa cuadrático (5 grados): <span className="font-mono">CNN 0,77 · biomarcadores 0,40</span>. Añadir los biomarcadores a la CNN no mejora: aportan <strong className="text-slate-900">interpretabilidad</strong>, no precisión.
            </p>

            <PermutationImportanceChart />

            <figure className="space-y-1">
              <a href="/assets/fig_gradcam.png" target="_blank" rel="noreferrer" title="Abrir a tamaño completo">
                <img
                  src="/assets/fig_gradcam.png"
                  alt="Grad-CAM de la CNN en dos imágenes por grado de RD"
                  className="w-full h-auto rounded border border-slate-200 hover:border-blue-400 transition-colors"
                />
              </a>
              <figcaption className="text-[10.5px] text-slate-500 text-center">
                Grad-CAM (clic para ampliar): en los grados 3–4 la CNN se fija sobre todo en las lesiones.
              </figcaption>
            </figure>
          </div>
        );

      case 10:
        return (
          <div className="space-y-3 text-xs leading-relaxed">
            <ul className="space-y-2 list-disc pl-4 text-slate-200">
              {CONCLUSIONS.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
            <div className="pt-2 border-t border-slate-700/80 text-[11.5px] text-sky-200">
              <strong className="text-white">Pendiente:</strong> validar el AVR (FIVES no tiene arteria/vena), generalización a DRIVE/CHASE y comparación con AutoMorph.
            </div>
          </div>
        );

      default:
        return null;
    }
  };

  return (
    <div className="min-h-screen poster-backdrop flex flex-col">
      {/* Main Poster Sheet */}
      <main id="top" className="flex-1 max-w-[1400px] w-full mx-auto px-3 sm:px-6 py-4 sm:py-6">
        <div className="rounded-xl border border-slate-300/80 bg-[#F8FAFC] shadow-lg overflow-hidden">
          {/* Poster Navy Header Banner */}
          <motion.div
            initial={{ opacity: 0, y: -10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
            className="relative bg-[#0B1A33] text-white px-5 sm:px-8 py-6 sm:py-8 overflow-hidden"
          >
            {/* Continuous subtle ambient light sweep across banner */}
            <motion.div
              aria-hidden="true"
              className="pointer-events-none absolute inset-y-0 -left-1/3 w-2/3 bg-gradient-to-r from-transparent via-sky-400/10 to-transparent skew-x-[-20deg]"
              animate={{ x: ['-20%', '220%'] }}
              transition={{ duration: 5.5, repeat: Infinity, ease: 'easeInOut', repeatDelay: 0.8 }}
            />

            {/* Continuously animated vascular arcs & traveling pulses in background */}
            <svg
              aria-hidden="true"
              viewBox="0 0 800 220"
              className="absolute right-0 top-0 h-full w-auto opacity-30 pointer-events-none"
            >
              {/* Optic disc + Zone B breathing rings */}
              <motion.circle
                cx="500"
                cy="112"
                r="18"
                fill="none"
                stroke="#38bdf8"
                strokeWidth="1.4"
                animate={{ scale: [1, 1.15, 1], opacity: [0.45, 0.9, 0.45] }}
                transition={{ duration: 3.2, repeat: Infinity, ease: 'easeInOut' }}
                style={{ transformOrigin: '500px 112px' }}
              />
              <motion.circle
                cx="500"
                cy="112"
                r="34"
                fill="none"
                stroke="#94a3b8"
                strokeWidth="1"
                strokeDasharray="4 4"
                animate={{ rotate: 360 }}
                transition={{ duration: 28, repeat: Infinity, ease: 'linear' }}
                style={{ transformOrigin: '500px 112px' }}
              />

              {/* Base subtle vessel paths */}
              <path
                d="M 500 112 C 555 56, 645 28, 775 20"
                fill="none"
                stroke="#1e3a5f"
                strokeWidth="2.2"
              />
              <path
                d="M 500 112 C 560 166, 650 194, 780 200"
                fill="none"
                stroke="#1e3a5f"
                strokeWidth="2.2"
              />
              <path
                d="M 555 70 C 605 86, 645 102, 700 96"
                fill="none"
                stroke="#3b1d2a"
                strokeWidth="1.5"
              />
              <path
                d="M 560 154 C 612 138, 656 126, 718 134"
                fill="none"
                stroke="#3b1d2a"
                strokeWidth="1.5"
              />

              {/* Continuous flowing vascular signals */}
              <motion.path
                d="M 500 112 C 555 56, 645 28, 775 20"
                fill="none"
                stroke="#38bdf8"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeDasharray="70 260"
                animate={{ strokeDashoffset: [330, 0] }}
                transition={{ duration: 3.4, repeat: Infinity, ease: 'linear' }}
              />
              <motion.path
                d="M 500 112 C 560 166, 650 194, 780 200"
                fill="none"
                stroke="#38bdf8"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeDasharray="70 260"
                animate={{ strokeDashoffset: [330, 0] }}
                transition={{ duration: 3.4, delay: 0.9, repeat: Infinity, ease: 'linear' }}
              />
              <motion.path
                d="M 555 70 C 605 86, 645 102, 700 96"
                fill="none"
                stroke="#f87171"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeDasharray="45 180"
                animate={{ strokeDashoffset: [225, 0] }}
                transition={{ duration: 2.8, delay: 0.4, repeat: Infinity, ease: 'linear' }}
              />
              <motion.path
                d="M 560 154 C 612 138, 656 126, 718 134"
                fill="none"
                stroke="#f87171"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeDasharray="45 180"
                animate={{ strokeDashoffset: [225, 0] }}
                transition={{ duration: 2.8, delay: 1.4, repeat: Infinity, ease: 'linear' }}
              />
            </svg>

            <div className="relative z-10 max-w-5xl space-y-2.5">
              <p className="text-xs font-medium tracking-wider uppercase text-sky-300">
                {POSTER_META.kicker}
              </p>

              <div className="space-y-2">
                <motion.h1
                  className="text-2xl sm:text-3xl lg:text-[34px] font-extrabold tracking-tight leading-[1.15] text-balance bg-clip-text text-transparent"
                  style={{
                    backgroundImage:
                      'linear-gradient(105deg, #ffffff 30%, #7dd3fc 50%, #ffffff 70%)',
                    backgroundSize: '220% 100%',
                  }}
                  animate={{
                    backgroundPosition: ['120% 0%', '-100% 0%'],
                  }}
                  transition={{
                    duration: 4.5,
                    repeat: Infinity,
                    ease: 'linear',
                  }}
                >
                  {POSTER_META.title}
                </motion.h1>

                {/* Continuous glowing scanner rail under the title */}
                <div className="relative h-[2px] w-48 sm:w-64 bg-slate-700/70 rounded-full overflow-hidden">
                  <motion.div
                    className="absolute inset-y-0 w-16 rounded-full bg-gradient-to-r from-transparent via-sky-400 to-transparent"
                    animate={{ x: ['-64px', '256px'] }}
                    transition={{ duration: 2.6, repeat: Infinity, ease: 'easeInOut' }}
                  />
                </div>
              </div>

              <p className="text-sm sm:text-[15px] text-slate-300 leading-relaxed max-w-4xl">
                {POSTER_META.subtitle}
              </p>

              <div className="pt-2.5 border-t border-slate-700/70">
                <p className="text-xs sm:text-[13px] font-medium text-slate-100">
                  {POSTER_META.authors.join(' · ')}
                </p>
              </div>
            </div>
          </motion.div>

          {/* 3-Column Poster Body */}
          <div className="p-4 sm:p-6 grid grid-cols-1 lg:grid-cols-3 gap-5 items-start">
            {/* Column 1: Sections 1, 2, 3, 4 */}
            <div className="space-y-5">
              <PosterCard
                id="sec-1"
                number={1}
                title="Pregunta y objetivo"
                delay={0.05}
              >
                {renderSectionBody(1)}
              </PosterCard>

              <PosterCard
                id="sec-2"
                number={2}
                title="Sistema implementado"
                subtitle="misma escala (FOV a 1024 px) para todos los métodos"
                delay={0.12}
              >
                {renderSectionBody(2)}
              </PosterCard>

              <PosterCard
                id="sec-3"
                number={3}
                title="Datos"
                delay={0.18}
              >
                {renderSectionBody(3)}
              </PosterCard>

              <PosterCard
                id="sec-4"
                number={4}
                title="Vasos: U-Net frente a Frangi"
                subtitle="Test de FIVES, n = 200"
                delay={0.24}
              >
                {renderSectionBody(4)}
              </PosterCard>
            </div>

            {/* Column 2: Sections 5, 6 */}
            <div className="space-y-5">
              <PosterCard
                id="sec-5"
                number={5}
                title="Arteria / vena"
                subtitle="U-Net de 3 clases (transfer learning) + coherencia por grafo"
                delay={0.14}
              >
                {renderSectionBody(5)}
              </PosterCard>

              <PosterCard
                id="sec-6"
                number={6}
                title="Disco óptico"
                subtitle="U-Net + respaldo clásico · test de SMDG, n = 466"
                delay={0.22}
              >
                {renderSectionBody(6)}
              </PosterCard>

              <PosterCard
                id="sec-7"
                number={7}
                title="¿Son fiables los biomarcadores? (E4)"
                subtitle="ICC(2,1) frente a la máscara manual · test de FIVES, n = 200"
                delay={0.28}
              >
                {renderSectionBody(7)}
              </PosterCard>
            </div>

            {/* Column 3: Sections 7, 8, 9 */}
            <div className="space-y-5">
              <PosterCard
                id="sec-8"
                number={8}
                title="Biomarcadores por grado de RD"
                subtitle="EyePACS · 1500 pacientes · Kruskal-Wallis con corrección de Holm"
                delay={0.16}
              >
                {renderSectionBody(8)}
              </PosterCard>

              <PosterCard
                id="sec-9"
                number={9}
                title="Clasificar el grado de RD (E8/E9)"
                subtitle="Muestra de 1500 · IC 95 % por bootstrap · sin pacientes compartidos"
                delay={0.24}
              >
                {renderSectionBody(9)}
              </PosterCard>

              <PosterCard
                id="sec-10"
                number={10}
                title="Conclusiones"
                delay={0.3}
                dark
              >
                {renderSectionBody(10)}
              </PosterCard>
            </div>
          </div>
          <footer className="px-5 sm:px-8 py-4 border-t border-slate-200 text-[11px] text-slate-500 leading-relaxed">
            {POSTER_META.footer}
          </footer>
        </div>
      </main>
    </div>
  );
}
