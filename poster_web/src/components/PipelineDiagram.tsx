import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { ArrowDown, ArrowLeft, ArrowRight } from 'lucide-react';
import { PIPELINE_STEPS, type PipelineStep } from '../data/posterData';

interface PipelineDiagramProps {
  compact?: boolean;
}

export function PipelineDiagram({ compact = false }: PipelineDiagramProps) {
  const [activeIndex, setActiveIndex] = useState<number>(0);

  useEffect(() => {
    const timer = setInterval(() => {
      setActiveIndex((prev) => (prev + 1) % PIPELINE_STEPS.length);
    }, 1700);
    return () => clearInterval(timer);
  }, []);

  const row1 = PIPELINE_STEPS.slice(0, 4); // left to right: 0,1,2,3
  const row2Display = [...PIPELINE_STEPS.slice(4, 8)].reverse(); // visual left-to-right: Análisis(7), Biomarcadores(6), Disco(5), Arteria/vena(4)

  const activeStep: PipelineStep = PIPELINE_STEPS[activeIndex];

  const getStepIndex = (id: string) => PIPELINE_STEPS.findIndex((s) => s.id === id);

  return (
    <div className="space-y-3">
      <div className="text-[11px] font-mono text-slate-500 truncate">
        src/pipeline.py · FOV 1024 px
      </div>

      {/* Row 1: left to right */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 items-stretch">
        {row1.map((step, idx) => {
          const stepIdx = getStepIndex(step.id);
          const isActive = stepIdx === activeIndex;
          const isVisited = stepIdx < activeIndex;

          return (
            <div key={step.id} className="relative flex items-center">
              <motion.button
                type="button"
                onClick={() => {
                  setActiveIndex(stepIdx);
                }}
                animate={{
                  scale: isActive ? 1.02 : 1,
                }}
                transition={{ duration: 0.2 }}
                className={`w-full h-full text-left rounded-md border px-2.5 py-2 transition-colors cursor-pointer ${
                  isActive
                    ? 'border-blue-600 bg-blue-50/80 shadow-xs'
                    : isVisited
                      ? 'border-blue-200 bg-white'
                      : 'border-slate-200 bg-slate-50/70 hover:border-slate-300'
                }`}
              >
                <div className="flex items-center justify-between gap-1 mb-0.5">
                  <span
                    className={`text-[11px] font-semibold leading-tight ${
                      isActive ? 'text-blue-900' : 'text-slate-800'
                    }`}
                  >
                    {step.title}
                  </span>
                  <span className="text-[10px] font-mono tabular-nums text-slate-400">
                    0{stepIdx + 1}
                  </span>
                </div>
                {!compact && (
                  <p className="text-[10px] leading-snug text-slate-500">
                    {step.detail}
                  </p>
                )}
              </motion.button>

              {idx < row1.length - 1 && (
                <div className="hidden sm:flex items-center justify-center w-2 -mr-2 z-10 pointer-events-none">
                  <ArrowRight
                    className={`w-3 h-3 transition-colors ${
                      stepIdx < activeIndex ? 'text-blue-600' : 'text-slate-300'
                    }`}
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Connector between Row 1 (Vasos, right) and Row 2 (Arteria / vena, right) */}
      <div className="grid grid-cols-4">
        <div className="col-start-4 flex justify-center">
          <motion.div
            animate={{
              y: activeIndex === 3 || activeIndex === 4 ? [0, 3, 0] : 0,
            }}
            transition={{ duration: 0.9, repeat: activeIndex === 3 || activeIndex === 4 ? Infinity : 0 }}
          >
            <ArrowDown
              className={`w-3.5 h-3.5 ${
                activeIndex >= 4 ? 'text-blue-600' : 'text-slate-300'
              }`}
            />
          </motion.div>
        </div>
      </div>

      {/* Row 2: visual left-to-right shows Análisis <- Biomarcadores <- Disco <- Arteria/vena */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 items-stretch">
        {row2Display.map((step, idx) => {
          const stepIdx = getStepIndex(step.id);
          const isActive = stepIdx === activeIndex;
          const isVisited = stepIdx < activeIndex;
          const isFinal = step.id === 'analisis';

          return (
            <div key={step.id} className="relative flex items-center">
              <motion.button
                type="button"
                onClick={() => {
                  setActiveIndex(stepIdx);
                }}
                animate={{
                  scale: isActive ? 1.02 : 1,
                }}
                transition={{ duration: 0.2 }}
                className={`w-full h-full text-left rounded-md border px-2.5 py-2 transition-colors cursor-pointer ${
                  isActive
                    ? isFinal
                      ? 'border-emerald-600 bg-emerald-50/80 shadow-xs'
                      : 'border-blue-600 bg-blue-50/80 shadow-xs'
                    : isVisited
                      ? 'border-blue-200 bg-white'
                      : 'border-slate-200 bg-slate-50/70 hover:border-slate-300'
                }`}
              >
                <div className="flex items-center justify-between gap-1 mb-0.5">
                  <span
                    className={`text-[11px] font-semibold leading-tight ${
                      isActive
                        ? isFinal
                          ? 'text-emerald-900'
                          : 'text-blue-900'
                        : 'text-slate-800'
                    }`}
                  >
                    {step.title}
                  </span>
                  <span className="text-[10px] font-mono tabular-nums text-slate-400">
                    0{stepIdx + 1}
                  </span>
                </div>
                {!compact && (
                  <p className="text-[10px] leading-snug text-slate-500">
                    {step.detail}
                  </p>
                )}
              </motion.button>

              {idx < row2Display.length - 1 && (
                <div className="hidden sm:flex items-center justify-center w-2 -mr-2 z-10 pointer-events-none">
                  <ArrowLeft
                    className={`w-3 h-3 transition-colors ${
                      stepIdx <= activeIndex ? 'text-blue-600' : 'text-slate-300'
                    }`}
                  />
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Active step detail inspector */}
      <div className="rounded-md border border-slate-200 bg-slate-50/90 px-3 py-2 text-xs text-slate-700">
        <div className="flex items-center justify-between gap-2 mb-0.5">
          <span className="font-semibold text-slate-900">
            Paso 0{activeIndex + 1} · {activeStep.title}
          </span>
          <span className="font-mono text-[10px] text-blue-700">
            {activeStep.detail}
          </span>
        </div>
        <p className="text-[11px] text-slate-600 leading-relaxed">
          {activeStep.techSpec}
        </p>
      </div>

      <p className="text-[10px] font-mono text-center text-slate-500 pt-0.5">
        analyze(path) → analyze_image(img) → máscaras normalizadas + 14 biomarcadores (formato largo)
      </p>
    </div>
  );
}
