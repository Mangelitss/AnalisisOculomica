import { useState } from 'react';
import { motion } from 'framer-motion';
import {
  AV_COHERENCE_DATA,
  BIOMARKER_PANELS,
  CLASSIFIER_AUC,
  ICC_ROWS,
  DISC_DICE_BOXES,
  DISC_ERROR_BOXES,
  PERMUTATION_IMPORTANCE,
  VESSEL_CLDICE_BOXES,
  VESSEL_DICE_BOXES,
  type BoxStat,
} from '../data/posterData';

function fmt(n: number, d = 2) {
  return n.toFixed(d).replace('.', ',');
}

/* -------------------------------------------------------------------------- */
/* Section 4: Vessel U-Net vs Frangi Boxplots                                 */
/* -------------------------------------------------------------------------- */
export function VesselComparisonChart({ replayKey = 0 }: { replayKey?: number }) {
  const [metricView, setMetricView] = useState<'both' | 'dice' | 'cldice'>('both');
  const [hoverInfo, setHoverInfo] = useState<string | null>(null);

  const renderSubplot = (
    title: string,
    data: { frangi: BoxStat[]; unet: BoxStat[] },
    compact: boolean,
  ) => {
    const w = compact ? 235 : 380;
    const h = 152;
    const padL = 28;
    const padR = 10;
    const padT = 18;
    const padB = 24;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const yScale = (val: number) => padT + (1 - val) * plotH;

    return (
      <div className="flex-1 min-w-0">
        <p className="text-[10.5px] font-medium text-slate-700 text-center mb-1">
          {title}
        </p>
        <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
          {[0.0, 0.2, 0.4, 0.6, 0.8, 1.0].map((tick) => {
            const y = yScale(tick);
            return (
              <g key={tick}>
                <line
                  x1={padL}
                  x2={w - padR}
                  y1={y}
                  y2={y}
                  stroke="#e2e8f0"
                  strokeWidth="0.75"
                />
                <text
                  x={padL - 4}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-slate-400 font-mono text-[8px]"
                >
                  {fmt(tick, 1)}
                </text>
              </g>
            );
          })}

          {data.frangi.map((fr, i) => {
            const un = data.unet[i];
            const groupCenter = padL + ((i + 0.5) / data.frangi.length) * plotW;
            const boxW = compact ? 11 : 16;
            const offset = compact ? 8 : 11;

            const drawBox = (
              stat: BoxStat,
              cx: number,
              color: string,
              fill: string,
              methodName: string,
            ) => {
              const yMin = yScale(stat.min);
              const yQ1 = yScale(stat.q1);
              const yMed = yScale(stat.median);
              const yQ3 = yScale(stat.q3);
              const yMax = yScale(stat.max);

              return (
                <motion.g
                  key={`${methodName}-${stat.group}-${replayKey}`}
                  initial={{ opacity: 0, scaleY: 0.2 }}
                  animate={{ opacity: 1, scaleY: 1 }}
                  transition={{ duration: 0.55, delay: i * 0.07, ease: [0.16, 1, 0.3, 1] }}
                  style={{ transformOrigin: `${cx}px ${padT + plotH}px` }}
                  className="cursor-pointer"
                  onMouseEnter={() =>
                    setHoverInfo(
                      `${stat.group} · ${methodName}: mediana ${fmt(stat.median, 2)} (IQR ${fmt(stat.q1, 2)}–${fmt(stat.q3, 2)})`,
                    )
                  }
                  onMouseLeave={() => setHoverInfo(null)}
                >
                  <line x1={cx} x2={cx} y1={yMax} y2={yMin} stroke={color} strokeWidth="1.2" />
                  <line x1={cx - 3.5} x2={cx + 3.5} y1={yMax} y2={yMax} stroke={color} strokeWidth="1.2" />
                  <line x1={cx - 3.5} x2={cx + 3.5} y1={yMin} y2={yMin} stroke={color} strokeWidth="1.2" />
                  <rect
                    x={cx - boxW / 2}
                    y={yQ3}
                    width={boxW}
                    height={Math.max(yQ1 - yQ3, 2)}
                    fill={fill}
                    stroke={color}
                    strokeWidth="1.2"
                    rx="1.5"
                  />
                  <line
                    x1={cx - boxW / 2}
                    x2={cx + boxW / 2}
                    y1={yMed}
                    y2={yMed}
                    stroke="#0f172a"
                    strokeWidth="1.6"
                  />
                </motion.g>
              );
            };

            return (
              <g key={fr.group}>
                {drawBox(fr, groupCenter - offset, '#ea580c', '#fb923c', 'Frangi')}
                {drawBox(un, groupCenter + offset, '#2563eb', '#60a5fa', 'U-Net')}
                <text
                  x={groupCenter}
                  y={h - 6}
                  textAnchor="middle"
                  className="fill-slate-600 text-[8.5px] font-medium"
                >
                  {fr.group}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    );
  };

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3 text-[10.5px]">
          <span className="inline-flex items-center gap-1.5 text-slate-700 font-medium">
            <span className="w-2.5 h-2.5 rounded-xs bg-orange-500 inline-block" />
            Frangi
          </span>
          <span className="inline-flex items-center gap-1.5 text-slate-700 font-medium">
            <span className="w-2.5 h-2.5 rounded-xs bg-blue-500 inline-block" />
            U-Net
          </span>
        </div>

        <div className="inline-flex items-center rounded border border-slate-200 bg-slate-100 p-0.5 text-[10px]">
          {(['both', 'dice', 'cldice'] as const).map((tab) => (
            <button
              key={tab}
              type="button"
              onClick={() => setMetricView(tab)}
              className={`px-2 py-0.5 rounded-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                metricView === tab
                  ? 'bg-white text-slate-900 shadow-2xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {tab === 'both' ? 'Ambos' : tab === 'dice' ? 'Dice' : 'clDice'}
            </button>
          ))}
        </div>
      </div>

      <div className={`flex ${metricView === 'both' ? 'flex-col sm:flex-row gap-2' : 'flex-col'}`}>
        {(metricView === 'both' || metricView === 'dice') &&
          renderSubplot('Dice en test por enfermedad (n = 50/grupo)', VESSEL_DICE_BOXES, metricView === 'both')}
        {(metricView === 'both' || metricView === 'cldice') &&
          renderSubplot('clDice en test por enfermedad (n = 50/grupo)', VESSEL_CLDICE_BOXES, metricView === 'both')}
      </div>

      <div className="h-4 text-[10.5px] font-mono text-slate-600 text-center">
        {hoverInfo ?? 'Pasa el cursor por cualquier caja para ver mediana e IQR'}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Section 5: A/V Coherence Bar Chart                                         */
/* -------------------------------------------------------------------------- */
export function AvCoherenceChart({ replayKey = 0 }: { replayKey?: number }) {
  const [hovered, setHovered] = useState<string | null>(null);
  const w = 380;
  const h = 158;
  const padL = 32;
  const padR = 10;
  const padT = 14;
  const padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxY = 22;
  const yScale = (v: number) => padT + (1 - v / maxY) * plotH;

  const series = [
    { key: 'pixel' as const, label: 'Píxel (red sola)', color: '#ef4444' },
    { key: 'segmentVote' as const, label: 'Voto por segmento', color: '#3b82f6' },
    { key: 'neighbors' as const, label: 'Vecinos λ = 0,3', color: '#10b981' },
  ];

  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[10.5px] font-semibold text-slate-800">
          Coherencia arteria/vena en FIVES (n = 40, 10/grupo)
        </span>
        <div className="flex flex-wrap items-center gap-2.5 text-[10px] text-slate-600">
          {series.map((s) => (
            <span key={s.key} className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-xs inline-block" style={{ backgroundColor: s.color }} />
              {s.label}
            </span>
          ))}
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
        {[0, 5, 10, 15, 20].map((tick) => {
          const y = yScale(tick);
          return (
            <g key={tick}>
              <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="#e2e8f0" strokeWidth="0.75" />
              <text x={padL - 4} y={y + 3} textAnchor="end" className="fill-slate-400 font-mono text-[8px]">
                {tick}
              </text>
            </g>
          );
        })}

        <text
          x={9}
          y={padT + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 9 ${padT + plotH / 2})`}
          className="fill-slate-500 text-[8px]"
        >
          Saltos / 1000 px
        </text>

        {AV_COHERENCE_DATA.map((grp, gi) => {
          const groupCenter = padL + ((gi + 0.5) / AV_COHERENCE_DATA.length) * plotW;
          const barW = 15;
          const gap = 3;

          return (
            <g key={grp.group}>
              {series.map((s, si) => {
                const d = grp[s.key];
                const x = groupCenter + (si - 1) * (barW + gap) - barW / 2;
                const y = yScale(d.mean);
                const barH = padT + plotH - y;
                const yTopErr = yScale(Math.min(maxY, d.mean + d.sd));
                const yBotErr = yScale(Math.max(0, d.mean - d.sd));
                const cx = x + barW / 2;

                return (
                  <motion.g
                    key={`${grp.group}-${s.key}-${replayKey}`}
                    initial={{ scaleY: 0, opacity: 0.2 }}
                    animate={{ scaleY: 1, opacity: 1 }}
                    transition={{ duration: 0.6, delay: gi * 0.08 + si * 0.05, ease: [0.16, 1, 0.3, 1] }}
                    style={{ transformOrigin: `${cx}px ${padT + plotH}px` }}
                    className="cursor-pointer"
                    onMouseEnter={() =>
                      setHovered(`${grp.group} · ${s.label}: ${fmt(d.mean, 1)} ± ${fmt(d.sd, 1)} saltos/1000 px`)
                    }
                    onMouseLeave={() => setHovered(null)}
                  >
                    <rect
                      x={x}
                      y={y}
                      width={barW}
                      height={barH}
                      fill={s.color}
                      rx="1.5"
                      opacity={0.9}
                    />
                    <line x1={cx} x2={cx} y1={yTopErr} y2={yBotErr} stroke="#0f172a" strokeWidth="1.1" />
                    <line x1={cx - 3} x2={cx + 3} y1={yTopErr} y2={yTopErr} stroke="#0f172a" strokeWidth="1.1" />
                  </motion.g>
                );
              })}

              <text
                x={groupCenter}
                y={h - 6}
                textAnchor="middle"
                className="fill-slate-600 text-[9px] font-medium"
              >
                {grp.group}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="h-4 text-[10.5px] font-mono text-slate-600 text-center">
        {hovered ?? 'Menor valor = mayor coherencia vascular (menos saltos espurios)'}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Section 6: Optic Disc Dual Boxplots                                        */
/* -------------------------------------------------------------------------- */
export function OpticDiscChart({ replayKey = 0 }: { replayKey?: number }) {
  const [view, setView] = useState<'dice' | 'error'>('dice');
  const [hovered, setHovered] = useState<string | null>(null);

  const dataset = view === 'dice' ? DISC_DICE_BOXES : DISC_ERROR_BOXES;
  const w = 390;
  const h = 148;
  const padL = 30;
  const padR = 10;
  const padT = 12;
  const padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const yScale = (v: number) => padT + (1 - v) * plotH;

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3 text-[10.5px]">
          <span className="inline-flex items-center gap-1.5 text-slate-700 font-medium">
            <span className="w-2.5 h-2.5 rounded-xs bg-orange-500 inline-block" />
            Clásico
          </span>
          <span className="inline-flex items-center gap-1.5 text-slate-700 font-medium">
            <span className="w-2.5 h-2.5 rounded-xs bg-blue-500 inline-block" />
            U-Net
          </span>
        </div>

        <div className="inline-flex items-center rounded border border-slate-200 bg-slate-100 p-0.5 text-[10px]">
          <button
            type="button"
            onClick={() => setView('dice')}
            className={`px-2 py-0.5 rounded-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              view === 'dice' ? 'bg-white text-slate-900 shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Dice por fuente
          </button>
          <button
            type="button"
            onClick={() => setView('error')}
            className={`px-2 py-0.5 rounded-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              view === 'error' ? 'bg-white text-slate-900 shadow-2xs' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Error centro / radio
          </button>
        </div>
      </div>

      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
        {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((tick) => {
          const y = yScale(tick);
          return (
            <g key={tick}>
              <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="#e2e8f0" strokeWidth="0.75" />
              <text x={padL - 4} y={y + 3} textAnchor="end" className="fill-slate-400 font-mono text-[8px]">
                {fmt(tick, 1)}
              </text>
            </g>
          );
        })}

        {view === 'error' && (
          <line
            x1={padL}
            x2={w - padR}
            y1={yScale(0.5)}
            y2={yScale(0.5)}
            stroke="#10b981"
            strokeDasharray="3 2"
            strokeWidth="1"
          />
        )}

        {dataset.clasico.map((cl, i) => {
          const un = dataset.unet[i];
          const groupCenter = padL + ((i + 0.5) / dataset.clasico.length) * plotW;
          const boxW = 12;
          const offset = 8.5;

          const drawBox = (
            stat: BoxStat,
            cx: number,
            color: string,
            fill: string,
            label: string,
          ) => {
            const yMin = yScale(stat.min);
            const yQ1 = yScale(stat.q1);
            const yMed = yScale(stat.median);
            const yQ3 = yScale(stat.q3);
            const yMax = yScale(stat.max);

            return (
              <motion.g
                key={`${view}-${label}-${stat.group}-${replayKey}`}
                initial={{ opacity: 0, scaleY: 0.2 }}
                animate={{ opacity: 1, scaleY: 1 }}
                transition={{ duration: 0.5, delay: i * 0.05, ease: [0.16, 1, 0.3, 1] }}
                style={{ transformOrigin: `${cx}px ${padT + plotH}px` }}
                className="cursor-pointer"
                onMouseEnter={() =>
                  setHovered(`${stat.group} · ${label}: mediana ${fmt(stat.median, 3)}`)
                }
                onMouseLeave={() => setHovered(null)}
              >
                <line x1={cx} x2={cx} y1={yMax} y2={yMin} stroke={color} strokeWidth="1.1" />
                <rect
                  x={cx - boxW / 2}
                  y={yQ3}
                  width={boxW}
                  height={Math.max(yQ1 - yQ3, 2)}
                  fill={fill}
                  stroke={color}
                  strokeWidth="1.1"
                  rx="1"
                />
                <line
                  x1={cx - boxW / 2}
                  x2={cx + boxW / 2}
                  y1={yMed}
                  y2={yMed}
                  stroke="#0f172a"
                  strokeWidth="1.4"
                />
              </motion.g>
            );
          };

          return (
            <g key={cl.group}>
              {drawBox(cl, groupCenter - offset, '#ea580c', '#fb923c', 'Clásico')}
              {drawBox(un, groupCenter + offset, '#2563eb', '#60a5fa', 'U-Net')}
              <text
                x={groupCenter}
                y={h - 7}
                textAnchor="middle"
                className="fill-slate-600 font-mono text-[7.5px]"
              >
                {cl.group}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="h-4 text-[10.5px] font-mono text-slate-600 text-center">
        {hovered ??
          (view === 'dice'
            ? 'La U-Net supera al método clásico en las 6 fuentes del test'
            : 'Línea verde: umbral de medio radio (< 0,5). El 99,4 % cumple el criterio')}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Section 7: 6-Panel Biomarkers by DR Grade                                  */
/* -------------------------------------------------------------------------- */
export function BiomarkerGradeGrid({ replayKey = 0 }: { replayKey?: number }) {
  const [selectedPanel, setSelectedPanel] = useState<string | null>(null);
  const [hoverText, setHoverText] = useState<string | null>(null);

  return (
    <div className="space-y-2">
      <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
        {BIOMARKER_PANELS.map((panel, pIdx) => {
          const w = 152;
          const h = 104;
          const padL = 26;
          const padR = 6;
          const padT = 10;
          const padB = 18;
          const plotW = w - padL - padR;
          const plotH = h - padT - padB;
          const yScale = (v: number) =>
            padT + (1 - (v - panel.yMin) / (panel.yMax - panel.yMin)) * plotH;

          const medianPath = panel.grades
            .map((g, gi) => {
              const x = padL + ((gi + 0.5) / panel.grades.length) * plotW;
              const y = yScale(g.median);
              return `${gi === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
            })
            .join(' ');

          const isSelected = selectedPanel === panel.id;

          return (
            <div
              key={panel.id}
              onClick={() => setSelectedPanel(isSelected ? null : panel.id)}
              className={`rounded border p-1.5 transition-colors cursor-pointer ${
                isSelected
                  ? 'border-blue-600 bg-blue-50/40'
                  : 'border-slate-200 bg-white hover:border-slate-300'
              }`}
            >
              <div className="text-center mb-0.5">
                <div className="text-[10px] font-semibold text-slate-900 leading-tight">
                  {panel.label}
                </div>
                <div
                  className={`text-[8.5px] font-mono leading-tight ${
                    panel.significant ? 'text-blue-700' : 'text-slate-500'
                  }`}
                >
                  {panel.statText}
                </div>
              </div>

              <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
                {panel.yTicks.map((tick) => {
                  const y = yScale(tick);
                  return (
                    <g key={tick}>
                      <line x1={padL} x2={w - padR} y1={y} y2={y} stroke="#f1f5f9" strokeWidth="0.7" />
                      <text x={padL - 3} y={y + 2.5} textAnchor="end" className="fill-slate-400 font-mono text-[7px]">
                        {tick >= 10 ? tick : fmt(tick, tick < 1 ? 2 : 1)}
                      </text>
                    </g>
                  );
                })}

                {panel.grades.map((g, gi) => {
                  const cx = padL + ((gi + 0.5) / panel.grades.length) * plotW;
                  const yMin = yScale(g.min);
                  const yQ1 = yScale(g.q1);
                  const yMed = yScale(g.median);
                  const yQ3 = yScale(g.q3);
                  const yMax = yScale(g.max);
                  const boxW = 12;

                  return (
                    <g
                      key={g.grade}
                      onMouseEnter={() =>
                        setHoverText(
                          `${panel.label} · Grado RD ${g.grade}: mediana ${fmt(g.median, g.median >= 10 ? 1 : 3)}`,
                        )
                      }
                      onMouseLeave={() => setHoverText(null)}
                    >
                      <line x1={cx} x2={cx} y1={yMax} y2={yMin} stroke="#64748b" strokeWidth="0.9" />
                      <rect
                        x={cx - boxW / 2}
                        y={yQ3}
                        width={boxW}
                        height={Math.max(yQ1 - yQ3, 2)}
                        fill={panel.significant ? '#2563eb' : '#64748b'}
                        fillOpacity={0.22}
                        stroke={panel.significant ? '#1d4ed8' : '#475569'}
                        strokeWidth="1"
                        rx="1"
                      />
                      <line
                        x1={cx - boxW / 2}
                        x2={cx + boxW / 2}
                        y1={yMed}
                        y2={yMed}
                        stroke="#0f172a"
                        strokeWidth="1.2"
                      />
                      <text x={cx} y={h - 4} textAnchor="middle" className="fill-slate-500 font-mono text-[7.5px]">
                        {g.grade}
                      </text>
                    </g>
                  );
                })}

                <motion.path
                  key={`${panel.id}-${replayKey}`}
                  d={medianPath}
                  fill="none"
                  stroke={panel.significant ? '#dc2626' : '#64748b'}
                  strokeWidth="1.4"
                  initial={{ pathLength: 0 }}
                  animate={{ pathLength: 1 }}
                  transition={{ duration: 0.85, delay: pIdx * 0.08, ease: 'easeOut' }}
                />
              </svg>
            </div>
          );
        })}
      </div>

      <div className="h-4 text-[10.5px] font-mono text-slate-600 text-center">
        {hoverText ?? 'Eje X: grado de RD (0 = sano → 4 = proliferativa). Línea roja: tendencia de medianas'}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Section 8: Permutation Importance Horizontal Bars                          */
/* -------------------------------------------------------------------------- */
export function PermutationImportanceChart({ replayKey = 0 }: { replayKey?: number }) {
  const [hovered, setHovered] = useState<string | null>(null);

  const w = 390;
  const rowH = 15.5;
  const padL = 104;
  const padR = 16;
  const padT = 18;
  const padB = 26;
  const h = padT + PERMUTATION_IMPORTANCE.length * rowH + padB;
  const plotW = w - padL - padR;
  const maxDrop = 0.085;
  const xScale = (v: number) => padL + (v / maxDrop) * plotW;

  return (
    <div className="space-y-1.5">
      <p className="text-[10.5px] font-semibold text-slate-800 text-center">
        Importancia por permutación · bosque aleatorio, RD referible
      </p>

      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto overflow-visible">
        {[0.0, 0.02, 0.04, 0.06, 0.08].map((tick) => {
          const x = xScale(tick);
          return (
            <g key={tick}>
              <line
                x1={x}
                x2={x}
                y1={padT}
                y2={h - padB}
                stroke={tick === 0 ? '#94a3b8' : '#e2e8f0'}
                strokeWidth="0.8"
              />
              <text
                x={x}
                y={h - padB + 11}
                textAnchor="middle"
                className="fill-slate-500 font-mono text-[8px]"
              >
                {fmt(tick, 2)}
              </text>
            </g>
          );
        })}

        {PERMUTATION_IMPORTANCE.map((item, idx) => {
          const y = padT + idx * rowH;
          const barY = y + 2.5;
          const barH = 10;
          const xEnd = xScale(item.drop);
          const barW = xEnd - padL;
          const xErrMin = xScale(Math.max(0, item.drop - item.sd));
          const xErrMax = xScale(Math.min(maxDrop, item.drop + item.sd));
          const cy = barY + barH / 2;

          return (
            <g
              key={item.name}
              className="cursor-pointer"
              onMouseEnter={() =>
                setHovered(`${item.name}: ΔAUC = −${fmt(item.drop, 3)} ± ${fmt(item.sd, 3)}`)
              }
              onMouseLeave={() => setHovered(null)}
            >
              <text
                x={padL - 6}
                y={cy + 3}
                textAnchor="end"
                className={`text-[8.5px] ${idx === 0 ? 'fill-slate-900 font-semibold' : 'fill-slate-600'}`}
              >
                {item.name}
              </text>

              <motion.rect
                key={`${item.name}-${replayKey}`}
                x={padL}
                y={barY}
                width={barW}
                height={barH}
                rx="1.5"
                fill={idx === 0 ? '#1d4ed8' : idx < 5 ? '#3b82f6' : '#93c5fd'}
                initial={{ scaleX: 0 }}
                animate={{ scaleX: 1 }}
                transition={{ duration: 0.5, delay: idx * 0.03, ease: [0.16, 1, 0.3, 1] }}
                style={{ transformOrigin: `${padL}px ${cy}px` }}
              />

              <line x1={xErrMin} x2={xErrMax} y1={cy} y2={cy} stroke="#0f172a" strokeWidth="1" />
            </g>
          );
        })}

        <text
          x={padL + plotW / 2}
          y={h - 3}
          textAnchor="middle"
          className="fill-slate-500 text-[8.5px]"
        >
          Caída del AUC al permutar el biomarcador (media de 5 particiones)
        </text>
      </svg>

      <div className="h-4 text-[10.5px] font-mono text-slate-600 text-center">
        {hovered ?? 'La dimensión fractal domina la capacidad predictiva del árbol vascular'}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Sección E4: ICC de biomarcadores frente a la máscara manual (datos reales) */
/* -------------------------------------------------------------------------- */
export function IccChart() {
  const [hovered, setHovered] = useState<string | null>(null);
  const w = 390;
  const rowH = 22;
  const padL = 108;
  const padR = 14;
  const padT = 20;
  const padB = 26;
  const h = padT + ICC_ROWS.length * rowH + padB;
  const plotW = w - padL - padR;
  const xMin = -0.1;
  const xScale = (v: number) => padL + ((Math.max(xMin, v) - xMin) / (1 - xMin)) * plotW;
  const x75 = xScale(0.75);

  return (
    <div className="space-y-1.5">
      <div className="flex items-center gap-3 text-[10.5px]">
        <span className="inline-flex items-center gap-1.5 text-slate-700 font-medium">
          <span className="w-2.5 h-2.5 rounded-xs bg-blue-600 inline-block" />U-Net (IC 95 %)
        </span>
        <span className="inline-flex items-center gap-1.5 text-slate-700 font-medium">
          <span className="w-2.5 h-2.5 rounded-xs bg-orange-500 inline-block" />Frangi
        </span>
        <span className="inline-flex items-center gap-1.5 text-slate-500">
          <span className="w-3 border-t-2 border-dashed border-emerald-600 inline-block" />umbral 0,75
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={xScale(t)} x2={xScale(t)} y1={padT - 6} y2={h - padB} stroke="#e2e8f0" strokeWidth="0.75" />
            <text x={xScale(t)} y={h - padB + 12} textAnchor="middle" fontSize="8.5" fill="#64748b">
              {fmt(t, 2)}
            </text>
          </g>
        ))}
        <line x1={x75} x2={x75} y1={padT - 8} y2={h - padB} stroke="#059669" strokeWidth="1.2" strokeDasharray="4 3" />
        {ICC_ROWS.map((r, i) => {
          const y = padT + i * rowH;
          const pasa = r.unet >= 0.75;
          return (
            <g
              key={r.name}
              onMouseEnter={() => setHovered(`${r.name}: ICC U-Net ${fmt(r.unet, 3)} [${fmt(r.unetLo, 3)}–${fmt(r.unetHi, 3)}] · Frangi ${fmt(r.frangi, 3)}`)}
              onMouseLeave={() => setHovered(null)}
              className="cursor-default"
            >
              <rect x={0} y={y - 2} width={w} height={rowH} fill={hovered?.startsWith(r.name) ? '#f1f5f9' : 'transparent'} />
              <text x={padL - 6} y={y + 11} textAnchor="end" fontSize="9" fill={pasa ? '#0B1A33' : '#64748b'} fontWeight={pasa ? 700 : 400}>
                {r.name}
              </text>
              <motion.rect
                x={xScale(xMin)}
                y={y + 1}
                height={8}
                rx={2}
                fill="#2563eb"
                initial={{ width: 0 }}
                animate={{ width: xScale(r.unet) - xScale(xMin) }}
                transition={{ duration: 0.6, delay: i * 0.04, ease: [0.16, 1, 0.3, 1] }}
              />
              <line x1={xScale(r.unetLo)} x2={xScale(r.unetHi)} y1={y + 5} y2={y + 5} stroke="#0B1A33" strokeWidth="1" />
              <motion.rect
                x={xScale(xMin)}
                y={y + 11}
                height={5}
                rx={2}
                fill="#f97316"
                initial={{ width: 0 }}
                animate={{ width: Math.max(0, xScale(r.frangi) - xScale(xMin)) }}
                transition={{ duration: 0.6, delay: 0.1 + i * 0.04, ease: [0.16, 1, 0.3, 1] }}
              />
            </g>
          );
        })}
      </svg>
      <div className="h-4 text-[10.5px] font-mono text-slate-600 text-center">
        {hovered ?? 'ICC(2,1) de acuerdo absoluto · pasa el criterio si ICC ≥ 0,75'}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Sección E8: AUC de RD referible por modelo (datos reales, IC 95 %)         */
/* -------------------------------------------------------------------------- */
export function ClassifierChart() {
  const w = 390;
  const rowH = 30;
  const padL = 128;
  const padR = 46;
  const padT = 8;
  const padB = 24;
  const h = padT + CLASSIFIER_AUC.length * rowH + padB;
  const plotW = w - padL - padR;
  const xMin = 0.5;
  const xScale = (v: number) => padL + ((v - xMin) / (1 - xMin)) * plotW;
  const colors = ['#2563eb', '#f97316', '#0f766e'];
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto">
      {[0.5, 0.6, 0.7, 0.8, 0.9, 1].map((t) => (
        <g key={t}>
          <line x1={xScale(t)} x2={xScale(t)} y1={padT} y2={h - padB} stroke="#e2e8f0" strokeWidth="0.75" />
          <text x={xScale(t)} y={h - padB + 12} textAnchor="middle" fontSize="8.5" fill="#64748b">
            {fmt(t, 1)}
          </text>
        </g>
      ))}
      <text x={padL} y={h - 2} fontSize="8.5" fill="#64748b">AUC RD referible (0,5 = azar)</text>
      {CLASSIFIER_AUC.map((m, i) => {
        const y = padT + i * rowH + 6;
        return (
          <g key={m.name}>
            <text x={padL - 6} y={y + 10} textAnchor="end" fontSize="9.5" fill="#0B1A33" fontWeight={600}>
              {m.name}
            </text>
            <motion.rect
              x={xScale(xMin)}
              y={y}
              height={14}
              rx={3}
              fill={colors[i]}
              initial={{ width: 0 }}
              animate={{ width: xScale(m.auc) - xScale(xMin) }}
              transition={{ duration: 0.7, delay: i * 0.1, ease: [0.16, 1, 0.3, 1] }}
            />
            <line x1={xScale(m.lo)} x2={xScale(m.hi)} y1={y + 7} y2={y + 7} stroke="#0B1A33" strokeWidth="1.2" />
            <text x={xScale(m.hi) + 4} y={y + 11} fontSize="9.5" fill="#0B1A33" fontWeight={700}>
              {fmt(m.auc, 2)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
