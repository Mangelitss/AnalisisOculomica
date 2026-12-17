import { useEffect } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { ChevronLeft, ChevronRight, RotateCcw, X } from 'lucide-react';
import { POSTER_SECTIONS } from '../data/posterData';

interface PresentationOverlayProps {
  activeSectionIndex: number | null;
  onClose: () => void;
  onSelectIndex: (index: number) => void;
  onReplay: () => void;
  renderSectionBody: (sectionNumber: number, isExpanded: boolean) => React.ReactNode;
}

export function PresentationOverlay({
  activeSectionIndex,
  onClose,
  onSelectIndex,
  onReplay,
  renderSectionBody,
}: PresentationOverlayProps) {
  const isOpen = activeSectionIndex !== null;

  useEffect(() => {
    if (!isOpen || activeSectionIndex === null) return;

    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onClose();
      } else if (e.key === 'ArrowRight' || e.key === ' ') {
        e.preventDefault();
        onSelectIndex((activeSectionIndex + 1) % POSTER_SECTIONS.length);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        onSelectIndex((activeSectionIndex - 1 + POSTER_SECTIONS.length) % POSTER_SECTIONS.length);
      } else if (e.key.toLowerCase() === 'r') {
        onReplay();
      }
    };

    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [isOpen, activeSectionIndex, onClose, onSelectIndex, onReplay]);

  if (!isOpen || activeSectionIndex === null) return null;

  const current = POSTER_SECTIONS[activeSectionIndex];

  return (
    <AnimatePresence>
      <motion.div
        key="presentation-backdrop"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        exit={{ opacity: 0 }}
        transition={{ duration: 0.2 }}
        className="fixed inset-0 z-50 bg-slate-950/75 backdrop-blur-xs flex flex-col items-center justify-center p-4 sm:p-6"
        onClick={onClose}
      >
        <motion.div
          key={`slide-${current.number}`}
          initial={{ opacity: 0, y: 18, scale: 0.98 }}
          animate={{ opacity: 1, y: 0, scale: 1 }}
          exit={{ opacity: 0, y: -12, scale: 0.98 }}
          transition={{ duration: 0.28, ease: [0.16, 1, 0.3, 1] }}
          onClick={(e) => e.stopPropagation()}
          className="w-full max-w-4xl max-h-[90vh] flex flex-col rounded-xl border border-slate-200 bg-white shadow-2xl overflow-hidden"
        >
          {/* Slide Top Bar */}
          <div className="flex items-center justify-between gap-4 px-5 py-3.5 bg-[#0B1A33] text-white border-b border-slate-800">
            <div className="flex items-center gap-3 min-w-0">
              <span className="font-mono text-xs text-sky-300 tabular-nums shrink-0">
                0{current.number} / 09
              </span>
              <h2 className="text-base sm:text-lg font-bold tracking-tight truncate">
                {current.number}. {current.title}
              </h2>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={onReplay}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium rounded border border-slate-700 bg-slate-900/70 text-slate-200 hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                title="Repetir animaciones (R)"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Repetir</span>
              </button>
              <button
                type="button"
                onClick={onClose}
                aria-label="Salir del modo presentación"
                className="p-1.5 rounded border border-slate-700 bg-slate-900/70 text-slate-200 hover:bg-slate-800 transition-colors cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>

          {/* Slide Body */}
          <div className="flex-1 overflow-y-auto p-5 sm:p-7 bg-white">
            {renderSectionBody(current.number, true)}
          </div>

          {/* Slide Footer Navigation */}
          <div className="flex items-center justify-between gap-3 px-5 py-3 bg-slate-50 border-t border-slate-200">
            <button
              type="button"
              onClick={() =>
                onSelectIndex((activeSectionIndex - 1 + POSTER_SECTIONS.length) % POSTER_SECTIONS.length)
              }
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 bg-white text-slate-700 hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <ChevronLeft className="w-4 h-4" />
              Anterior
            </button>

            <div className="hidden md:flex items-center gap-1.5">
              {POSTER_SECTIONS.map((sec, idx) => (
                <button
                  key={sec.id}
                  type="button"
                  onClick={() => onSelectIndex(idx)}
                  aria-label={`Ir a sección ${sec.number}: ${sec.title}`}
                  className={`h-2 rounded-full transition-all cursor-pointer ${
                    idx === activeSectionIndex
                      ? 'w-6 bg-blue-700'
                      : 'w-2 bg-slate-300 hover:bg-slate-400'
                  }`}
                />
              ))}
            </div>

            <button
              type="button"
              onClick={() => onSelectIndex((activeSectionIndex + 1) % POSTER_SECTIONS.length)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md bg-blue-700 text-white hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Siguiente
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        </motion.div>
      </motion.div>
    </AnimatePresence>
  );
}
