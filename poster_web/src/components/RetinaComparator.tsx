import { useState } from 'react';
import { motion } from 'framer-motion';

export function RetinaComparator() {
  const [imgError, setImgError] = useState(false);

  return (
    <div className="space-y-2">
      <motion.div
        initial={{ opacity: 0, scale: 0.98 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
        className="rounded-md border border-slate-200 bg-white p-2 overflow-hidden"
      >
        {!imgError ? (
          <motion.img
            src="/assets/aistudio/image_74b82ad2.png"
            alt="Comparación arteria y vena en LES-AV-17: retinografía original, segmentación manual y predicción con regularización por grafo (acc A/V 0.928)"
            referrerPolicy="no-referrer"
            onError={() => setImgError(true)}
            whileHover={{ scale: 1.015 }}
            transition={{ duration: 0.25, ease: [0.16, 1, 0.3, 1] }}
            className="w-full h-auto rounded-xs object-contain block"
          />
        ) : (
          <div className="w-full py-8 text-center text-xs text-slate-500 bg-slate-50 rounded">
            LES-AV-17 · Segmentación manual y predicción A/V (0,928)
          </div>
        )}
      </motion.div>

      <div className="flex items-center justify-between gap-2 text-[10.5px] text-slate-600 px-0.5">
        <span className="truncate">
          Ejemplo real LES-AV-17: fondo original, anotación manual y predicción A/V.
        </span>
        <div className="flex items-center gap-2 shrink-0 font-mono text-[10px]">
          <span className="inline-flex items-center gap-1 text-red-600">
            <span className="w-2 h-2 rounded-xs bg-red-600 inline-block" />
            Art
          </span>
          <span className="inline-flex items-center gap-1 text-blue-600">
            <span className="w-2 h-2 rounded-xs bg-blue-600 inline-block" />
            Vena
          </span>
        </div>
      </div>
    </div>
  );
}

export function KnudtsonZoneBPreview() {
  const [imgError, setImgError] = useState(false);

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.98 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
      className="rounded-md border border-slate-200 bg-slate-50/80 p-2.5 flex flex-col sm:flex-row items-center gap-3"
    >
      <div className="w-full sm:w-44 shrink-0 rounded overflow-hidden bg-black">
        {!imgError ? (
          <motion.img
            src="/assets/aistudio/disco_optico_unet.png"
            alt="Detección U-Net de disco óptico y zona B de Knudtson (18274_left)"
            referrerPolicy="no-referrer"
            onError={() => setImgError(true)}
            whileHover={{ scale: 1.03 }}
            transition={{ duration: 0.25, ease: [0.16, 1, 0.3, 1] }}
            className="w-full h-auto object-cover block"
          />
        ) : (
          <div className="w-full aspect-[4/3] flex items-center justify-center text-[11px] text-slate-300">
            18274_left · U-Net
          </div>
        )}
      </div>

      <div className="flex-1 min-w-0 space-y-1.5">
        <div className="text-[11px] font-semibold text-slate-900">
          Predicción U-Net · Zona B de Knudtson (18274_left)
        </div>
        <p className="text-[11px] text-slate-600 leading-snug">
          Contorno del disco óptico (verde), centro estimado (+) y corona estandarizada de 1–1,5 diámetros de disco (amarillo) para medir CRAE, CRVE y AVR.
        </p>
      </div>
    </motion.div>
  );
}
