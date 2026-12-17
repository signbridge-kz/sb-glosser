"use client";

import { createContext, useCallback, useContext, useEffect, useState } from "react";

type ToastKind = "success" | "error" | "info";
type ToastState = { id: number; text: string; kind: ToastKind } | null;
type ToastApi = { show: (text: string, kind?: ToastKind) => void };

const ToastContext = createContext<ToastApi>({ show: () => undefined });

const BORDER: Record<ToastKind, string> = {
  success: "border-l-ok",
  error: "border-l-err",
  info: "border-l-accent",
};

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [toast, setToast] = useState<ToastState>(null);
  const show = useCallback((text: string, kind: ToastKind = "success") => {
    setToast({ id: Date.now() + Math.random(), text, kind });
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), toast.kind === "error" ? 6000 : 2500);
    return () => clearTimeout(t);
  }, [toast]);

  return (
    <ToastContext.Provider value={{ show }}>
      {children}
      {toast && (
        <div
          key={toast.id}
          role="status"
          aria-live="polite"
          className={`fixed right-4 bottom-4 z-[100] max-w-sm rounded-lg border border-line border-l-[3px] bg-panel px-3.5 py-2.5 text-[13px] whitespace-pre-line shadow-lg [animation:toast-slide_0.2s] ${BORDER[toast.kind]}`}
        >
          {toast.text}
        </div>
      )}
    </ToastContext.Provider>
  );
}

export const useToast = () => useContext(ToastContext);
