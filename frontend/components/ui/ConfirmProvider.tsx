"use client";

import { createContext, useCallback, useContext, useRef, useState } from "react";
import { Button } from "@/components/ui/Button";
import { Modal } from "@/components/ui/Modal";

// Подтверждение разрушающих действий вместо window.confirm:
//   if (!(await confirm({ title, message, danger: true }))) return;

export type ConfirmOptions = {
  title: string;
  message?: string;
  confirmLabel?: string;
  danger?: boolean;
};

type ConfirmApi = (opts: ConfirmOptions) => Promise<boolean>;

const ConfirmContext = createContext<ConfirmApi>(async () => false);

export function ConfirmProvider({ children }: { children: React.ReactNode }) {
  const [opts, setOpts] = useState<ConfirmOptions | null>(null);
  const resolver = useRef<((ok: boolean) => void) | null>(null);

  const confirm = useCallback<ConfirmApi>((options) => {
    setOpts(options);
    return new Promise<boolean>((resolve) => {
      resolver.current = resolve;
    });
  }, []);

  const settle = useCallback((ok: boolean) => {
    resolver.current?.(ok);
    resolver.current = null;
    setOpts(null);
  }, []);

  return (
    <ConfirmContext.Provider value={confirm}>
      {children}
      <Modal open={opts !== null} onClose={() => settle(false)} title={opts?.title ?? ""}>
        {opts?.message && <p className="mb-4 text-[13px] text-muted">{opts.message}</p>}
        <div className="flex justify-end gap-2">
          <Button variant="ghost" small onClick={() => settle(false)}>
            Отмена
          </Button>
          <Button variant={opts?.danger ? "danger" : "primary"} small onClick={() => settle(true)}>
            {opts?.confirmLabel ?? "Подтвердить"}
          </Button>
        </div>
      </Modal>
    </ConfirmContext.Provider>
  );
}

export const useConfirm = () => useContext(ConfirmContext);
