"use client";

import { useEffect, useId, useState } from "react";
import { api } from "@/lib/api";

// Поле глосса с подсказками из датасета (самые частые глоссы с таким началом).
export function GlossInput({
  value,
  onChange,
  className = "",
  autoFocus,
  onEnter,
  ariaLabel,
  placeholder,
}: {
  value: string;
  onChange: (value: string) => void;
  className?: string;
  autoFocus?: boolean;
  onEnter?: () => void;
  ariaLabel?: string;
  placeholder?: string;
}) {
  const listId = useId();
  const [options, setOptions] = useState<{ gloss: string; count: number }[]>([]);
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    if (!focused) return;
    const t = setTimeout(() => {
      api
        .glosses(value.trim(), 20)
        .then(setOptions)
        .catch(() => setOptions([]));
    }, 150);
    return () => clearTimeout(t);
  }, [value, focused]);

  return (
    <>
      <input
        value={value}
        autoFocus={autoFocus}
        aria-label={ariaLabel ?? "Глосс"}
        placeholder={placeholder}
        list={listId}
        spellCheck={false}
        onFocus={() => setFocused(true)}
        onBlur={() => setFocused(false)}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && onEnter) {
            e.preventDefault();
            onEnter();
          }
        }}
        className={`rounded-md border border-line bg-bg px-2 py-1 font-mono text-[13px] outline-none focus:border-accent ${className}`}
      />
      <datalist id={listId}>
        {options.map((o) => (
          <option key={o.gloss} value={o.gloss}>
            {`${o.count} прим.`}
          </option>
        ))}
      </datalist>
    </>
  );
}
