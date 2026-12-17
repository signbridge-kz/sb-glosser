"use client";

import { Trash2 } from "lucide-react";
import { useState } from "react";
import { GlossInput } from "@/components/GlossInput";
import { Button } from "@/components/ui/Button";
import type { Example, Morph } from "@/lib/api";

type Row = { token: string; label: string; neg: boolean; adam: boolean };

function toRows(ex: Example): Row[] {
  return ex.tokens.map((token, i) => ({
    token,
    label: ex.labels[i] ?? "O",
    neg: Boolean(ex.morph?.[i]?.neg),
    adam: Boolean(ex.morph?.[i]?.adam),
  }));
}

export function fromRows(rows: Row[]): Example {
  const morph: Morph[] = rows.map((r) =>
    r.neg || r.adam ? { ...(r.neg ? { neg: true } : {}), ...(r.adam ? { adam: true } : {}) } : null,
  );
  return {
    tokens: rows.map((r) => r.token.trim()),
    labels: rows.map((r) => r.label.trim() || "O"),
    morph: morph.some(Boolean) ? morph : null,
  };
}

/** Редактор одного примера: слово → глосс, отрицание, профессия. */
export function ExampleEditor({
  initial,
  saveLabel = "Сохранить",
  onSave,
  onCancel,
}: {
  initial: Example;
  saveLabel?: string;
  onSave: (ex: Example) => Promise<void> | void;
  onCancel: () => void;
}) {
  const [rows, setRows] = useState<Row[]>(() => toRows(initial));
  const [sentence, setSentence] = useState(initial.tokens.join(" "));
  const [busy, setBusy] = useState(false);

  // Предложение целиком: при правке слова пересобираются по пробелам, а
  // глоссы сохраняются у слов, которые остались на своих местах.
  function applySentence(text: string) {
    setSentence(text);
    const words = text.split(/\s+/).filter(Boolean);
    setRows((prev) =>
      words.map((token, i) => {
        const same = prev.find((r, j) => r.token === token && j === i) ?? prev.find((r) => r.token === token);
        return same ? { ...same, token } : { token, label: "O", neg: false, adam: false };
      }),
    );
  }

  const update = (i: number, patch: Partial<Row>) =>
    setRows((prev) => prev.map((r, j) => (j === i ? { ...r, ...patch } : r)));

  async function save() {
    setBusy(true);
    try {
      await onSave(fromRows(rows));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div>
      <label className="mb-1 block text-xs text-muted" htmlFor="example-sentence">
        Предложение (слова через пробел)
      </label>
      <input
        id="example-sentence"
        value={sentence}
        onChange={(e) => applySentence(e.target.value)}
        className="mb-3 w-full rounded-md border border-line bg-bg px-2.5 py-1.5 outline-none focus:border-accent"
      />
      <div className="max-h-[50vh] overflow-y-auto rounded-md border border-line">
        <table className="w-full text-sm">
          <thead className="sticky top-0 bg-panel-2 text-left text-xs text-muted">
            <tr>
              <th className="px-2 py-1.5 font-normal">Слово</th>
              <th className="px-2 py-1.5 font-normal">Глосс</th>
              <th className="px-2 py-1.5 font-normal" title="Отрицание: к глоссу допишется «емес»">
                емес
              </th>
              <th className="px-2 py-1.5 font-normal" title="Профессия: допишется «АДАМ»">
                АДАМ
              </th>
              <th />
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} className="border-t border-line">
                <td className="px-2 py-1">{r.token}</td>
                <td className="px-2 py-1">
                  <GlossInput
                    value={r.label}
                    onChange={(label) => update(i, { label })}
                    ariaLabel={`Глосс слова «${r.token}»`}
                    className="w-full min-w-40"
                  />
                </td>
                <td className="px-2 py-1 text-center">
                  <input
                    type="checkbox"
                    checked={r.neg}
                    aria-label={`Отрицание у «${r.token}»`}
                    onChange={(e) => update(i, { neg: e.target.checked })}
                  />
                </td>
                <td className="px-2 py-1 text-center">
                  <input
                    type="checkbox"
                    checked={r.adam}
                    aria-label={`Профессия у «${r.token}»`}
                    onChange={(e) => update(i, { adam: e.target.checked })}
                  />
                </td>
                <td className="px-1 py-1 text-right">
                  <button
                    type="button"
                    title="Убрать слово"
                    aria-label={`Убрать слово «${r.token}»`}
                    className="cursor-pointer rounded p-1 text-muted hover:text-err"
                    onClick={() => {
                      const next = rows.filter((_, j) => j !== i);
                      setRows(next);
                      setSentence(next.map((x) => x.token).join(" "));
                    }}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-muted">
        «O» — у слова нет жеста (пойдёт дактилем). «служебный_иф» — имя, «служебный_страна_город» —
        топоним: пишутся как есть. «УДАЛИТЬ» — слово без жеста выпадает. Несколько жестов — через
        пробел.
      </p>
      <div className="mt-4 flex justify-end gap-2">
        <Button variant="ghost" small onClick={onCancel}>
          Отмена
        </Button>
        <Button variant="primary" small onClick={save} disabled={busy || rows.length === 0}>
          {saveLabel}
        </Button>
      </div>
    </div>
  );
}
