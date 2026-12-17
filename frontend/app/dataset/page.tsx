"use client";

import { Pencil, Plus, Trash2, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { ExampleEditor } from "@/components/ExampleEditor";
import { GlossInput } from "@/components/GlossInput";
import { useToast } from "@/components/Toast";
import { Button } from "@/components/ui/Button";
import { useConfirm } from "@/components/ui/ConfirmProvider";
import { Modal } from "@/components/ui/Modal";
import { Page, PageHeader } from "@/components/ui/PageHeader";
import { Panel } from "@/components/ui/Panel";
import { api, labelKind, type DatasetRow, type DatasetStats, type Example } from "@/lib/api";

const PAGE = 50;
const EMPTY: Example = { tokens: [], labels: [], morph: null };

function Stat({ label, value }: { label: string; value: number | undefined }) {
  return (
    <div className="rounded-md border border-line bg-panel-2 px-3 py-2">
      <div className="text-xl font-semibold tabular-nums">{value?.toLocaleString("ru") ?? "—"}</div>
      <div className="text-xs text-muted">{label}</div>
    </div>
  );
}

function labelTone(label: string) {
  const kind = labelKind(label);
  if (kind === "o") return "text-o";
  if (kind === "category") return "italic text-muted";
  if (kind === "drop") return "text-o line-through";
  return "text-accent hover:underline";
}

function ExampleRow({
  row,
  onGloss,
  onEdit,
  onDelete,
}: {
  row: DatasetRow;
  onGloss: (gloss: string) => void;
  onEdit: () => void;
  onDelete: () => void;
}) {
  return (
    <li className="flex items-start gap-3 border-t border-line py-2.5 first:border-t-0">
      <span className="w-12 shrink-0 pt-0.5 text-right text-xs text-muted tabular-nums">#{row.index + 1}</span>
      <div className="flex min-w-0 flex-1 flex-wrap gap-x-3 gap-y-1.5">
        {row.tokens.map((token, i) => {
          const label = row.labels[i];
          const m = row.morph?.[i];
          return (
            <div key={i} className="flex flex-col leading-tight">
              <span>{token}</span>
              <button
                type="button"
                onClick={() => onGloss(label)}
                title="Показать все примеры с этим глоссом"
                className={`cursor-pointer text-left font-mono text-[11.5px] ${labelTone(label)}`}
              >
                {label}
                {m?.neg && <span className="ml-1 text-warn">+емес</span>}
                {m?.adam && <span className="ml-1 text-warn">+АДАМ</span>}
              </button>
            </div>
          );
        })}
      </div>
      <div className="flex shrink-0 gap-1">
        <button
          type="button"
          onClick={onEdit}
          title="Править"
          aria-label={`Править пример ${row.index + 1}`}
          className="cursor-pointer rounded p-1.5 text-muted hover:bg-panel-2 hover:text-accent"
        >
          <Pencil className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={onDelete}
          title="Удалить"
          aria-label={`Удалить пример ${row.index + 1}`}
          className="cursor-pointer rounded p-1.5 text-muted hover:bg-panel-2 hover:text-err"
        >
          <Trash2 className="h-4 w-4" />
        </button>
      </div>
    </li>
  );
}

export default function DatasetPage() {
  const { show } = useToast();
  const confirm = useConfirm();
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [query, setQuery] = useState("");
  const [gloss, setGloss] = useState("");
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<{ total: number; items: DatasetRow[] } | null>(null);
  const [editing, setEditing] = useState<{ index: number | null; example: Example } | null>(null);
  const [version, setVersion] = useState(0);

  const refresh = useCallback(() => setVersion((v) => v + 1), []);

  useEffect(() => {
    api.stats().then(setStats).catch((e) => show(e.message, "error"));
  }, [version, show]);

  useEffect(() => {
    const t = setTimeout(() => {
      api
        .search({ q: query, gloss, offset, limit: PAGE })
        .then(setData)
        .catch((e) => show(e.message, "error"));
    }, 200);
    return () => clearTimeout(t);
  }, [query, gloss, offset, version, show]);

  async function save(ex: Example) {
    if (!editing) return;
    try {
      if (editing.index === null) {
        const res = await api.add(ex);
        show(res.duplicate ? "Такой пример уже есть" : "Пример добавлен", res.duplicate ? "info" : "success");
      } else {
        await api.update(editing.index, ex);
        show("Сохранено");
      }
      setEditing(null);
      refresh();
    } catch (e) {
      show((e as Error).message, "error");
    }
  }

  async function remove(row: DatasetRow) {
    const ok = await confirm({
      title: `Удалить пример #${row.index + 1}?`,
      message: row.tokens.join(" "),
      confirmLabel: "Удалить",
      danger: true,
    });
    if (!ok) return;
    try {
      await api.remove(row.index);
      show("Пример удалён");
      refresh();
    } catch (e) {
      show((e as Error).message, "error");
    }
  }

  const total = data?.total ?? 0;
  return (
    <Page>
      <PageHeader
        title="Датасет"
        description="Примеры разметки, на которых учится модель: каждое слово предложения и его глосс. После правок переобучите модель на странице «Модель»."
        actions={
          <Button variant="primary" onClick={() => setEditing({ index: null, example: EMPTY })}>
            <Plus className="h-4 w-4" />
            Добавить пример
          </Button>
        }
      />

      <div className="mb-4 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
        <Stat label="примеров" value={stats?.examples} />
        <Stat label="слов" value={stats?.words} />
        <Stat label="разных глоссов" value={stats?.glosses} />
        <Stat label="слов без жеста (O)" value={stats?.o_words} />
        <Stat label="с отрицанием" value={stats?.neg_words} />
        <Stat label="профессий" value={stats?.adam_words} />
      </div>

      <Panel>
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <input
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setOffset(0);
            }}
            placeholder="Поиск по словам и глоссам"
            aria-label="Поиск по словам и глоссам"
            className="min-w-56 flex-1 rounded-md border border-line bg-bg px-2.5 py-1.5 outline-none focus:border-accent"
          />
          <GlossInput
            value={gloss}
            onChange={(g) => {
              setGloss(g);
              setOffset(0);
            }}
            ariaLabel="Точный глосс"
            placeholder="Глосс, напр. МЕКТЕП"
            className="w-52 py-1.5"
          />
          {(query || gloss) && (
            <Button
              variant="ghost"
              small
              onClick={() => {
                setQuery("");
                setGloss("");
                setOffset(0);
              }}
            >
              <X className="h-3.5 w-3.5" />
              Сбросить
            </Button>
          )}
        </div>
        <div className="mb-1 text-xs text-muted">
          {data ? `Найдено: ${total.toLocaleString("ru")}${gloss ? ` · глосс ${gloss.toUpperCase()}` : ""}` : "Загрузка…"}
        </div>
        <ul>
          {data?.items.map((row) => (
            <ExampleRow
              key={row.index}
              row={row}
              onGloss={(g) => {
                setGloss(g);
                setQuery("");
                setOffset(0);
              }}
              onEdit={() => setEditing({ index: row.index, example: row })}
              onDelete={() => remove(row)}
            />
          ))}
        </ul>
        {total > PAGE && (
          <div className="mt-3 flex items-center justify-center gap-3 text-sm">
            <Button small variant="ghost" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
              ← Назад
            </Button>
            <span className="text-muted tabular-nums">
              {offset + 1}–{Math.min(offset + PAGE, total)} из {total.toLocaleString("ru")}
            </span>
            <Button small variant="ghost" disabled={offset + PAGE >= total} onClick={() => setOffset(offset + PAGE)}>
              Вперёд →
            </Button>
          </div>
        )}
      </Panel>

      <Modal
        open={editing !== null}
        onClose={() => setEditing(null)}
        title={editing?.index === null ? "Новый пример" : `Пример #${(editing?.index ?? 0) + 1}`}
        wide
      >
        {editing && (
          <ExampleEditor
            key={editing.index ?? "new"}
            initial={editing.example}
            saveLabel={editing.index === null ? "Добавить" : "Сохранить"}
            onSave={save}
            onCancel={() => setEditing(null)}
          />
        )}
      </Modal>
    </Page>
  );
}
