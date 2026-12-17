"use client";

import { Copy, Plus } from "lucide-react";
import Link from "next/link";
import { useState } from "react";
import { ExampleEditor } from "@/components/ExampleEditor";
import { GlossInput } from "@/components/GlossInput";
import { useToast } from "@/components/Toast";
import { Button } from "@/components/ui/Button";
import { Modal } from "@/components/ui/Modal";
import { Page, PageHeader } from "@/components/ui/PageHeader";
import { Panel } from "@/components/ui/Panel";
import { ApiError, api, labelKind, type Example, type GlossedSentence, type Token } from "@/lib/api";

const SAMPLE = "Менің атым Әділ. Мен мектепке бармаймын.\nСен ертең 315 бала келетінін білесің бе? Ол танымал ақын.";

type Result = GlossedSentence & { question: boolean };

function toExample(tokens: Token[]): Example {
  const usable = tokens.filter((t) => t.word.trim());
  return {
    tokens: usable.map((t) => t.word),
    labels: usable.map((t) =>
      t.kind === "number" ? "служебный_число" : t.kind === "foreign" ? "O" : t.gloss || "O",
    ),
    morph: usable.map((t) =>
      t.kind === "word" && (t.neg || t.adam)
        ? { ...(t.neg ? { neg: true } : {}), ...(t.adam ? { adam: true } : {}) }
        : null,
    ),
  };
}

function chipTone(t: Token): string {
  if (t.kind !== "word") return "text-muted";
  const kind = labelKind(t.gloss);
  if (kind === "o") return "text-o";
  if (kind === "category") return "italic text-muted";
  if (kind === "drop") return "text-o line-through";
  return "text-accent";
}

function TokenChip({
  token,
  active,
  onClick,
}: {
  token: Token;
  active: boolean;
  onClick: () => void;
}) {
  const unsure = token.kind === "word" && token.score !== undefined && token.score < 0.5;
  const tags = [token.neg && "емес", token.adam && "АДАМ"].filter(Boolean).join(" ");
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={token.kind !== "word"}
      title={
        token.kind === "number"
          ? "Число: жесты по разрядам"
          : token.kind === "foreign"
            ? "Латиница: как есть"
            : `Уверенность ${Math.round((token.score ?? 1) * 100)}% — нажмите, чтобы исправить`
      }
      className={`flex min-w-12 cursor-pointer flex-col items-center rounded-md border px-2 py-1 text-center transition disabled:cursor-default ${
        active
          ? "border-accent bg-accent/10"
          : unsure
            ? "border-warn/60 border-dashed hover:border-accent"
            : "border-line hover:border-accent"
      }`}
    >
      <span className="text-[13px]">{token.word}</span>
      <span className={`font-mono text-[11.5px] ${chipTone(token)}`}>
        {token.kind === "word" ? token.gloss : token.word}
        {tags && <span className="ml-1 text-warn">+{tags}</span>}
      </span>
    </button>
  );
}

function SentenceCard({
  result,
  onChange,
  onAdd,
}: {
  result: Result;
  onChange: (r: Result) => void;
  onAdd: (tokens: Token[]) => void;
}) {
  const { show } = useToast();
  const [editing, setEditing] = useState<number | null>(null);
  const [draft, setDraft] = useState<Token | null>(null);

  function open(i: number) {
    if (editing === i) {
      setEditing(null);
      return;
    }
    setEditing(i);
    setDraft({ ...result.tokens[i] });
  }

  async function apply() {
    if (editing === null || !draft) return;
    const tokens = result.tokens.map((t, j) =>
      j === editing ? { ...draft, gloss: draft.gloss.trim() || "O", score: 1 } : t,
    );
    try {
      const composed = await api.compose(tokens, result.question);
      onChange({ ...result, tokens, ...composed });
      setEditing(null);
    } catch (e) {
      show((e as Error).message, "error");
    }
  }

  return (
    <Panel>
      <p className="mb-1 text-muted">{result.text}</p>
      <div className="mb-3 flex items-start gap-2">
        <p className="flex-1 font-mono text-[15px] font-medium break-words">{result.gloss || "—"}</p>
        <Button
          variant="ghost"
          small
          title="Скопировать строку глоссов"
          onClick={() => {
            navigator.clipboard?.writeText(result.gloss).then(
              () => show("Скопировано"),
              () => show("Не удалось скопировать", "error"),
            );
          }}
        >
          <Copy className="h-3.5 w-3.5" />
        </Button>
        <Button small onClick={() => onAdd(result.tokens)} title="Сохранить разметку как пример датасета">
          <Plus className="h-3.5 w-3.5" />В датасет
        </Button>
      </div>
      <div className="flex flex-wrap gap-1.5">
        {result.tokens.map((t, i) => (
          <TokenChip key={i} token={t} active={editing === i} onClick={() => open(i)} />
        ))}
      </div>
      {editing !== null && draft && (
        <div className="mt-3 flex flex-wrap items-center gap-3 rounded-md border border-line bg-panel-2 p-3">
          <span className="text-sm">
            «{draft.word}» →
          </span>
          <GlossInput
            value={draft.gloss}
            autoFocus
            onChange={(gloss) => setDraft({ ...draft, gloss })}
            onEnter={apply}
            ariaLabel={`Глосс слова «${draft.word}»`}
            className="w-56"
          />
          <label className="flex items-center gap-1.5 text-sm">
            <input
              type="checkbox"
              checked={Boolean(draft.neg)}
              onChange={(e) => setDraft({ ...draft, neg: e.target.checked })}
            />
            отрицание (емес)
          </label>
          <label className="flex items-center gap-1.5 text-sm">
            <input
              type="checkbox"
              checked={Boolean(draft.adam)}
              onChange={(e) => setDraft({ ...draft, adam: e.target.checked })}
            />
            профессия (АДАМ)
          </label>
          <div className="ml-auto flex gap-2">
            <Button variant="ghost" small onClick={() => setEditing(null)}>
              Отмена
            </Button>
            <Button variant="primary" small onClick={apply}>
              Применить
            </Button>
          </div>
        </div>
      )}
    </Panel>
  );
}

export default function GlossPage() {
  const { show } = useToast();
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [results, setResults] = useState<Result[] | null>(null);
  const [noModel, setNoModel] = useState<string | null>(null);
  const [adding, setAdding] = useState<Example | null>(null);

  async function run() {
    if (!text.trim() || busy) return;
    setBusy(true);
    setNoModel(null);
    try {
      const { sentences } = await api.gloss(text);
      setResults(sentences.map((s) => ({ ...s, question: s.alignment.at(-1)?.gloss === "?" })));
    } catch (e) {
      if (e instanceof ApiError && e.status === 409) setNoModel(e.message);
      else show((e as Error).message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function saveExample(ex: Example) {
    try {
      const res = await api.add(ex);
      show(res.duplicate ? "Такой пример уже есть в датасете" : `Добавлено, примеров: ${res.total}`, res.duplicate ? "info" : "success");
      setAdding(null);
    } catch (e) {
      show((e as Error).message, "error");
    }
  }

  return (
    <Page>
      <PageHeader
        title="Глоссирование"
        description="Казахский текст превращается в строку жестовых глоссов. Нажмите на слово, чтобы исправить глосс, и сохраните исправленное предложение в датасет."
      />
      <Panel>
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run();
          }}
          rows={5}
          placeholder="Мәтінді осында жазыңыз…"
          aria-label="Текст на казахском"
          className="w-full resize-y rounded-md border border-line bg-bg px-3 py-2 text-[15px] outline-none focus:border-accent"
        />
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <Button variant="primary" onClick={run} disabled={busy || !text.trim()}>
            {busy ? "Глоссирую…" : "Глоссировать"}
          </Button>
          <Button variant="ghost" onClick={() => setText(SAMPLE)}>
            Пример
          </Button>
          <span className="ml-auto text-xs text-muted">Ctrl+Enter — глоссировать</span>
        </div>
      </Panel>

      {noModel && (
        <Panel className="border-warn/50">
          <p className="mb-2">{noModel}</p>
          <Link href="/model" className="text-accent hover:underline">
            Перейти к обучению →
          </Link>
        </Panel>
      )}

      {results?.length === 0 && <p className="text-muted">В тексте нет слов.</p>}
      {results?.map((r, i) => (
        <SentenceCard
          key={`${i}-${r.text}`}
          result={r}
          onChange={(next) => setResults((prev) => prev && prev.map((x, j) => (j === i ? next : x)))}
          onAdd={(tokens) => setAdding(toExample(tokens))}
        />
      ))}

      <Modal open={adding !== null} onClose={() => setAdding(null)} title="Новый пример датасета" wide>
        {adding && (
          <ExampleEditor
            initial={adding}
            saveLabel="Добавить в датасет"
            onSave={saveExample}
            onCancel={() => setAdding(null)}
          />
        )}
      </Modal>
    </Page>
  );
}
