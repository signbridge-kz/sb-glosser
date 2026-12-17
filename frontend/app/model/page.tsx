"use client";

import { Play, Square } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { useToast } from "@/components/Toast";
import { Button } from "@/components/ui/Button";
import { useConfirm } from "@/components/ui/ConfirmProvider";
import { Page, PageHeader } from "@/components/ui/PageHeader";
import { Panel } from "@/components/ui/Panel";
import { api, percent, type ModelInfo, type TrainStatus } from "@/lib/api";

const PHASES: Record<string, string> = {
  start: "Запуск",
  prepare: "Подготовка данных",
  search: "Подбор числа эпох (15% примеров отложено для проверки)",
  final: "Финальное обучение на всех примерах",
  save: "Сохранение весов",
  done: "Готово",
  stopped: "Остановлено",
  failed: "Ошибка",
};

function duration(seconds: number) {
  const s = Math.max(0, Math.round(seconds));
  const m = Math.floor(s / 60);
  return m ? `${m} мин ${s % 60} с` : `${s} с`;
}

function Metric({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-md border border-line bg-panel-2 px-3 py-2" title={hint}>
      <div className="text-xl font-semibold tabular-nums">{value}</div>
      <div className="text-xs text-muted">{label}</div>
    </div>
  );
}

function ModelPanel({ info }: { info: ModelInfo | null }) {
  if (!info) return <Panel title="Текущая модель">Загрузка…</Panel>;
  if (!info.trained) {
    return (
      <Panel title="Текущая модель">
        <p>
          Модель ещё не обучена. Нажмите «Обучить» ниже или скачайте готовые веса командой{" "}
          <code className="rounded bg-panel-2 px-1.5 py-0.5 font-mono text-[13px]">make model</code>.
        </p>
      </Panel>
    );
  }
  const m = info.metrics;
  const h = m?.holdout;
  return (
    <Panel title="Текущая модель">
      {info.dataset_changed && (
        <p className="mb-3 rounded-md border border-warn/50 bg-warn/10 px-3 py-2 text-sm">
          Датасет изменился после обучения — переобучите модель, чтобы правки вошли в разбор.
        </p>
      )}
      <div className="mb-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Metric
          label="точность глоссов"
          value={percent(h?.acc_glosses)}
          hint="Доля слов с жестом, которым модель дала верный глосс, на отложенных примерах"
        />
        <Metric label="точность по всем словам" value={percent(h?.acc)} hint="Включая слова без жеста (O)" />
        <Metric label="отрицание, F1" value={percent(h?.neg_f1)} />
        <Metric label="профессии, F1" value={percent(h?.adam_f1)} />
      </div>
      {m && (
        <dl className="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1 text-sm">
          <dt className="text-muted">Обучена</dt>
          <dd>{new Date(m.trained_at).toLocaleString("ru")}, за {duration(m.duration_s)}</dd>
          <dt className="text-muted">Данные</dt>
          <dd>
            {m.examples.toLocaleString("ru")} примеров, {m.glosses.toLocaleString("ru")} глоссов, эпох {m.epochs}
          </dd>
          <dt className="text-muted">Проверка</dt>
          <dd>на {m.holdout_examples} отложенных примерах</dd>
          <dt className="text-muted">Основа</dt>
          <dd>
            {m.base_model}, {m.device}
          </dd>
        </dl>
      )}
    </Panel>
  );
}

function TrainPanel({ onFinished }: { onFinished: () => void }) {
  const { show } = useToast();
  const confirm = useConfirm();
  const [status, setStatus] = useState<TrainStatus | null>(null);
  const [epochs, setEpochs] = useState(12);
  const [now, setNow] = useState(() => Date.now() / 1000);
  const wasRunning = useRef(false);

  const poll = useCallback(() => {
    api
      .trainStatus()
      .then((s) => {
        setStatus(s);
        if (wasRunning.current && !s.running) {
          onFinished();
          if (s.phase === "done") show("Модель обучена");
          else if (s.phase === "failed") show("Обучение завершилось ошибкой", "error");
        }
        wasRunning.current = s.running;
      })
      .catch(() => undefined);
  }, [onFinished, show]);

  useEffect(() => {
    poll();
    const t = setInterval(() => {
      setNow(Date.now() / 1000);
      poll();
    }, 1500);
    return () => clearInterval(t);
  }, [poll]);

  async function start() {
    try {
      setStatus(await api.train(epochs));
      wasRunning.current = true;
    } catch (e) {
      show((e as Error).message, "error");
    }
  }

  async function stop() {
    const ok = await confirm({
      title: "Остановить обучение?",
      message: "Текущая модель останется прежней.",
      confirmLabel: "Остановить",
      danger: true,
    });
    if (!ok) return;
    try {
      setStatus(await api.stopTrain());
    } catch (e) {
      show((e as Error).message, "error");
    }
  }

  const running = Boolean(status?.running);
  const stepShare = status?.steps ? (status.step ?? 0) / status.steps : 0;
  const epochShare = status?.epochs ? ((status.epoch ?? 1) - 1 + stepShare) / status.epochs : 0;
  return (
    <Panel
      title="Обучение"
      actions={
        running ? (
          <Button variant="danger" onClick={stop} disabled={status?.stopping}>
            <Square className="h-4 w-4" />
            {status?.stopping ? "Останавливаю…" : "Остановить"}
          </Button>
        ) : (
          <>
            <label className="flex items-center gap-2 text-sm text-muted">
              потолок эпох
              <input
                type="number"
                min={1}
                max={50}
                value={epochs}
                onChange={(e) => setEpochs(Math.max(1, Math.min(50, Number(e.target.value) || 1)))}
                className="w-16 rounded-md border border-line bg-bg px-2 py-1 text-ink outline-none focus:border-accent"
              />
            </label>
            <Button variant="primary" onClick={start} disabled={!status}>
              <Play className="h-4 w-4" />
              Обучить
            </Button>
          </>
        )
      }
    >
      <p className="mb-3 text-sm text-muted">
        Сначала модель учится на 85% примеров и проверяется на остальных 15% — так находится лучшее число
        эпох. Затем учится заново на всём датасете. На обычном ноутбуке (CPU) это занимает минуты; разбор
        текста всё это время работает на прежней модели.
      </p>
      {status?.phase && (
        <div className="mb-3">
          <div className="mb-1 flex flex-wrap justify-between gap-2 text-sm">
            <span className={status.phase === "failed" ? "text-err" : ""}>
              {PHASES[status.phase] ?? status.phase}
              {running && status.epochs ? ` · эпоха ${status.epoch ?? 1} из ${status.epochs}` : ""}
            </span>
            {status.started_at && (
              <span className="text-muted tabular-nums">
                {duration((running ? now : (status.finished_at ?? now)) - status.started_at)}
              </span>
            )}
          </div>
          {running && (status.phase === "search" || status.phase === "final") && (
            <div className="h-2 overflow-hidden rounded-full bg-panel-2" role="progressbar" aria-valuenow={Math.round(epochShare * 100)}>
              <div className="h-full bg-accent transition-[width]" style={{ width: `${epochShare * 100}%` }} />
            </div>
          )}
          {status.error && (
            <pre className="mt-2 overflow-x-auto rounded-md bg-err/10 p-2 text-xs text-err">{status.error}</pre>
          )}
        </div>
      )}
      {status?.history && status.history.length > 0 && (
        <table className="mb-3 w-full max-w-lg text-sm tabular-nums">
          <thead className="text-left text-xs text-muted">
            <tr>
              <th className="py-1 font-normal">Эпоха</th>
              <th className="py-1 font-normal">Точность глоссов</th>
              <th className="py-1 font-normal">Отрицание F1</th>
              <th className="py-1 font-normal">Профессии F1</th>
            </tr>
          </thead>
          <tbody>
            {status.history.map((h) => (
              <tr key={h.epoch} className="border-t border-line">
                <td className="py-1">{h.epoch}</td>
                <td className="py-1">{percent(h.acc_glosses)}</td>
                <td className="py-1">{percent(h.neg_f1)}</td>
                <td className="py-1">{percent(h.adam_f1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {status && status.log.length > 0 && (
        <details open={running}>
          <summary className="cursor-pointer text-xs text-muted">Журнал обучения</summary>
          <pre className="mt-2 max-h-60 overflow-auto rounded-md bg-panel-2 p-2 text-xs">{status.log.join("\n")}</pre>
        </details>
      )}
    </Panel>
  );
}

export default function ModelPage() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const load = useCallback(() => {
    api.model().then(setInfo).catch(() => setInfo(null));
  }, []);
  useEffect(load, [load]);

  return (
    <Page>
      <PageHeader
        title="Модель"
        description="Нейросеть размечает каждое слово глоссом и признаками «отрицание» и «профессия». Здесь видно, насколько она точна, и отсюда её можно переобучить на текущем датасете."
      />
      <ModelPanel info={info} />
      <TrainPanel onFinished={load} />
    </Page>
  );
}
