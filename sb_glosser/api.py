"""HTTP API: глоссирование, редактор датасета, обучение.

Если собран фронт (frontend/out), он отдаётся с того же порта — тогда
приложение целиком живёт на одном адресе.
"""

from __future__ import annotations

import collections
import contextlib
import json
import logging
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import anyio
from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.responses import Response

from . import __version__, config, dataset
from . import model as model_mod
from .compose import compose, gloss_text
from .train import PROGRESS_PREFIX


log = logging.getLogger("sb_glosser.api")

MAX_TEXT_CHARS = 20_000
FRONTEND_OUT = config.REPO_ROOT / "frontend" / "out"


# ── Обучение в отдельном процессе ───────────────────────────────────────────


class TrainJob:
    """Обучение идёт отдельным процессом: сервер не подвисает, память после
    обучения возвращается системе, а процесс можно остановить."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._log: collections.deque[str] = collections.deque(maxlen=200)
        self._state: dict[str, Any] = {"running": False}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {**self._state, "log": list(self._log)[-40:]}

    def start(self, epochs: int) -> dict[str, Any]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("Обучение уже идёт")
            self._log.clear()
            self._state = {
                "running": True,
                "started_at": time.time(),
                "phase": "start",
                "epochs_limit": epochs,
            }
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "-m",
                "sb_glosser.train",
                "--progress-json",
                "--epochs",
                str(epochs),
            ]
            self._proc = subprocess.Popen(
                cmd,
                cwd=config.REPO_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            proc = self._proc
        threading.Thread(target=self._follow, args=(proc,), daemon=True).start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                raise RuntimeError("Обучение не идёт")
            self._state["stopping"] = True
        proc.terminate()
        return self.status()

    def _follow(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        with config.TRAIN_LOG.open("w", encoding="utf-8") as log_file:
            for raw in proc.stdout:
                line = raw.rstrip("\n")
                if line.startswith(PROGRESS_PREFIX):
                    with contextlib.suppress(ValueError):
                        self._progress(json.loads(line[len(PROGRESS_PREFIX) :]))
                    continue
                log_file.write(line + "\n")
                log_file.flush()
                with self._lock:
                    self._log.append(line)
        code = proc.wait()
        model_mod.clear_cache()  # следующий разбор подхватит новые веса
        with self._lock:
            stopped = self._state.pop("stopping", False)
            self._state.update(running=False, finished_at=time.time(), returncode=code)
            if code == 0:
                self._state["phase"] = "done"
                self._state["metrics"] = model_mod.read_metrics()
            elif stopped:
                self._state["phase"] = "stopped"
            else:
                self._state["phase"] = "failed"
                tail = [ln for ln in self._log if ln.strip()][-5:]
                self._state["error"] = "\n".join(tail) or f"код выхода {code}"

    def _progress(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._state["phase"] = state.get("phase", self._state.get("phase"))
            for key in ("epoch", "epochs", "step", "steps"):
                if key in state:
                    self._state[key] = state[key]
            if "val" in state:
                history = self._state.setdefault("history", [])
                history.append({"epoch": state.get("epoch"), **state["val"]})


job = TrainJob()


# ── Схемы запросов ────────────────────────────────────────────────────────


class GlossRequest(BaseModel):
    text: str


class ComposeRequest(BaseModel):
    tokens: list[dict[str, Any]]
    question: bool = False


class Example(BaseModel):
    tokens: list[str]
    labels: list[str]
    morph: list[dict[str, bool] | None] | None = None


class TrainRequest(BaseModel):
    epochs: int = Field(12, ge=1, le=50)


# ── Приложение ──────────────────────────────────────────────────────────────

app = FastAPI(title="sb-glosser", version=__version__)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "version": __version__}


@app.get("/api/model")
def model_info() -> dict[str, Any]:
    data = model_mod.info()
    metrics = data.get("metrics") or {}
    current = dataset.fingerprint(dataset.load())
    data["dataset_changed"] = (
        bool(data["trained"]) and metrics.get("dataset_fingerprint") != current
    )
    return data


@app.post("/api/gloss")
def gloss(req: GlossRequest) -> dict[str, Any]:
    text = req.text.strip()
    if not text:
        return {"sentences": []}
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(413, f"Текст длиннее {MAX_TEXT_CHARS} символов")
    try:
        return {"sentences": gloss_text(text)}
    except model_mod.ModelNotTrainedError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.post("/api/compose")
def compose_tokens(req: ComposeRequest) -> dict[str, Any]:
    """Пересобрать строку после ручной правки глоссов в токенах."""
    tokens = []
    for t in req.tokens:
        if not isinstance(t.get("word"), str) or t.get("kind") not in ("word", "number", "foreign"):
            raise HTTPException(422, "У токена должны быть word и kind (word|number|foreign)")
        tokens.append({**t, "source": t.get("source") or t["word"]})
    gloss_line, alignment = compose(tokens, question=req.question)
    return {"gloss": gloss_line, "alignment": alignment}


@app.get("/api/dataset")
def dataset_search(
    q: str = "",
    gloss: str = "",
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
) -> dict[str, Any]:
    return dataset.search(q, gloss, offset, limit)


@app.get("/api/dataset/stats")
def dataset_stats() -> dict[str, Any]:
    return dataset.stats()


@app.post("/api/dataset", status_code=201)
def dataset_add(example: Example) -> dict[str, Any]:
    try:
        return dataset.add(example.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.put("/api/dataset/{index}")
def dataset_update(index: int, example: Example) -> dict[str, Any]:
    try:
        return dataset.update(index, example.model_dump())
    except IndexError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.delete("/api/dataset/{index}")
def dataset_delete(index: int) -> dict[str, Any]:
    try:
        return dataset.delete(index)
    except IndexError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/glosses")
def gloss_suggest(q: str = "", limit: int = Query(30, ge=1, le=200)) -> list[dict[str, Any]]:
    return dataset.glosses(q, limit)


@app.get("/api/train")
def train_status() -> dict[str, Any]:
    return job.status()


@app.post("/api/train", status_code=202)
def train_start(req: TrainRequest | None = None) -> dict[str, Any]:
    try:
        return job.start((req or TrainRequest()).epochs)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.delete("/api/train")
def train_stop() -> dict[str, Any]:
    try:
        return job.stop()
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


class _Pages(StaticFiles):
    """Статический экспорт Next: страница /model лежит в model.html."""

    async def get_response(self, path: str, scope: Any) -> Response:
        name = path.rstrip("/").rsplit("/", 1)[-1]
        if name and "." not in name:
            full, found = await anyio.to_thread.run_sync(
                self.lookup_path, f"{path.rstrip('/')}.html"
            )
            if found and stat.S_ISREG(found.st_mode):
                return self.file_response(full, found, scope)
        return await super().get_response(path, scope)


def _mount_frontend(target: FastAPI, out_dir: Path) -> None:
    """Собранный интерфейс (next build, статический экспорт) — с того же порта."""
    if (out_dir / "index.html").exists():
        target.mount("/", _Pages(directory=out_dir, html=True), name="frontend")


_mount_frontend(app, FRONTEND_OUT)
