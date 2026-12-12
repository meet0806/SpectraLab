"""Loopback-only research demo. No uploads, free-form tool dispatch or remote telemetry."""
import asyncio
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
import json
import sqlite3
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel, Field, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from agent import build, connect, exporter, ROOT, MODEL, tracer

DB = ROOT / "runs" / "history.sqlite"


@asynccontextmanager
async def lifespan(app):
    DB.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, created TEXT, document TEXT)")
    async with connect() as tools:
        app.state.catalog = tools[1]
        app.state.graph = build(*tools)
        app.state.pending = set()
        app.state.slots = asyncio.Semaphore(2)
        yield


app = FastAPI(title="SpectraLab", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost","127.0.0.1","testserver"])
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


class Plan(BaseModel, extra="forbid"):
    question: str = Field(min_length=1, max_length=240)
    mode: Literal["manual","auto"] = "auto"
    draws: int = Field(ge=250, le=20000, default=5000)
    seed: int = Field(ge=0, le=4294967295, default=42)


class Decision(BaseModel, extra="forbid"):
    approve: StrictBool


def config(key):
    return {"configurable":{"thread_id":key}, "recursion_limit":6}


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/catalog")
def metadata():
    return {**app.state.catalog, "model": MODEL}


@app.post("/api/plan")
async def plan(request: Plan):
    if len(app.state.pending) >= 30:
        raise HTTPException(429, "Too many open plans. Restart this local session to clear them.")
    key = uuid4().hex
    async with app.state.slots, run_span("plan", key):
        output = await app.state.graph.ainvoke(request.model_dump(), config(key))
    if not output.get("__interrupt__"):
        await app.state.graph.checkpointer.adelete_thread(key)
        raise HTTPException(422, "Choose one available mean measurement or switch to manual mode.")
    app.state.pending.add(key)
    return {"id":key, **{k:output[k] for k in ("feature","draws","seed","planner","metrics","tokens")}}


@asynccontextmanager
async def run_span(name, key):
    with tracer.start_as_current_span(name) as span:
        span.set_attribute("run.id", key)
        yield


@app.post("/api/review/{key}")
async def review(key: str, decision: Decision):
    if key not in app.state.pending:
        raise HTTPException(409, "Review expired or already completed")
    app.state.pending.remove(key)
    try:
        async with run_span("review", key):
            output = await app.state.graph.ainvoke(Command(resume=decision.approve), config(key))
        if not decision.approve:
            return {"status":"cancelled"}
        output.pop("question", None)
        output.pop("__interrupt__", None)
        document = {"id":key, "created":datetime.now(timezone.utc).isoformat(), **output}
        with closing(sqlite3.connect(DB)) as db, db:
            db.execute("INSERT INTO runs VALUES(?,?,?)", (key,document["created"],json.dumps(document)))
        return document
    finally:
        await app.state.graph.checkpointer.adelete_thread(key)


@app.get("/api/history")
def history():
    with closing(sqlite3.connect(DB)) as db:
        return [json.loads(r[0]) for r in db.execute("SELECT document FROM runs ORDER BY created DESC LIMIT 20")]


@app.get("/api/spans")
def spans():
    return [{"operation":s.name, "ms":round((s.end_time-s.start_time)/1e6,2),
             "trace":format(s.context.trace_id,"032x"), "attributes":dict(s.attributes)}
            for s in exporter.get_finished_spans()[-60:]]
