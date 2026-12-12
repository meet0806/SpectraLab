"""LangGraph controller for an approval-gated MCP analysis."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
import re
from pathlib import Path
import sys
import time
from typing import TypedDict

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

MODEL = os.getenv("SPECTRA_MODEL", "qwen2.5vl:3b")
exporter = InMemorySpanExporter()
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))
tracer = provider.get_tracer("spectralab")
ROOT = Path(__file__).resolve().parent


@asynccontextmanager
async def connect():
    env = {k: os.environ[k] for k in ("SLURM_CPUS_PER_TASK","SYSTEMROOT","TEMP","TMP") if k in os.environ}
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "tools_server.py")], env=env)
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer) as client:
            await client.initialize()
            data = await client.read_resource("spectra://dataset/catalog")
            prompt = await client.get_prompt("select_measurement")
            yield client, json.loads(data.contents[0].text), prompt.messages[0].content.text


class State(TypedDict, total=False):
    question: str
    mode: str
    draws: int
    seed: int
    feature: str
    planner: str
    tokens: int
    approved: bool
    metrics: dict
    result: dict


def explicit(question, features):
    q = question.strip().lower().rstrip("?.")
    for f in features:
        if q in (f, "mean " + f, "compare " + f, "compare mean " + f, "compare mean " + f + " between groups"):
            return f
    return "unsupported"


async def choose(question, features, prompt, mode):
    if mode == "manual":
        return explicit(question, features), "Manual selection", 0
    schema = {"type":"object", "properties":{"feature":{"type":"string","enum":features+["unsupported"]}},
              "required":["feature"], "additionalProperties":False}
    payload = {"model":MODEL, "stream":False, "format":schema,
               "messages":[{"role":"system","content":prompt + " Catalog: " + ", ".join(features)},
                           {"role":"user","content":question}],
               "options":{"temperature":0, "seed":42, "num_ctx":2048, "num_predict":40}}
    try:
        async with asyncio.timeout(60), httpx.AsyncClient(timeout=58, trust_env=False) as client:
            response = await client.post("http://127.0.0.1:11434/api/chat", json=payload)
            response.raise_for_status()
            body = response.json()
            choice = json.loads(body["message"]["content"])["feature"]
            if choice not in features + ["unsupported"]:
                raise ValueError("Unexpected feature")
            return choice, MODEL, int(body.get("eval_count", 0))
    except (httpx.HTTPError, TimeoutError, KeyError, ValueError, TypeError):
        return explicit(question, features), "Exact match fallback", 0


def verify(question, choice, features):
    """Require textual evidence for one supported mean feature before review."""
    text = " ".join(re.findall(r"[a-z]+", question.casefold()))
    if re.search(r"\b(diagnos\w*|prognos\w*|treat\w*|predict\w*|patient\w*|individual\w*|worst|median|error|age)\b", text):
        return "unsupported"
    matches = {f for f in features if re.search(r"\b" + re.escape(f) + r"\b", text)}
    return choice if matches == {choice} else "unsupported"


def build(client, catalog, prompt):
    async def plan(state):
        start = time.perf_counter()
        with tracer.start_as_current_span("select_measurement") as span:
            feature, planner, tokens = await choose(state["question"], catalog["features"], prompt, state["mode"])
            feature = verify(state["question"], feature, catalog["features"])
            span.set_attribute("planner", planner)
            span.set_attribute("feature", feature)
            span.set_attribute("output_tokens", tokens)
        return {"feature":feature, "planner":planner, "tokens":tokens,
                "metrics":{"plan_ms":round(1000 * (time.perf_counter() - start), 2)}}

    def review(state):
        decision = interrupt({k:state[k] for k in ("feature","draws","seed")})
        return {"approved":decision is True}

    async def execute(state):
        if state["approved"] is not True or state["feature"] not in catalog["features"]:
            raise ValueError("Approval required")
        start = time.perf_counter()
        args = {k:state[k] for k in ("feature","draws","seed")}
        with tracer.start_as_current_span("mcp.compare_groups") as span:
            span.set_attribute("draws", args["draws"])
            async with asyncio.timeout(15):
                reply = await client.call_tool("compare_groups", args)
            if reply.isError:
                raise RuntimeError("Computation rejected")
            result = reply.structuredContent or json.loads(reply.content[0].text)
            if any(result[k] != v for k,v in args.items()) or result["dataset"]["sha256"] != catalog["sha256"]:
                raise ValueError("Mismatched result")
        return {"result":result, "metrics":{**state["metrics"], "tool_ms":round(1000*(time.perf_counter()-start), 2)}}

    graph = StateGraph(State)
    graph.add_node("plan", plan)
    graph.add_node("review", review)
    graph.add_node("execute", execute)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", lambda s: "review" if s["feature"] in catalog["features"] else END)
    graph.add_conditional_edges("review", lambda s: "execute" if s["approved"] else END)
    graph.add_edge("execute", END)
    return graph.compile(checkpointer=InMemorySaver())
