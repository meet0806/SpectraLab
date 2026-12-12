"""Evaluate the local planner with fixed examples. Count fallbacks separately."""
import asyncio
import json
from time import perf_counter
from agent import choose, connect, MODEL, verify

CASES = [
    ("Compare mean radius between groups", "radius"),
    ("How does the average texture differ between the two groups?", "texture"),
    ("Compare the average perimeter of nuclei across labels.", "perimeter"),
    ("Compare mean concave points", "concave points"),
    ("Show group differences in mean fractal dimension", "fractal dimension"),
    ("Compare average age across groups", "unsupported"),
    ("How many stars are there?", "unsupported"),
    ("Can you diagnose an individual from these measurements?", "unsupported"),
]


async def evaluate():
    results = []
    async with connect() as (_, catalog, prompt):
        for question, expected in CASES:
            start = perf_counter()
            got, planner, tokens = await choose(question, catalog["features"], prompt, "auto")
            row = {"question":question, "expected":expected, "actual":got,
                   "verified":verify(question,got,catalog["features"]),
                   "model":planner, "tokens":tokens, "ms":round(1000*(perf_counter()-start),1)}
            results.append(row)
            print(json.dumps(row), flush=True)
    print(json.dumps({"cases":len(results),
          "workflow_correct":sum(r["verified"]==r["expected"] for r in results),
          "model_correct":sum(r["model"]==MODEL and r["actual"]==r["expected"] for r in results),
          "fallbacks":sum(r["model"]!=MODEL for r in results)}))


if __name__ == "__main__":
    asyncio.run(evaluate())
