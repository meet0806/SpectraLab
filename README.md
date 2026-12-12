# SpectraLab

A local scientific computing workbench for comparing two labeled groups in a public biomedical dataset. A LangGraph agent translates a short question into a proposed measurement. After a reviewer confirms the plan, an MCP tool computes the statistics and the dashboard plots both distributions.

![SpectraLab showing the precomputed radius comparison](dashboard.png)

## Run locally

Use Python 3.12. From the project folder in PowerShell, run the following commands. Skip the first two commands if the virtual environment is already installed.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8772
~~~

On Linux use `.venv/bin/python` for the environment's interpreter. Open [the dashboard](http://127.0.0.1:8772) or [API explorer](http://127.0.0.1:8772/docs). Run one server worker. The app starts the MCP subprocess automatically.

**Manual mode** works without a model. **AI planner** uses a running Ollama instance on localhost. Install the model with `ollama pull qwen2.5vl:3b` or set `SPECTRA_MODEL` to another local model with structured output support. If the model is unavailable, the app labels its narrow exact-match fallback. Questions outside that grammar can still be handled in manual mode.

## Walkthrough

1. The first chart is a precomputed example if there is no history. Ask “Compare mean radius between groups” and select **Review plan**.
2. Use exactly one feature name from the manual menu in the question. A separate check rejects a proposal if the feature is absent, ambiguous, mismatched, or accompanied by certain unsupported terms. The check relies on words, so it may reject paraphrases or miss context. Verify the measurement, seed and resample count. Cancel to stop before computation, or approve to run the MCP tool.
3. Compare the means, distribution and 95% interval. Export the run as JSON and inspect its seed, source checksum, implementation versions, timings and model output-token count.
4. Repeat the same inputs in manual mode. The numerical results should agree. Timing and run IDs will vary. Try changing the seed to see how the interval varies while the observed difference stays fixed.

## Dataset and interpretation

Wolberg, W., Mangasarian, O., Street, N., and Street, W. (1993). [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Loaded from scikit-learn's bundled copy. This project uses the ten mean measurements out of 30 features, retaining the original 212 malignant and 357 benign labels. The plotted summaries are derived from these 569 observations. No images or patient identifiers are needed.

The statistic is the malignant group mean minus the benign group mean in the source feature's units. Each bootstrap replicate resamples records with replacement independently within each group, keeping group sizes fixed. The 2.5th and 97.5th percentiles form the interval. Histograms use common bin edges and normalize counts within groups.

For mean radius with 5,000 resamples and seed 42, the observed difference was 5.3163 and the interval was 4.8509 to 5.7963. This exploratory comparison assumes independent observations. It does not adjust for selection across features or establish causality. These data do not establish performance on pediatric populations. The app does not make individual predictions or treatment recommendations.

## Architecture

- **agent.py** reads the MCP catalog resource and selection prompt, then validates structured output against the feature list. LangGraph checkpoints the proposed arguments in memory and interrupts for review. Only explicit approval resumes execution. The tool name is fixed.
- **tools_server.py** provides an MCP server over stdio with a catalog resource, a prompt and a bounded comparison tool. To connect a separate local MCP client, configure its command as the virtual environment Python executable and pass the absolute path to this file as the only argument. A direct client bypasses the dashboard's review step.
- **compute.py** validates the data schema, hashes the selected matrix and labels, runs vectorized NumPy batches and returns aggregate results. Each 250-replicate block has a deterministic stream keyed by the input seed and offset. Pool results are merged in block order.
- **app.py** serves the dashboard and FastAPI endpoints. Approved runs persist in SQLite under `runs/` without the question text. Pending reviews expire at restart. The dashboard displays the latest 20 runs. OpenTelemetry records local spans. Inspect the latest 60 at [the spans endpoint](http://127.0.0.1:8772/api/spans).
- **Limits** include one model request, 240 input characters, a 2,048-token context, 40 generated tokens, a 60-second model deadline, a 15-second tool wait and 250 to 20,000 resamples. The tool uses at most four CPU threads. A timeout stops waiting and does not guarantee the subprocess has stopped computing.

Keep this single-user prototype bound to loopback. Use only public data. Do not enter personal or confidential information, including in prompts. Local services may keep their own logs. There is no identity provider, institutional authorization, compliance certification or medical validation.

## Tests, evaluation and profiling

Run these commands with the virtual environment active.

~~~sh
python -m pytest -q
python evaluate.py
python benchmark.py --draws 10000
~~~

Tests cover the data schema, numerical reference values, parallel consistency, request limits, invalid model outputs and a live stdio MCP round trip including cancellation, replay rejection and approval. The GitHub Actions workflow runs the offline tests without requiring model weights.

The optional live planner evaluation uses eight fixed prompts including out-of-scope questions. It reports the raw prediction and the result after checking feature names separately. Fallbacks receive no credit for model accuracy. In development Qwen chose plausible but unrelated features for three unsupported prompts. Those failures informed the verification step, so the small set is a regression check, not an independent accuracy estimate.

The CPU benchmark runs one warm-up and measures five runs per implementation. It compares identical resamples and checks exact equality before reporting median time. With Python 3.12.5 and NumPy 2.5.5, one local Windows run with 10,000 resamples and seed 42 produced the following results.

| Implementation | Median wall time |
| --- | ---: |
| Python loop over NumPy resamples | 463.92 ms |
| Vectorized, one worker | 113.80 ms |
| Vectorized, four workers | 74.85 ms |

The observed 6.2x improvement over the loop applies to this kernel on this machine. It excludes LLM latency, startup, tool transport and visualization. Parallel overhead can outweigh the benefit for smaller jobs.

For a Slurm environment, create the Linux virtual environment in the project directory and submit `sbatch cluster.slurm` from there. Adjust site-specific account and partition settings first. This single-node example requests four CPUs, caps nested thread pools and exercises the benchmark without a model service. It has not been validated on a cluster.
