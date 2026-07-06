# RepoAgent

An autonomous, multi-agent code maintainer. Give it a GitHub-issue-style bug
description and it will **retrieve** relevant code, **plan** a fix, **edit** the
files, and **verify** the fix by running `pytest` inside an isolated Docker
sandbox — looping between planning/coding and testing (up to 3 retries) until
the tests pass or it gives up gracefully.

Built with **LangGraph** (stateful, cyclic orchestration), **ChromaDB** (local
embedded retrieval, no API key), a **pluggable LLM** (local open-source via
**Ollama**, or **Google Gemini** — switch with one setting), and the
**Docker SDK** for sandboxed test execution.

---

## How it works

```
                 ┌───────────┐
   issue ──────► │ Retriever │  RAG over the codebase (ChromaDB + ast chunking)
                 └─────┬─────┘
                       ▼
                 ┌───────────┐
                 │  Planner  │  LLM → structured JSON fix plan
                 └─────┬─────┘
                       ▼
                 ┌───────────┐
                 │   Coder   │  LLM → full corrected file (atomic write)
                 └─────┬─────┘
                       ▼
                 ┌───────────┐
                 │  Tester   │  pytest inside a Docker sandbox
                 └─────┬─────┘
             pass │    │ fail (< max_retries)
                  ▼    └──────────► back to Planner (with failure logs)
                 END                fail after max_retries ► graceful report
```

| Component | File |
|-----------|------|
| Config (env-driven) | [config.py](config.py) |
| Graph state | [src/agents/state.py](src/agents/state.py) |
| Nodes (retriever/planner/coder/tester) | [src/agents/nodes.py](src/agents/nodes.py) |
| Graph wiring + routing | [src/agents/graph.py](src/agents/graph.py) |
| Codebase RAG | [src/tools/codebase_rag.py](src/tools/codebase_rag.py) |
| Docker sandbox | [src/tools/sandbox.py](src/tools/sandbox.py) |
| Test bed (buggy calculator) | [test_bed/](test_bed/) |
| Entry point | [main.py](main.py) |

---

## Prerequisites

- **Python 3.11+** (developed against 3.13).
- **Docker Desktop**, running — used for the test sandbox (and optionally Ollama).
- **An LLM provider** — either:
  - **Ollama** (default, local, no API key): the [desktop app](https://ollama.com)
    or the bundled `docker-compose.yml`; or
  - **Google Gemini** (cloud): a [Google API key](https://aistudio.google.com/apikey).

---

## Setup

### 1. Install Python dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Choose an LLM provider

RepoAgent runs on either **Ollama** (local) or **Gemini** (cloud), selected by
`REPOAGENT_LLM_PROVIDER`. The default is `ollama`.

**Provider A — Ollama (default, local, no API key):**

```bash
# via Docker Compose (self-contained):
docker compose up -d ollama
docker exec -it repo-agent-ollama ollama pull qwen2.5-coder:7b

# ...or with a locally-installed Ollama app:
ollama pull qwen2.5-coder:7b
```

> The default model is `qwen2.5-coder:7b` (tuned for code editing). To use a
> different one, e.g. `llama3.1:8b`, pull it and set
> `REPOAGENT_OLLAMA_MODEL=llama3.1:8b` in your `.env`.

**Provider B — Google Gemini (cloud):** put this in your `.env`:

```bash
REPOAGENT_LLM_PROVIDER=gemini
GOOGLE_API_KEY=your-key-here          # from https://aistudio.google.com/apikey
# REPOAGENT_GEMINI_MODEL=gemini-2.0-flash   # optional; this is the default
```

No model download or Ollama needed — you can skip straight to step 3. You can
flip between providers any time by changing `REPOAGENT_LLM_PROVIDER`.

### 3. Build the sandbox image (one time)

The sandbox runs pytest in an isolated container. Build the image (it's
`python:3.11-slim` with pytest baked in, so test runs need no network access):

```bash
docker build -t repo-agent-sandbox -f sandbox.Dockerfile .
```

### 4. (Optional) Configure

```bash
cp .env.example .env    # then edit if you want to override any defaults
```

All settings work out of the box — see [.env.example](.env.example) for the
available overrides.

---

## Run

```bash
python main.py
```

Or pass your own issue text:

```bash
python main.py "Fix the multiply bug in calculator.py"
```

### What success looks like

```
... | INFO    | Refreshing codebase index over .../test_bed ...
... | INFO    | Indexed N code chunk(s).
... | INFO    | Planner target=calculator.py summary=Fix multiply to use *
... | INFO    | Coder wrote ... chars to calculator.py
... | INFO    | Tester exit_code=0 passed=True timed_out=False

======================================================================
RepoAgent — Final Report
======================================================================
Issue        : Fix the bug in calculator.py where it fails the unit test.
Iterations   : 1
Target file  : calculator.py
Fix summary  : Correct multiply to return a * b
[SUCCESS] Tests passed after 1 iteration(s).
...
```

### What graceful failure looks like

If the model can't fix it within `REPOAGENT_MAX_RETRIES` attempts (or Docker /
Ollama is unreachable), you get a clean `[FAILURE]` report with the last test
logs — never a raw Python traceback.

---

## Design notes & trade-offs

- **Pluggable LLM provider.** A tiny factory ([src/llm.py](src/llm.py)) returns
  either `ChatOllama` (local, no API key) or `ChatGoogleGenerativeAI` (Gemini)
  based on `REPOAGENT_LLM_PROVIDER`, so the agent nodes are provider-agnostic.
  Because small open models don't reliably do tool-calling, the Planner/Coder
  use strict **fenced-block prompting** with a tolerant parser and bounded
  parse-retries (see [src/utils/parsing.py](src/utils/parsing.py)) — which works
  the same way on both providers.
- **Whole-file rewrites** (not diffs) from the Coder — more robust for 7–8B
  models — written **atomically** so a crash never corrupts source
  ([src/utils/fileio.py](src/utils/fileio.py)).
- **Local embeddings.** ChromaDB's default onnx MiniLM embedding function —
  offline, no API key.
- **Sandbox isolation.** Test containers run with `network_mode="none"`, a
  memory cap, and are always removed after each run.
- **Retry loops to the Planner**, folding failure logs back in, so the strategy
  (not just the code) can be revised.
- **Agent runs on the host.** `main.py` runs directly on your machine so it can
  reach the local Docker daemon for the sandbox. A [Dockerfile](Dockerfile) is
  provided for containerizing the agent, but that requires mounting the host
  Docker socket (a security trade-off), so it's not wired into Compose by
  default.
- **`fastapi`** is listed in requirements as a placeholder for a future HTTP API
  layer; it isn't used yet.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Could not connect to the Docker daemon` | Start Docker Desktop. |
| `Sandbox image 'repo-agent-sandbox' not found` | Run the `docker build` step above. |
| Connection errors to `localhost:11434` | Start Ollama (app or `docker compose up -d ollama`). |
| `model ... not found` | `ollama pull qwen2.5-coder:7b` (or your configured model). |
| `llm_provider='gemini' but no API key found` | Set `GOOGLE_API_KEY` in `.env`. |
| `langchain-google-genai is not installed` | `pip install langchain-google-genai` (it's in requirements.txt). |
