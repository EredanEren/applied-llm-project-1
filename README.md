# Harbor University registration assistant: starter repository

This is the starting point for project 1. The task, the requirements and the grading are in the project brief, [PROJECT.md](PROJECT.md); this README covers setup and what's in the repository.

Harbor University is fictional. All rules, students and courses in `data/` were made up for this project.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com). uv installs the right Python version (3.12) and the pinned packages for you, so you don't need to install Python yourself.

1. Install the Python packages. The versions are pinned, so everyone has the same environment.

   ```bash
   uv sync
   ```

   This creates a `.venv` folder in the repository. You don't need to activate it.

2. Install Ollama, start it, and pull the two models:

   ```bash
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```

3. Check that everything is ready:

   ```bash
   uv run python check_setup.py
   ```

Run every script as `uv run python <script>.py`. It always uses this repository's `.venv`, even if another environment (such as Anaconda's `base`) is active. To add a package, use `uv add <package>`, so that it ends up in `uv.lock` and the graders get it too.

Your assistant starts the MCP server itself, over stdio, so chat mode and batch mode each run with one command.

## What's in the repository

| Path | What it is |
|---|---|
| `PROJECT.md`, `PROJECT.pdf` | The project brief: task, requirements, tips, deliverables and grading. The PDF has the same text with drawn diagrams. |
| `slides/project-01-intro.pdf` | The slides that introduce the project. The brief is the authority if the two ever differ. |
| `config.py` | Model names and paths. Keep all model names here, so switching models is a one-line change. |
| `assistant.py`, `index.py`, `mcp_server.py`, `chat.py`, `batch.py` | Empty stubs. Each docstring says what the file must do; the design is up to you. `assistant.py` holds the assistant and its tool loop, shared by chat and batch mode. You may add more modules. |
| `score.py` | Scores `answers.jsonl` against `data/expected.csv` (see below). |
| `check_setup.py` | Checks your environment. |
| `prices.json` | Commercial model prices for the cost estimate in batch mode. |
| `data/` | The regulation PDFs, records and practice questions. `data/README.md` describes every file. |

## Scoring your answers

After a batch run:

```bash
uv run python score.py answers.jsonl data/expected.csv --csv scores.csv
```

For every question, `score.py` reports how many key facts appear in the answer, whether the expected sources were cited and whether the expected tools were used. An answer counts as correct when all its key facts are found.

The matching is automatic and simple, so it is sometimes wrong in both directions. Check the misses by hand before you report a number. The hidden questions are graded with the same matching code, plus a manual review of misses.

`score.py` needs this shape in `answers.jsonl`: one JSON object per line with at least `question_id`, `answer`, `sources` (a list of `{"document": ..., "page": ...}`) and `tools_used` (a list of tool names). See the docstring in `batch.py`.

## Page numbers

Page numbers in this project (pages counted from 1) match the "Page n of N" footer printed on each PDF page. Some PDF libraries count pages from 0; add 1 when you store page numbers.

## Rules worth repeating

- Use the LangChain 1.x API. Legacy classes such as `LLMChain` or `RetrievalQA` are not accepted.
- Build messages as lists of dicts and f-strings, not prompt templates.
- Write the tool loop yourself: no `create_agent` or other ready-made agents.
- Everything must run locally with Ollama.
- The assistant only reads data. No tool may change a record.
