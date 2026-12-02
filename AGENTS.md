# AGENTS.md — Market Scout (`toto`)

Guidance for coding agents working in this repository.

## Repository Layout

- `market-scout/` — Primary Python 3.12+ package (`uv`-managed, zero external web framework dependencies).
  - `src/market_scout/config.py` — Layered Pydantic config (`config.yaml` + `.env` + CLI overrides): `MarketConfig`, `LLMConfig` (OpenCode Go / OpenRouter / OpenAI / Ollama), `SearchConfig` (Exa AI + Tavily AI + DuckDuckGo), `OutputConfig`.
  - `src/market_scout/pipeline.py` — Event-driven 5-stage orchestrator: **Scout → Validator → Analyst ⇄ Critic (max 2 passes) → Compile**, protected by `ProcessLock` and persisted to SQLite (`ResearchLedger`).
  - `src/market_scout/agents/`
    - `scout.py` — Runs fast **Direct Agentic** parallel tool-calling (`web_search` + `fetch_page` via Exa/Tavily), with graceful fallback to static `SearchTool` batch.
    - `validator.py` — Independently retrieves up to 12 public HTTP(S) source pages (SSRF/DNS-rebinding guarded) and verifies verbatim excerpts in `scout-evidence`.
    - `analyst.py` — Synthesizes Competitor Gap Matrix, dynamic Situational Strategic Lens (EREC / Price Parity / PESTEL / Pain-to-Opportunity), and Strategic Market Wedge.
    - `critic.py` — Quality Gate (`score >= 7`, Pydantic-validated JSON with 1 corrective retry) and final Markdown report + ICE Matrix + Showoff Distribution Kit compiler.
  - `src/market_scout/llm/client.py` — `UniversalLLMClient` (OpenAI-compatible: OpenCode Go, OpenRouter, Ollama, etc.) with `generate()` and parallel `run_with_tools()`.
  - `src/market_scout/tools/search.py` — `SearchTool` supporting Exa AI (`/search`, `/contents`), Tavily AI (`/search`, `/extract`), combined `exa+tavily` routing/deduplication, and DuckDuckGo fallback.
  - `src/market_scout/db/ledger.py` — SQLite `research_runs` ledger with schema migrations and KPI summary stats.
  - `src/market_scout/ui/` — Shared `diagnostics.py`, Rich `terminal.py`, and stdlib `ThreadingHTTPServer` + SSE Web Dashboard (`web.py`, `static/index.html`).
  - `tests/` — Standard library `unittest` suite (`test_direct_exa_tavily.py`, `test_pipeline_and_ui.py`).

## Common Commands

Run from `market-scout/` (or pass `uv --directory market-scout`):

```sh
uv sync
uv run python -m unittest discover -s tests -v
uv run market-scout doctor
uv run market-scout test-llm
uv run market-scout run --niche "AI Coding Agents"
uv run market-scout ui
```

## Key Invariants & Safety Rules

- **No extra heavy dependencies** unless necessary: keep the Web UI on Python stdlib `http.server` and tests on `unittest`.
- **Never leak secrets**: `/api/config` and `/api/doctor` must never expose raw API keys (`OPENCODE_API_KEY`, `OPENROUTER_API_KEY`, `EXA_API_KEY`, `TAVILY_API_KEY`).
- **Keep report serving locked to `reports_dir`**: preserve strict basename + `.md` path-traversal checks in `ui/web.py`.
- **Preserve SSRF protections in `agents/validator.py`**: only connect to validated public global IPs on HTTP/HTTPS ports 80/443.
- **Verify before finishing**: always run `uv run python -m unittest discover -s tests -v` and `git diff --check`.
