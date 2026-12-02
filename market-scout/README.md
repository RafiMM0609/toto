# 🛰️ Market Scout

Market Scout researches markets and competitors using a fast 5-stage Direct API pipeline (**Scout → Validator → Analyst ⇄ Critic → Compile**), independently verifies cited excerpts against public web pages, and saves Markdown executive reports with a source verification appendix and ready-to-publish distribution copy.

## Setup

Install Python 3.12+ and `uv`. From the `market-scout` directory:

```sh
uv sync
cp .env.example .env
```

Configure `.env` with your Direct LLM key and search API keys:

- **LLM API (`OPENCODE_API_KEY` default, or `OPENROUTER_API_KEY`):**
  - Default in `config.yaml` is **OpenCode Go** (`https://opencode.ai/zen/go/v1`) with `deepseek-v4.1-flash` (Scout) and `deepseek-v4-pro` (Analyst & Critic).
  - Switch `llm.provider`, `llm.hoster_base_url`, and `llm.api_key_env` in `config.yaml` to use OpenRouter, OpenAI, or local Ollama.
- **Web Search & Extraction (`EXA_API_KEY` and/or `TAVILY_API_KEY`):**
  - **Exa AI** ($10/month free credits at [exa.ai](https://exa.ai)): semantic search + clean `/contents` extraction.
  - **Tavily AI** (1,000 free credits/month at [tavily.com](https://tavily.com)): fresh web search + `/extract`.
  - When `search.engine` is `auto`, Market Scout automatically combines both (`exa+tavily`) in a fast parallel native tool-calling loop (`web_search` + `fetch_page`), falling back to static DuckDuckGo vectors if neither key is set.

## CLI Usage

```sh
uv run market-scout doctor
uv run market-scout test-llm
uv run market-scout run --niche "AI Coding Agents"
uv run market-scout history
```

## Web Dashboard

Start the local dashboard (`http://127.0.0.1:8765`):

```sh
uv run market-scout ui
```

Enter a research target and region, optionally pick a search engine or competitors in **Research options**, and click **Start research**. Press `Ctrl+C` in the terminal to stop the server.

## Pipeline Overview

1. **Scout:** Runs parallel native LLM tool-calling (`web_search` + `fetch_page` via Exa/Tavily) across all tracked competitors and emits a structured intelligence packet + `scout-evidence` JSON.
2. **Validator:** Independently retrieves up to 12 public HTTP(S) source pages (SSRF-protected) and verifies whether each verbatim excerpt appears in the page text.
3. **Analyst:** Produces the Competitor Gap Matrix, selects 1 of 4 Situational Strategic Lenses (Blue Ocean EREC, Price Parity & Friction, PESTEL Macro, or Pain-to-Opportunity Score), and defines the Strategic Market Wedge.
4. **Critic:** Audits grounding and temporal accuracy (`score >= 7`, with 1 automatic revision loop if rejected).
5. **Compile:** Saves the Markdown report with ICE Priority Matrix, source verification appendix, and Showoff Distribution Kit (X / LinkedIn / General), and logs telemetry to SQLite.
