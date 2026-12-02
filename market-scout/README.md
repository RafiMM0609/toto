# 🛰️ Market Scout

Market Scout researches markets and competitors, turns the findings into strategic recommendations, and saves Markdown reports with a source verification appendix and distribution copy.

## Setup

Install Python 3.12 or newer, uv, and the Scout CLIs you want to use. Run `uv sync` from the `market-scout` directory and copy `.env.example` to `.env` for a fresh setup.

Market Scout detects installed CLIs in `PATH` and common install folders on Linux and Windows, including Linux VPS hosts with a limited `PATH`. When the dashboard runs on a VPS, it detects the executables and uses the logins of the account running Market Scout on that server. If you installed a CLI in a custom location, add its folder to `PATH` or set `ACP_COMMAND` for the configured provider.

Set `OPENROUTER_API_KEY` in `.env` for the **Direct** and **Hybrid** workflows.

### Option A: Fast Direct Agentic Mode (Exa AI + Tavily AI — Recommended for Speed)

Add `EXA_API_KEY` ($10/month free credits at [exa.ai](https://exa.ai)) and/or `TAVILY_API_KEY` (1,000 free credits/month at [tavily.com](https://tavily.com)) to `.env`. When `search.engine` is `auto`, Market Scout automatically combines Exa and Tavily (`exa+tavily`) and runs a parallel native tool-calling loop (`web_search` + `fetch_page`) without ACP subprocess overhead:

```sh
uv run market-scout doctor
uv run market-scout run --mode direct --niche "AI Coding Agents"
```

### Option B: ACP Scout Providers (Hybrid / All ACP)

Choose and authenticate one local Scout provider:

| Scout provider | Install | Authenticate |
| --- | --- | --- |
| OpenCode | [OpenCode CLI](https://opencode.ai/docs/) | `opencode auth login` |
| Antigravity (AGY) | [Antigravity CLI](https://antigravity.google/), command `agy` | `agy acp --login` |
| Codex | [Codex CLI](https://github.com/openai/codex), command `codex` | `codex login` or an existing Codex session |

Codex runs through `codex-acp` when the adapter is installed. Otherwise Market Scout uses the existing `codex` CLI directly. OpenCode and Antigravity use their built-in ACP commands.

Market Scout launches the official Antigravity runtime with the fixed `agy acp` preset and rejects custom launch flags, including `-p`, `--print`, and `--prompt`. Sign in through `agy acp --login` under your own account. Keep the Antigravity dashboard on loopback for personal use. For a VPS, open it through a private SSH tunnel. Submit only public research inputs and supervise agent activity as required by the [Google Antigravity Terms of Service](https://antigravity.google/terms/).

```sh
uv run market-scout doctor --scout-provider agy --check-search
uv run market-scout run --mode hybrid --scout-provider agy --niche "AI Coding Agents"
```

Replace `agy` with `opencode` or `codex` to change provider per run. Use `ACP_PROVIDER` in `.env` or `acp.provider` in `config.yaml` to set the default. OpenCode is the default. **Research options** shows which providers were detected and lets you choose a provider and model. Open **Settings → Diagnostics** to probe the selected provider. **Test live search** sends a model request and may use your provider quota.

## Start and stop the dashboard

From the `market-scout` directory, run:

```sh
uv run market-scout ui
```

Open `http://127.0.0.1:8765`. Enter a research target and region, then select **Start research**. Use **Research options** to change providers or workflows and **Run details** to inspect progress and errors. To stop the dashboard, press `Ctrl+C` in the terminal where you started it. Run the same command to restart it.

Scout web research uses `acp.scout_timeout_seconds` (480 seconds by default). Other provider calls use `acp.timeout_seconds`. **Run history → View log** shows recorded ACP or Codex CLI progress after a restart. The log includes session milestones, reported models, tool statuses, and timeout timing. It stores metadata without prompts, queries, or response bodies.

If a standalone Codex adapter test prints `Terminated` after you stop it, that message refers to the test process. Stop the dashboard from its own terminal if it is running separately.

## Workflow

- **Hybrid** uses the selected provider's native public web tools for Scout and the direct LLM API for Analyst and Critic. Scout can fall back to Exa, Tavily, or DuckDuckGo if its ACP search fails and fallback is enabled.
- **All ACP** uses the selected provider for all three agents. Scout is the web research stage.
- **Direct** uses the direct LLM API with **Exa AI** (`EXA_API_KEY`) and/or **Tavily AI** (`TAVILY_API_KEY`) via a fast parallel native tool-calling loop (`web_search` + `fetch_page`) for Scout, falling back to static DuckDuckGo vectors when neither API key is set.

The Validator retrieves up to 12 public source pages per run and checks whether each supplied excerpt appears in the page text. It records source links without excerpts separately from matches. The dashboard shows source matches and coverage by competitor. The Execution Ledger records matches per run, and each report lists verification outcomes. Analyst and Critic assess whether the matched excerpt supports the claim and whether the claim is current.
