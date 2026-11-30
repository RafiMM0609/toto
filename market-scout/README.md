# 🛰️ Market Scout

Market Scout researches markets and competitors, turns the findings into strategic recommendations, and saves Markdown reports with a source verification appendix and distribution copy.

## Setup

Install Python 3.12 or newer and uv, then run the following from the `market-scout` directory. Copy the example only when you are setting up a new `.env`.

```sh
uv sync
cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env` for the default hybrid workflow. Choose and authenticate one Scout provider.

| Scout provider | Install | Authenticate |
| --- | --- | --- |
| OpenCode | [OpenCode CLI](https://opencode.ai/docs/) | `opencode auth login` |
| Antigravity (AGY) | [Antigravity CLI](https://antigravity.google/), with `agy` on PATH | `agy acp --login` |
| Codex | `npm install -g @agentclientprotocol/codex-acp` | Use an existing Codex session or run `codex login`. If the Codex CLI is missing, run `npx -y @openai/codex login`. [Adapter authentication](https://github.com/agentclientprotocol/codex-acp#authentication) |

```sh
uv run market-scout doctor --scout-provider agy --check-search
uv run market-scout run --mode hybrid --scout-provider agy --niche "AI Coding Agents"
uv run market-scout ui
```

Replace `agy` with `opencode` or `codex` to change provider per run. Use `ACP_PROVIDER` in `.env` or `acp.provider` in `config.yaml` to set the default. OpenCode is the default. The dashboard lets you choose a Scout provider and optionally a model in **Live Mission**. **System Doctor** checks the selected provider. **Test Live Search** sends a model request and may use your provider quota.

## Workflow

- **Hybrid** uses the selected provider's native public web tools for Scout and the direct LLM API for Analyst and Critic. Scout can fall back to Tavily or DuckDuckGo if its ACP search fails and fallback is enabled.
- **All ACP** uses the selected provider for all three agents. Scout is the web research stage.
- **Direct** uses Tavily or DuckDuckGo for search and the direct LLM API for synthesis and audit.

The Validator retrieves up to 12 public source pages per run and checks whether each supplied excerpt appears in the page text. It records source links without excerpts separately from matches. The dashboard shows source matches and coverage by competitor. The Execution Ledger records matches per run, and each report lists verification outcomes. Analyst and Critic assess whether the matched excerpt supports the claim and whether the claim is current.
