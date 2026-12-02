# Market Scout

Market Scout is an autonomous market research and competitive intelligence system with a 5-stage Direct API pipeline (**Scout → Validator → Analyst ⇄ Critic → Compile**), a live Rich CLI, and a local Web Dashboard (`market-scout ui`).

- **Direct LLM API:** Works with **OpenCode Go** (`https://opencode.ai/zen/go/v1`), **OpenRouter**, OpenAI, or local Ollama.
- **Fast Agentic Web Search & Page Extraction:** Parallel native LLM tool-calling (`web_search` + `fetch_page`) backed by **Exa AI** (`/search`, `/contents`) and **Tavily AI** (`/search`, `/extract`), with DuckDuckGo fallback.
- **Independent Source Validation & Quality Gate:** The **Validator** fetches cited public pages to verify verbatim excerpts, while the **Critic** audits matrices before compiling a Markdown executive report + *Showoff Distribution Kit* for X (Twitter) or LinkedIn.

See [market-scout/README.md](market-scout/README.md) for setup, environment variables, and usage instructions.
