# Market Scout

Market Scout is an autonomous market research and competitive intelligence system with a 5-stage pipeline (**Scout → Validator → Analyst ⇄ Critic → Compile**), a live Rich CLI, and a local Web Dashboard (`market-scout ui`).

It supports three research workflows:
- **Direct (Exa AI + Tavily AI):** Fast parallel native LLM tool-calling (`web_search` + `fetch_page`) backed by Exa AI (`/search`, `/contents`) and/or Tavily AI (`/search`, `/extract`), with DuckDuckGo fallback.
- **Hybrid (ACP Scout + Direct LLM):** Runs web research through an authenticated local ACP provider (`opencode`, `agy`, or `codex`), while running Analyst and Critic on the direct LLM API.
- **All ACP:** Runs all three agent roles through the selected ACP provider.

Every run independently verifies cited excerpts against live public pages via the **Validator**, audits quality through the **Critic** quality gate, persists telemetry to SQLite, and outputs a Markdown executive report with strategic matrices (Competitor Gap, Situational Lens, ICE Priority) and a *Showoff Distribution Kit* for X (Twitter) or LinkedIn.

See [market-scout/README.md](market-scout/README.md) for setup, environment variables, and usage instructions.
