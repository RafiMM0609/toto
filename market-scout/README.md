# 🛰️ Market Scout (Enterprise Edition)

> **Autonomous 3-Agent Market Intelligence & Competitive Research System**  
> Powered by **OpenRouter** and designed with enterprise-grade architecture: **OS-Level Process Locking**, **Persistent SQLite Audit Ledger**, **Telemetry Token Tracking**, **Adaptive Strategic Framework Selection**, and a **Real Quality Gate Self-Correction Loop**.

---

## 🏛️ Why Enterprise-Grade (Not Just Another PoC)?

| Aspect | Standard Proof of Concept (PoC) | **Market Scout (Enterprise Grade)** |
| :--- | :--- | :--- |
| **Concurrency & Locking** | Concurrent cronjobs collide and hang the host | **OS-Level POSIX File Lock (`.market_scout.lock`)** ensures safe, single-instance execution |
| **Audit & History** | Random markdown files scattered across folders | **Persistent SQLite Ledger (`market_scout_ledger.db`)** records every run UUID, audit score, token usage, and latency |
| **Data Contracts** | Unvalidated free-text passing between agents | **Pydantic Data Contracts** validate matrix structures and mathematical calculations |
| **Anti-Bot / Abuse** | Burst-firing requests trigger IP bans | **Polite Randomized Jitter** (`2.5s - 5.5s` search + pre-call LLM delays) mimics human research behavior |
| **Observability** | Silent failures on cron execution | **Crash Diagnostic Dumps (`CRASH_*.log`)** + CLI `doctor` & `history` for deep system health inspection |
| **Distribution Ready** | Output stops at raw analysis | **Showoff Distribution Kit** generates ready-to-post viral threads for X (Twitter) and executive LinkedIn posts |

---

## 🌟 System Architecture

```
      [ ⏰ Linux Cronjob / Trigger ]
                    │
                    ▼
     ┌─────────────────────────────┐
     │  🔒 OS-Level Process Lock   │ ── (If a previous run is active: Exit 0 safely)
     └──────────────┬──────────────┘
                    │
                    ▼
     ┌─────────────────────────────┐
     │  📡 AGENT 1: THE SCOUT      │ ── (10 Search Vectors + Randomized Polite Jitter 2.5s-5.5s)
     └──────────────┬──────────────┘
                    │ (High-Signal Data Packet + Provenance Metadata)
                    ▼
     ┌─────────────────────────────┐
     │  🧠 AGENT 2: THE ANALYST    │ ── (Gap Matrix + Adaptive Situational Lens: EREC / Price Parity / PESTEL / Pain Score)
     └──────────────┬──────────────┘
                    │ (Draft Intelligence Report)
                    ▼
┌──────────────────────────────────────────────────┐
│  ⚖️ AGENT 3: THE CRITIC (Quality Gate)           │
│  • Inspects accuracy & computes audit score (1-10)│
│  • SCORE < 7: Reject & Analyst revises (Max 2x) ─┤
│  • SCORE >= 7: Approved → Compiles ICE Plan & Kit│
└───────────────────┬──────────────────────────────┘
                    │
                    ▼
     ┌─────────────────────────────┐
     │  💾 SQLite Audit Ledger     │ ── (Persists Run UUID, Scores, Token Usage, Latency)
     │  📄 Markdown Report (.md)   │ ── (Saved to reports/)
     │  📢 Showoff Distribution Kit│ ── (Ready-to-publish X / LinkedIn Thread Sequences)
     │  🔔 Enterprise Webhook      │ ── (Optional Discord / Slack Block Kit notifications)
     └─────────────────────────────┘
```

---

## 🛠️ Complete CLI Toolkit

All commands are executed using **`uv`**:

### 1. System Health Diagnostics (`doctor`)
Verifies Python version, SQLite connection, concurrency lock status, OpenRouter API key, and search engine latency before scheduling cronjobs:
```bash
uv run market-scout doctor
```

### 2. Historical Execution Ledger (`history`)
Inspects previous research runs, audit quality scores, and cumulative token consumption:
```bash
uv run market-scout history
```

### 3. Run Autonomous Research Cycle (`run`)
```bash
# Uses settings from config.yaml
uv run market-scout run

# Override niche directly from CLI
uv run market-scout run --niche "B2B SaaS HRIS for Manufacturing Enterprises"

# Target distribution platform (X / Twitter, LinkedIn) to generate viral distribution kits
uv run market-scout run --niche "AI Code Review Tool" --platform x
```

### 4. Cronjob Setup Helper (`cron-help`)
```bash
uv run market-scout cron-help
```

---

## ⚙️ Environment & Model Configuration ([`.env`](.env.example))

Customize models per agent and prioritize OpenRouter hosters directly via `.env` without modifying code:

```env
# 1. API Key
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxx

# 2. Per-Agent Model Allocation
DEFAULT_LLM_MODEL=deepseek/deepseek-chat
SCOUT_LLM_MODEL=deepseek/deepseek-chat             # Token-efficient & fast
ANALYST_LLM_MODEL=deepseek/deepseek-chat           # Sharp analytical reasoning
CRITIC_LLM_MODEL=deepseek/deepseek-chat            # Rigorous audit & evaluation

# 3. OpenRouter Hoster Priority (Comma-separated)
OPENROUTER_PROVIDERS=Anthropic,Together,DeepInfra
```

---

## ⚙️ Market & Target Configuration ([`config.yaml`](config.yaml))

```yaml
market:
  niche: "AI Marketing & Content Automation Tools"
  target_audience: "" # Optional (inferred dynamically by AI if omitted)
  competitors: []     # Optional (discovered dynamically by AI if omitted)
  keywords: []        # Optional (formulated dynamically by AI if omitted)
  geography: "Global"
  platform: "x"        # Distribution target: "x" (Twitter) | "linkedin" | "general"

llm:
  provider: "openrouter"
  hoster_base_url: "https://openrouter.ai/api/v1"
  api_key_env: "OPENROUTER_API_KEY"
  default_model: "deepseek/deepseek-chat"
  agent_models:
    scout: "deepseek/deepseek-chat"
    analyst: "deepseek/deepseek-chat"
    critic: "deepseek/deepseek-chat"

search:
  enabled: true
  engine: "auto" # auto | tavily | duckduckgo | mock
  max_queries: 10
  max_results_per_query: 6
  min_delay_seconds: 2.5
  max_delay_seconds: 5.5
```

---

## ⏰ Production Cronjob Setup

Run `crontab -e` and register a recurring schedule:
```cron
# Execute every Monday at 08:00 AM
0 8 * * 1 cd /path/to/market-scout && uv run market-scout run >> cron.log 2>&1
```
