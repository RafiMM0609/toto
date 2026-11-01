# 🛰️ Market Scout (Enterprise Edition)

> **Autonomous 3-Agent Market Intelligence & Competitive Research System**  
> Ditenagai oleh **OpenRouter** dengan arsitektur produksi kelas enterprise: **OS-Level Process Locking**, **Persistent SQLite Audit Ledger**, **Telemetry Token Tracking**, dan **Real Quality Gate Self-Correction Loop**.

---

## 🏛️ Mengapa Ini "Enterprise Grade" (Bukan Sekadar PoC)?

| Aspek | Standard Proof of Concept (PoC) | **Market Scout (Enterprise Grade)** |
| :--- | :--- | :--- |
| **Concurrency & Lock** | Cronjob bertabrakan dan bikin server macet | **OS-Level POSIX File Lock (`.market_scout.lock`)** mencegah duplikasi proses secara aman |
| **Audit & History** | Laporan cuma file teks acak di folder | **Persistent SQLite Ledger (`market_scout_ledger.db`)** mencatat riwayat run, skor audit, token, dan latency |
| **Data Contracts** | Antar-agen cuma saling lempar string bebas | **Pydantic Data Contracts** memvalidasi struktur matriks dan konsistensi matematis |
| **Anti-Bot / Abuse** | Request ditembak cepat $\rightarrow$ IP diblokir | **Randomized Microsecond Jitter** (`2.5s - 5.5s`) meniru perilaku manusia + auto-retry saat rate limit |
| **Observability** | Kalau cronjob gagal, mati diam-diam | **Crash Diagnostics Dump (`CRASH_*.log`)** + CLI `doctor` & `history` untuk inspeksi kesehatan sistem |

---

## 🌟 Arsitektur Sistem

```
      [ ⏰ Linux Cronjob / Trigger ]
                    │
                    ▼
     ┌─────────────────────────────┐
     │  🔒 OS-Level Process Lock   │ ── (Jika run sebelumnya belum selesai: Exit 0 dengan aman)
     └──────────────┬──────────────┘
                    │
                    ▼
     ┌─────────────────────────────┐
     │  📡 AGENT 1: THE SCOUT      │ ── (10 Vektor Pencarian + Jeda Acak Microsecond 2.5s-5.5s)
     └──────────────┬──────────────┘
                    │ (High-Signal Data Packet + Provenance Metadata)
                    ▼
     ┌─────────────────────────────┐
     │  🧠 AGENT 2: THE ANALYST    │ ── (Gap Matrix + Seleksi Matriks Situasional: EREC / Price Parity / PESTEL / Pain Score)
     └──────────────┬──────────────┘
                    │ (Draft Laporan)
                    ▼
┌──────────────────────────────────────────────────┐
│  ⚖️ AGENT 3: THE CRITIC (Quality Gate)           │
│  • Cek akurasi & hitung skor audit (1-10)        │
│  • SKOR < 7: Reject & Analyst revisi (Maks 2x) ──┤
│  • SKOR >= 7: Lolos & susun ICE Action Plan      │
└───────────────────┬──────────────────────────────┘
                    │
                    ▼
     ┌─────────────────────────────┐
     │  💾 SQLite Audit Ledger     │ ── (Catat Run UUID, Skor, Token Usage, Latency)
     │  📄 Markdown Report (.md)   │ ── (Simpan ke reports/)
     │  🔔 Enterprise Webhook      │ ── (Notifikasi Discord / Slack Block Kit)
     └─────────────────────────────┘
```

---

## 🛠️ CLI Toolkit Lengkap

Semua perintah dijalankan menggunakan **`uv`**:

### 1. Diagnostik Kesehatan Sistem (`doctor`)
Memeriksa integritas Python, koneksi SQLite, lock file, API key OpenRouter, dan latency search engine sebelum menjadwalkan cron:
```bash
uv run market-scout doctor
```

### 2. Memantau Riwayat Eksekusi (`history`)
Melihat daftar seluruh riset yang pernah berjalan, skor audit, dan konsumsi token:
```bash
uv run market-scout history
```

### 3. Menjalankan Riset Otonom (`run`)
```bash
# Sesuai config.yaml
uv run market-scout run

# Override niche langsung dari terminal
uv run market-scout run --niche "B2B SaaS HRIS untuk Perusahaan Manufaktur"

# Target platform showoff (X / Twitter, LinkedIn) untuk generate Viral Thread Kit
uv run market-scout run --niche "AI Code Review Tool" --platform x
```

### 4. Bantuan Jadwal Otomatis (`cron-help`)
```bash
uv run market-scout cron-help
```

---

## ⚙️ Konfigurasi Environment & Model ([`.env`](.env.example))

Kamu bisa memilih model LLM untuk setiap agen dan mengatur prioritas hoster OpenRouter langsung lewat file `.env` tanpa perlu mengubah kode:

```env
# 1. API Key
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxx

# 2. Bebas Pilih Model LLM per-Agent
DEFAULT_LLM_MODEL=deepseek/deepseek-chat
SCOUT_LLM_MODEL=deepseek/deepseek-chat             # Super hemat token & cepat
ANALYST_LLM_MODEL=deepseek/deepseek-chat           # Penalaran tajam DeepSeek V3/V4
CRITIC_LLM_MODEL=deepseek/deepseek-chat            # Evaluasi terstruktur & hemat

# 3. Prioritas Hoster di OpenRouter (Split by comma)
# Tentukan hoster mana yang diprioritaskan untuk mengeksekusi model
OPENROUTER_PROVIDERS=Anthropic,Together,DeepInfra
```

---

## ⚙️ Konfigurasi Market & Target ([`config.yaml`](config.yaml))

```yaml
market:
  niche: "AI Marketing & Content Automation Tools"
  target_audience: "Digital Marketer, Agency Owner, & Solo Creator"
  competitors:
    - "Copy.ai"
    - "Jasper.ai"
    - "Writesonic"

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
  engine: "duckduckgo"
  max_queries: 10
  max_results_per_query: 6
  min_delay_seconds: 2.5
  max_delay_seconds: 5.5
```

---

## ⏰ Setup Cronjob Produksi

Jalankan `crontab -e` dan pasang jadwal mingguan:
```cron
# Eksekusi setiap Senin jam 08:00 Pagi
0 8 * * 1 cd /home/anton/Koding/ai/marketing/market-scout && ./market-scout/.bin/uv run market-scout run >> cron.log 2>&1
```
