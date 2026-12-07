"""Shared system diagnostics runner for CLI doctor and Web UI."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from ..config import AppConfig
from ..db.ledger import ResearchLedger
from ..tools.search import SearchTool
from ..utils.lock import ProcessLock


def run_diagnostics(config: AppConfig) -> Dict[str, Any]:
    """Inspect Python, SQLite ledger, lock, Direct LLM key, Exa/Tavily keys, and search connectivity."""
    checks: List[Dict[str, Any]] = []
    recommendations: List[str] = []

    # 1. Python version
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    is_py_ok = sys.version_info >= (3, 12)
    checks.append({
        "id": "python",
        "name": "Python Environment",
        "detail": f"v{py_ver} (>=3.12 required)",
        "passed": is_py_ok,
        "level": "pass" if is_py_ok else "fail",
    })

    # 2. SQLite ledger
    reports_dir = Path(config.output.reports_dir)
    db_path = reports_dir / "market_scout_ledger.db"
    try:
        ResearchLedger(db_path=db_path)
        db_ok = True
        db_detail = f"Ready ({db_path})"
    except Exception as exc:
        db_ok = False
        db_detail = f"Failed: {exc}"
    checks.append({
        "id": "ledger",
        "name": "SQLite Audit Ledger",
        "detail": db_detail,
        "passed": db_ok,
        "level": "pass" if db_ok else "fail",
    })

    # 3. Process concurrency lock
    lock_file = Path(".market_scout.lock")
    lock = ProcessLock(lock_file)
    can_lock = lock.acquire()
    if can_lock:
        lock.release()
        lock_detail = "Available (No active run locking workspace)"
        lock_ok = True
    else:
        lock_detail = "LOCKED (Another Market Scout process is active)"
        lock_ok = False
    checks.append({
        "id": "lock",
        "name": "Process Concurrency Lock",
        "detail": lock_detail,
        "passed": lock_ok,
        "level": "pass" if lock_ok else "fail",
    })

    # 4. Direct LLM API key (OpenCode Go / OpenRouter / OpenAI / local Ollama)
    key = config.llm.get_api_key()
    base_url = config.llm.get_effective_base_url()
    is_local_llm = "localhost" in base_url or "127.0.0.1" in base_url
    has_key = bool(key and len(key) > 5 and "your_" not in key)

    if is_local_llm:
        llm_detail = f"Local hoster ({base_url})"
        llm_ok = True
        llm_level = "pass"
    elif has_key:
        llm_detail = f"Key detected for {config.llm.provider} ({base_url})"
        llm_ok = True
        llm_level = "pass"
    else:
        llm_detail = f"Missing {config.llm.api_key_env} in .env / environment"
        llm_ok = False
        llm_level = "fail"
        recommendations.append(f"Set {config.llm.api_key_env} in .env for {config.llm.provider}.")

    checks.append({
        "id": "llm",
        "name": f"Direct LLM ({config.llm.provider})",
        "detail": llm_detail,
        "passed": llm_ok,
        "level": llm_level,
    })

    # 5. Exa AI & Tavily AI keys
    exa_key = config.search.get_exa_api_key()
    has_exa = bool(exa_key and len(exa_key) > 5)
    checks.append({
        "id": "exa",
        "name": "Exa AI Key",
        "detail": "Key detected ($10/mo free semantic search + contents)" if has_exa else "Not set (Recommended: add EXA_API_KEY in .env)",
        "passed": True,
        "level": "pass" if has_exa else "info",
    })

    tavily_key = config.search.get_tavily_api_key()
    has_tavily = bool(tavily_key and len(tavily_key) > 5)
    checks.append({
        "id": "tavily",
        "name": "Tavily AI Key",
        "detail": "Key detected (1,000/mo free search + URL extract)" if has_tavily else "Not set (Optional: add TAVILY_API_KEY in .env)",
        "passed": True,
        "level": "pass" if has_tavily else "info",
    })

    serper_key = config.search.get_serper_api_key()
    has_serper = bool(serper_key and len(serper_key) > 5)
    checks.append({
        "id": "serper",
        "name": "Serper Maps Key",
        "detail": "Key detected (Google Maps + Search for local clients)" if has_serper else "Not set (Optional: add SERPER_API_KEY for local Google Maps leads)",
        "passed": True,
        "level": "pass" if has_serper else "info",
    })

    # 6. SearchTool connectivity check
    engine = config.search.get_effective_engine()
    try:
        st = SearchTool(
            engine=engine,
            max_results=1,
            tavily_api_key=tavily_key,
            exa_api_key=exa_key,
            serper_api_key=serper_key,
            exa_search_type=config.search.exa_search_type,
            tavily_search_depth=config.search.tavily_search_depth,
        )
        t0 = time.time()
        results, err = st._search_single("market research software trends")
        latency = time.time() - t0
        search_ok = bool(results and not err)
        if search_ok:
            agentic_suffix = " · Agentic Tool-Calling ON" if (config.search.direct_agentic and engine in {"exa", "tavily", "exa+tavily"}) else ""
            search_detail = f"Engine: {engine.upper()} ({latency:.2f}s latency){agentic_suffix}"
            search_level = "pass"
            search_passed = True
        else:
            if "ioh.co.id" in err:
                base_msg = "ISP blocked DuckDuckGo (*.ioh.co.id)"
            else:
                base_msg = err[:70] or "No results"
            search_detail = f"Failed ({engine}): {base_msg}"
            search_level = "fail"
            search_passed = False
            recommendations.append("Set EXA_API_KEY and/or TAVILY_API_KEY in .env for fast, reliable search.")
    except Exception as exc:
        search_passed = False
        search_level = "fail"
        search_detail = f"Error ({engine}): {str(exc)[:60]}"

    checks.append({
        "id": "search_engine",
        "name": f"Search Engine ({engine.upper()})",
        "detail": search_detail,
        "passed": search_passed,
        "level": search_level,
    })

    all_passed = all(c["passed"] for c in checks)
    return {
        "all_passed": all_passed,
        "workflow_mode": "direct",
        "llm_provider": config.llm.provider,
        "search_engine": engine,
        "checks": checks,
        "recommendations": recommendations,
    }
