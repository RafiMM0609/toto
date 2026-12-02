"""Shared system diagnostics runner for CLI doctor and Web UI."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from ..acp.client import OpenCodeACPClient
from ..config import ACP_PROVIDERS, ACPConfig, AppConfig
from ..db.ledger import ResearchLedger
from ..tools.search import SearchTool
from ..utils.lock import ProcessLock


PROVIDER_SETUP = {
    "opencode": ("https://opencode.ai/docs/", "opencode auth login"),
    "agy": ("https://antigravity.google/", "agy acp --login"),
    "codex": ("https://github.com/openai/codex", "codex login"),
}


def detect_scout_providers(config: ACPConfig) -> list[dict[str, Any]]:
    providers = []
    for provider, preset in ACP_PROVIDERS.items():
        selected = config.model_copy(deep=True)
        selected.select_for_run(provider=provider)
        executable = OpenCodeACPClient(selected).discover()
        providers.append({
            "id": provider,
            "label": preset[0],
            "installed": executable is not None,
            "transport": executable.transport if executable else None,
        })
    return providers


def run_diagnostics(config: AppConfig, *, check_search: bool = False) -> Dict[str, Any]:
    """Inspect Python, SQLite ledger, lock, OpenCode ACP, LLM key, and search engines."""
    checks: List[Dict[str, Any]] = []
    recommendations: List[str] = []
    workflow_mode = config.acp.get_effective_workflow_mode()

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

    providers = detect_scout_providers(config.acp)
    checks.append({
        "id": "scout_providers",
        "name": "Scout CLI Detection",
        "detail": " · ".join(f"{p['label']} {'detected' if p['installed'] else 'missing'}" for p in providers),
        "passed": True,
        "level": "info",
    })

    # 4. Probe the selected provider.
    acp_client = OpenCodeACPClient(config.acp)
    provider = config.acp.get_effective_provider()
    provider_label = config.acp.get_provider_label()
    install, login = PROVIDER_SETUP[provider]
    acp_probe = acp_client.probe(timeout_seconds=15.0)
    acp_probe.update(provider=provider, provider_label=provider_label)
    acp_needed = workflow_mode in {"hybrid", "all_acp"}
    can_fallback = workflow_mode != "all_acp" and config.acp.fallback_to_search_tool
    if acp_probe.get("available"):
        models_count = len(acp_probe.get("available_models") or [])
        default_model = acp_probe.get("default_model") or "auto"
        acp_detail = f"{acp_probe.get('agent_name', provider_label)} v{acp_probe.get('agent_version', '?')}"
        if acp_probe.get("transport") == "acp":
            acp_detail += f" | Default: {default_model} ({models_count} models)"
        acp_passed = True
        acp_level = "pass"
    else:
        err = acp_probe.get("error", "Unavailable")
        acp_detail = f"{'Executable found; session unavailable' if acp_probe.get('installed') else 'Executable missing'} — {err}"
        acp_passed = not acp_needed or can_fallback
        acp_level = "warn" if acp_passed else "fail"
        if acp_needed:
            recommendations.append(f"Set up {provider_label} ({install}), then authenticate with `{login}`.")

    checks.append({
        "id": "acp",
        "name": f"{provider_label} {'CLI' if acp_probe.get('transport') == 'cli' else 'ACP'} ({workflow_mode})",
        "detail": acp_detail,
        "passed": acp_passed,
        "level": acp_level,
    })

    live_detail = "Run a live search test to confirm authentication and web access."
    live_level = "info"
    live_ok = True
    if check_search and acp_probe["available"]:
        try:
            result = acp_client.run_prompt(
                "Use native public web search once to find the official Python downloads page. "
                "Do not run commands or read local files. Return the source URL.",
                model=config.acp.get_model_for_role("scout"),
                timeout_seconds=45.0,
            )
            completed = any(tool.kind == "search" and tool.status == "completed" for tool in result.tool_calls)
            if completed and "https://www.python.org/downloads" in result.text:
                live_detail = "Authentication and native web search succeeded."
                live_level = "pass"
            else:
                live_detail = "The provider replied, but a completed search with the expected source was not observed."
        except Exception as exc:
            live_detail = f"Live check failed: {str(exc)[:200]}"
            recommendations.append(f"Check {provider_label} credentials with `{login}` and retry.")
        if live_level != "pass":
            live_ok = not acp_needed or can_fallback
            live_level = "warn" if live_ok else "fail"
    elif check_search:
        live_detail = "The selected provider must start before testing authentication and search."

    acp_probe["search_status"] = live_level
    checks.append({
        "id": "acp_search",
        "name": f"{provider_label} Login & Live Search",
        "detail": live_detail,
        "passed": live_ok,
        "level": live_level,
    })

    # 5. Direct LLM API key (needed in hybrid & direct unless local Ollama)
    key = config.llm.get_api_key()
    base_url = config.llm.get_effective_base_url()
    is_local_llm = "localhost" in base_url or "127.0.0.1" in base_url
    has_key = bool(key and len(key) > 5)
    needs_direct_llm = workflow_mode in {"hybrid", "direct"}

    if is_local_llm:
        llm_detail = f"Local hoster ({base_url})"
        llm_ok = True
        llm_level = "pass"
    elif has_key:
        llm_detail = f"Key detected for {config.llm.provider}"
        llm_ok = True
        llm_level = "pass"
    elif not needs_direct_llm:
        llm_detail = "Not set (Optional in all_acp mode)"
        llm_ok = True
        llm_level = "info"
    else:
        llm_detail = f"Missing {config.llm.api_key_env} in .env / environment"
        llm_ok = False
        llm_level = "fail"
        recommendations.append(f"Set {config.llm.api_key_env} in .env (or switch workflow_mode to all_acp).")

    checks.append({
        "id": "openrouter",
        "name": f"Direct LLM ({config.llm.provider})",
        "detail": llm_detail,
        "passed": llm_ok,
        "level": llm_level,
    })

    # 6. Exa AI & Tavily keys (for fast Direct Agentic search & fallback)
    exa_key = config.search.get_exa_api_key()
    has_exa = bool(exa_key and len(exa_key) > 5)
    checks.append({
        "id": "exa",
        "name": "Exa AI Key (Direct/Fallback)",
        "detail": "Key detected ($10/mo free semantic search + contents)" if has_exa else "Not set (Optional; add EXA_API_KEY for fast Direct Agentic search)",
        "passed": True,
        "level": "pass" if has_exa else "info",
    })

    tavily_key = config.search.get_tavily_api_key()
    has_tavily = bool(tavily_key and len(tavily_key) > 5)
    tavily_detail = (
        "Key detected (search + URL extract)"
        if has_tavily
        else "Not set (DuckDuckGo fallback if Exa is also unset)"
    )
    checks.append({
        "id": "tavily",
        "name": "Tavily AI Key (Direct/Fallback)",
        "detail": tavily_detail,
        "passed": True,
        "level": "pass" if has_tavily else "info",
    })

    # 7. SearchTool connectivity check
    engine = config.search.get_effective_engine()
    acp_primary_ok = acp_needed and bool(acp_probe.get("available")) and (not check_search or live_level == "pass")
    try:
        st = SearchTool(
            engine=engine,
            max_results=1,
            tavily_api_key=tavily_key,
            exa_api_key=exa_key,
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
            if acp_primary_ok:
                search_detail = f"{base_msg} (optional fallback; ACP primary)"
                search_level = "warn"
                search_passed = True
            else:
                search_detail = f"Failed ({engine}): {base_msg}"
                search_level = "fail"
                search_passed = False
                recommendations.append("Set EXA_API_KEY and/or TAVILY_API_KEY in .env for fast, reliable search.")
    except Exception as exc:
        search_passed = acp_primary_ok
        search_level = "warn" if search_passed else "fail"
        search_detail = f"Error ({engine}): {str(exc)[:60]}"

    checks.append({
        "id": "search_engine",
        "name": f"SearchTool ({engine.upper()})",
        "detail": search_detail,
        "passed": search_passed,
        "level": search_level,
    })

    all_passed = all(c["passed"] for c in checks)
    return {
        "all_passed": all_passed,
        "workflow_mode": workflow_mode,
        "checks": checks,
        "acp_probe": acp_probe,
        "providers": providers,
        "recommendations": recommendations,
    }
