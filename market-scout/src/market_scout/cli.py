"""Enterprise Command Line Interface for Market Scout with Doctor, History, and Telemetry."""

import argparse
import sys
import os
import time
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from .config import load_config
from .llm.client import UniversalLLMClient
from .pipeline import MarketScoutPipeline
from .db.ledger import ResearchLedger
from .utils.lock import ProcessLock

console = Console()


def cmd_run(args: argparse.Namespace) -> None:
    """Run market scout research cycle with dynamic competitor resolution."""
    config = load_config(args.config)
    if args.niche:
        config.market.niche = args.niche
        # When overriding niche via CLI without explicit competitors, reset competitors
        # so that The Scout dynamically auto-discovers real competitors for the new niche!
        if not getattr(args, "competitors", None):
            config.market.competitors = []

    if getattr(args, "competitors", None):
        config.market.competitors = [c.strip() for c in args.competitors.split(",") if c.strip()]

    if getattr(args, "geography", None):
        config.market.geography = args.geography

    if getattr(args, "platform", None):
        config.market.platform = args.platform

    pipeline = MarketScoutPipeline(config)
    pipeline.run()


def cmd_history(args: argparse.Namespace) -> None:
    """Query and display historical runs recorded in the persistent SQLite ledger."""
    ledger = ResearchLedger()
    runs = ledger.get_recent_runs(limit=args.limit)

    if not runs:
        console.print("[yellow]No historical research runs found in ledger.[/yellow]")
        return

    table = Table(title=f"📊 Market Scout Execution Ledger (Last {len(runs)} Runs)")
    table.add_column("Run ID", style="dim", width=8)
    table.add_column("Started At", style="white")
    table.add_column("Status", style="bold")
    table.add_column("Audit Score", style="yellow")
    table.add_column("Live Queries", style="cyan")
    table.add_column("Delays", style="dim")
    table.add_column("Tokens", style="magenta")
    table.add_column("Revisions", style="blue")
    table.add_column("Report File", style="green")

    for r in runs:
        status_style = "green" if r["status"] == "SUCCESS" else ("red" if r["status"] == "FAILED" else "yellow")
        status_text = f"[{status_style}]{r['status']}[/{status_style}]"
        score_text = f"{r['audit_score']}/10" if r["status"] == "SUCCESS" else "-"
        queries_text = f"{r['queries_successful']}/{r['queries_attempted']}"
        delay_text = f"{r['total_delay_seconds']:.1f}s"
        tokens_text = f"{r['total_tokens']:,}" if r["total_tokens"] else "-"
        filename = Path(r["report_path"]).name if r["report_path"] else (r["error_message"][:20] if r["error_message"] else "-")

        table.add_row(
            str(r["id"]),
            r["started_at"].replace("T", " ")[:19],
            status_text,
            score_text,
            queries_text,
            delay_text,
            tokens_text,
            str(r["revisions_count"]),
            filename,
        )

    console.print(table)


def cmd_doctor(args: argparse.Namespace) -> None:
    """Comprehensive environment, dependencies, and connectivity health check."""
    console.print(Panel("[bold cyan]Market Scout System Diagnostic & Health Check[/bold cyan]", border_style="cyan"))

    checks = []

    # 1. Python Environment Check
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    is_py_ok = sys.version_info >= (3, 11)
    checks.append(("Python Version", f"v{py_ver} (>=3.11 required)", is_py_ok))

    # 2. Workspace & SQLite DB Check
    db_path = Path("reports/market_scout_ledger.db")
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        ledger = ResearchLedger()
        db_ok = True
        db_info = f"Ready ({db_path})"
    except Exception as e:
        db_ok = False
        db_info = f"Failed: {e}"
    checks.append(("SQLite Audit Ledger", db_info, db_ok))

    # 3. Concurrency Lock Check
    lock_file = Path(".market_scout.lock")
    lock = ProcessLock(lock_file)
    can_lock = lock.acquire()
    if can_lock:
        lock.release()
        lock_status = "Available (No active processes)"
        lock_ok = True
    else:
        lock_status = "LOCKED (Another instance active)"
        lock_ok = False
    checks.append(("Process Concurrency Lock", lock_status, lock_ok))

    # 4. Config & OpenRouter API Key
    try:
        cfg = load_config(args.config)
        key = cfg.llm.get_api_key()
        has_key = bool(key and len(key) > 5)
        key_masked = f"{key[:7]}...{key[-4:]}" if has_key else "Missing in .env / config"
        checks.append(("OpenRouter API Key", f"Detected ({key_masked})", has_key))
    except Exception as e:
        checks.append(("Config File", f"Error parsing: {e}", False))

    # 5. Search Engine & Tavily Key Check
    try:
        tavily_key = cfg.search.get_tavily_api_key()
        has_tavily = bool(tavily_key and len(tavily_key) > 5)
        tavily_masked = f"{tavily_key[:7]}...{tavily_key[-4:]}" if has_tavily else "Not set (Using DuckDuckGo fallback)"
        checks.append(("Tavily AI Key (Recommended)", tavily_masked, True))

        engine = cfg.search.get_effective_engine()
        from .tools.search import SearchTool
        st = SearchTool(
            engine=engine,
            max_results=1,
            tavily_api_key=tavily_key,
        )
        t0 = time.time()
        results, err = st._search_single("test health query")
        latency = time.time() - t0
        search_ok = bool(results and not err)

        if "ioh.co.id" in err:
            search_info = "ISP blocked DDG (*.ioh.co.id). Add TAVILY_API_KEY to fix."
        elif search_ok:
            search_info = f"Engine: {engine.upper()} ({latency:.2f}s latency)"
        else:
            search_info = f"Failed ({engine}): {err[:45]}"

        checks.append((f"Active Search Engine ({engine.upper()})", search_info, search_ok))
    except Exception as e:
        checks.append(("Search Engine", f"Import/Execution error: {e}", False))

    # Display results table
    table = Table(title="Diagnostic Health Report")
    table.add_column("Subsystem", style="white")
    table.add_column("Status Details", style="dim")
    table.add_column("Result", style="bold")

    all_passed = True
    for name, detail, passed in checks:
        if not passed:
            all_passed = False
        result_str = "[bold green]PASS[/bold green]" if passed else "[bold red]FAIL[/bold red]"
        table.add_row(name, detail, result_str)

    console.print(table)
    if all_passed:
        console.print("\n[bold green]✓ All systems operational! Market Scout is ready for enterprise production.[/bold green]\n")
    else:
        console.print("\n[bold red]✗ Some checks failed. Review details above before scheduling cronjobs.[/bold red]\n")


def cmd_test_llm(args: argparse.Namespace) -> None:
    """Validate connection to LLM provider, hoster, per-agent models, and provider routing."""
    config = load_config(args.config)
    console.print(f"[bold cyan]Testing LLM connection & Per-Agent Configuration...[/bold cyan]")
    console.print(f"Provider: [yellow]{config.llm.provider}[/yellow]")
    console.print(f"Host: [yellow]{config.llm.get_effective_base_url()}[/yellow]")
    
    api_key = config.llm.get_api_key()
    masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else ("(None or empty)" if not api_key else "****")
    console.print(f"API Key: [yellow]{masked_key}[/yellow]")

    # Display configured models per agent
    console.print("\n[bold]Configured Models per Agent:[/bold]")
    console.print(f"  • Global Default : [magenta]{config.llm.default_model}[/magenta]")
    console.print(f"  • Scout Agent    : [cyan]{config.llm.get_model_for_agent('scout')}[/cyan]")
    console.print(f"  • Analyst Agent  : [blue]{config.llm.get_model_for_agent('analyst')}[/blue]")
    console.print(f"  • Critic Agent   : [green]{config.llm.get_model_for_agent('critic')}[/green]")

    # Display OpenRouter Hosters / Providers
    providers = config.llm.get_openrouter_providers()
    if providers:
        console.print(f"  • OpenRouter Hosters Priority : [yellow]{', '.join(providers)}[/yellow]")
    else:
        console.print(f"  • OpenRouter Hosters Priority : [dim]Auto (Default OpenRouter routing)[/dim]")

    console.print()
    client = UniversalLLMClient(config.llm)
    try:
        response = client.generate(
            prompt="Hello Market Scout! Respond with a 1-sentence confirmation that the connection is active.",
            system_prompt="You are a helpful test responder.",
            temperature=0.1,
            max_tokens=60,
        )
        console.print("\n[bold green]✓ LLM connection successful![/bold green]")
        console.print(f"Response: [italic]{response.strip()}[/italic]\n")
    except Exception as e:
        console.print(f"\n[bold red]✗ Connection test failed:[/bold red] {e}\n")
        sys.exit(1)


def cmd_cron_help(args: argparse.Namespace) -> None:
    """Print cronjob setup recommendations and crontab lines."""
    current_dir = Path.cwd().resolve()

    console.print("\n[bold cyan]=== ⏰ Cara Setup Cronjob Otomatis untuk Market Scout ===[/bold cyan]\n")
    console.print("Jalankan perintah ini di terminal untuk mengedit crontab:")
    console.print("  [bold green]crontab -e[/bold green]\n")

    table = Table(title="Pilihan Jadwal Cronjob Enterprise")
    table.add_column("Frekuensi", style="yellow")
    table.add_column("Sintaks Crontab", style="bold green")
    table.add_column("Keterangan", style="white")

    table.add_row(
        "Setiap Senin jam 08:00 Pagi (Rekomendasi)",
        f"0 8 * * 1 cd {current_dir} && ./market-scout/.bin/uv run market-scout run >> cron.log 2>&1",
        "Cocok untuk executive summary mingguan sebelum kickoff meeting."
    )
    table.add_row(
        "Setiap Hari jam 07:00 Pagi",
        f"0 7 * * * cd {current_dir} && ./market-scout/.bin/uv run market-scout run >> cron.log 2>&1",
        "Cocok untuk niche pergerakan cepat (AI, Crypto, E-commerce)."
    )
    table.add_row(
        "Setiap 3 Hari sekali jam 09:00",
        f"0 9 */3 * * cd {current_dir} && ./market-scout/.bin/uv run market-scout run >> cron.log 2>&1",
        "Sangat hemat token namun tren kompetitor selalu terpantau."
    )

    console.print(table)
    console.print(f"\n[italic]Setiap cronjob selesai, file laporan akan otomatis tersimpan di folder:[/italic]")
    console.print(f"[bold underline]{current_dir / 'reports'}[/bold underline]\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="market-scout",
        description="Enterprise Autonomous 3-Agent Market Research and Competitive Intelligence System"
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Available subcommands")

    # run command
    run_parser = subparsers.add_parser("run", help="Execute full autonomous market research cycle")
    run_parser.add_argument("--config", "-c", type=str, default="config.yaml", help="Path to config.yaml")
    run_parser.add_argument("--niche", "-n", type=str, default=None, help="Override target niche")
    run_parser.add_argument(
        "--competitors", "-comp", type=str, default=None,
        help="Comma-separated competitors (e.g. 'Money Lover, Spendee, Finku'). If omitted with --niche, Scout auto-discovers them!"
    )
    run_parser.add_argument(
        "--geography", "--geo", type=str, default=None,
        help="Target market geography (e.g. 'Global', 'US', 'Southeast Asia', 'Indonesia')"
    )
    run_parser.add_argument(
        "--platform", "-p", type=str, default=None,
        help="Target showoff / distribution platform: 'x' (Twitter), 'linkedin', or 'general'"
    )

    # history command
    hist_parser = subparsers.add_parser("history", help="View historical execution ledger and quality scores")
    hist_parser.add_argument("--limit", "-l", type=int, default=15, help="Number of recent runs to show")

    # doctor command
    doc_parser = subparsers.add_parser("doctor", help="Run comprehensive health check on environment and connections")
    doc_parser.add_argument("--config", "-c", type=str, default="config.yaml", help="Path to config.yaml")

    # test-llm command
    test_parser = subparsers.add_parser("test-llm", help="Test configured LLM provider, host, and model")
    test_parser.add_argument("--config", "-c", type=str, default="config.yaml", help="Path to config.yaml")

    # cron-help command
    subparsers.add_parser("cron-help", help="Display ready-to-use cronjob configurations")

    args = parser.parse_args()

    if args.subcommand == "run":
        cmd_run(args)
    elif args.subcommand == "history":
        cmd_history(args)
    elif args.subcommand == "doctor":
        cmd_doctor(args)
    elif args.subcommand == "test-llm":
        cmd_test_llm(args)
    elif args.subcommand == "cron-help":
        cmd_cron_help(args)
    else:
        # Default behavior when run with no arguments
        cmd_run(argparse.Namespace(config="config.yaml", niche=None))


if __name__ == "__main__":
    main()
