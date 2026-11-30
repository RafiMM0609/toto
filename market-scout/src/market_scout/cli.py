"""Enterprise Command Line Interface for Market Scout with Hybrid ACP, Doctor, History, and Web UI."""

import argparse
import sys
from pathlib import Path
from rich.console import Console

from .config import ACP_PROVIDERS, load_config
from .db.ledger import ResearchLedger
from .llm.client import UniversalLLMClient
from .pipeline import MarketScoutPipeline
from .ui.diagnostics import run_diagnostics
from .ui.terminal import render_doctor_view, render_history_view
from .ui.web import launch_web_ui

console = Console()


def cmd_run(args: argparse.Namespace) -> None:
    """Run market scout research cycle with dynamic competitor resolution and workflow mode overrides."""
    config = load_config(args.config)
    if args.niche:
        config.market.niche = args.niche
        if not getattr(args, "competitors", None):
            config.market.competitors = []

    if getattr(args, "competitors", None):
        config.market.competitors = [c.strip() for c in args.competitors.split(",") if c.strip()]

    if getattr(args, "geography", None):
        config.market.geography = args.geography

    if getattr(args, "platform", None):
        config.market.platform = args.platform

    config.acp.select_for_run(
        provider=getattr(args, "scout_provider", None) or "",
        model=getattr(args, "acp_model", None) or "",
        mode=getattr(args, "mode", None) or "",
    )

    pipeline = MarketScoutPipeline(config)
    pipeline.run()


def cmd_history(args: argparse.Namespace) -> None:
    """Query and display historical runs and KPI summary from the persistent SQLite ledger."""
    cfg = load_config(getattr(args, "config", None))
    ledger = ResearchLedger(reports_dir=Path(cfg.output.reports_dir))
    runs = ledger.get_recent_runs(limit=args.limit)
    stats = ledger.get_summary_stats()
    render_history_view(console=console, runs=runs, stats=stats)


def cmd_doctor(args: argparse.Namespace) -> None:
    """Comprehensive environment, OpenCode ACP, LLM, and search engine diagnostic check."""
    cfg = load_config(args.config)
    cfg.acp.select_for_run(provider=args.scout_provider or "", model=args.acp_model or "")
    report = run_diagnostics(cfg, check_search=args.check_search)
    render_doctor_view(console=console, report=report)


def cmd_test_llm(args: argparse.Namespace) -> None:
    """Validate connection to LLM provider, hoster, per-agent models, and provider routing."""
    config = load_config(args.config)
    console.print("[bold cyan]Testing LLM connection & Per-Agent Configuration...[/bold cyan]")
    console.print(f"Workflow Mode : [yellow]{config.acp.get_effective_workflow_mode().upper()}[/yellow]")
    console.print(f"Provider      : [yellow]{config.llm.provider}[/yellow]")
    console.print(f"Host          : [yellow]{config.llm.get_effective_base_url()}[/yellow]")

    api_key = config.llm.get_api_key()
    masked_key = f"{api_key[:6]}...{api_key[-4:]}" if len(api_key) > 10 else ("(None or empty)" if not api_key else "****")
    console.print(f"API Key       : [yellow]{masked_key}[/yellow]")

    console.print("\n[bold]Configured Models per Agent:[/bold]")
    console.print(f"  • Global Default : [magenta]{config.llm.default_model}[/magenta]")
    scout_model = config.acp.get_model_for_role("scout") or f"{config.acp.get_provider_label()} default (ACP)"
    console.print(f"  • Scout Agent    : [cyan]{scout_model if config.acp.uses_acp_for('scout') else config.llm.get_model_for_agent('scout')}[/cyan]")
    console.print(f"  • Analyst Agent  : [blue]{config.llm.get_model_for_agent('analyst')}[/blue]")
    console.print(f"  • Critic Agent   : [green]{config.llm.get_model_for_agent('critic')}[/green]")

    providers = config.llm.get_openrouter_providers()
    if providers:
        console.print(f"  • OpenRouter Hosters Priority : [yellow]{', '.join(providers)}[/yellow]")
    else:
        console.print("  • OpenRouter Hosters Priority : [dim]Auto (Default OpenRouter routing)[/dim]")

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


def cmd_ui(args: argparse.Namespace) -> None:
    """Start the local Market Scout Web Dashboard UI."""
    launch_web_ui(
        config_path=args.config,
        host=args.host,
        port=args.port,
        open_browser=not args.no_open,
    )


def cmd_cron_help(args: argparse.Namespace) -> None:
    """Print cronjob setup recommendations and crontab lines."""
    from rich.table import Table

    current_dir = Path.cwd().resolve()

    console.print("\n[bold cyan]=== ⏰ Automated Cronjob Setup Guide for Market Scout ===[/bold cyan]\n")
    console.print("Run this command in your terminal to edit crontab:")
    console.print("  [bold green]crontab -e[/bold green]\n")

    table = Table(title="Enterprise Cronjob Schedule Presets")
    table.add_column("Frequency", style="yellow")
    table.add_column("Crontab Syntax", style="bold green")
    table.add_column("Description", style="white")

    table.add_row(
        "Every Monday at 08:00 AM (Recommended)",
        f"0 8 * * 1 cd {current_dir} && uv run market-scout run >> cron.log 2>&1",
        "Ideal for weekly executive summaries before Monday kickoff meetings.",
    )
    table.add_row(
        "Daily at 07:00 AM",
        f"0 7 * * * cd {current_dir} && uv run market-scout run >> cron.log 2>&1",
        "Best for fast-moving niches (AI, Crypto, E-commerce).",
    )
    table.add_row(
        "Every 3 Days at 09:00 AM",
        f"0 9 */3 * * cd {current_dir} && uv run market-scout run >> cron.log 2>&1",
        "Token-efficient while keeping competitive intelligence fresh.",
    )

    console.print(table)
    console.print("\n[italic]Upon cron completion, research reports are automatically saved to:[/italic]")
    console.print(f"[bold underline]{current_dir / 'reports'}[/bold underline]\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="market-scout",
        description="Enterprise Autonomous 3-Agent Market Research and Competitive Intelligence System",
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Available subcommands")

    # run command
    run_parser = subparsers.add_parser("run", help="Execute full autonomous market research cycle")
    run_parser.add_argument("--config", "-c", type=str, default="config.yaml", help="Path to config.yaml")
    run_parser.add_argument("--niche", "-n", type=str, default=None, help="Override target niche")
    run_parser.add_argument(
        "--competitors", "-comp", type=str, default=None,
        help="Comma-separated competitors (e.g. 'Money Lover, Spendee, Finku'). If omitted with --niche, Scout auto-discovers them!",
    )
    run_parser.add_argument(
        "--geography", "--geo", type=str, default=None,
        help="Target market geography (e.g. 'Global', 'US', 'Southeast Asia', 'Indonesia')",
    )
    run_parser.add_argument(
        "--platform", "-p", type=str, default=None,
        help="Target showoff / distribution platform: 'x' (Twitter), 'linkedin', or 'general'",
    )
    run_parser.add_argument(
        "--mode", "-m", type=str, choices=["hybrid", "all_acp", "direct"], default=None,
        help="Workflow execution mode: 'hybrid' (ACP Scout + direct API), 'all_acp', or 'direct'",
    )

    # ui command
    ui_parser = subparsers.add_parser("ui", help="Launch local Web Dashboard UI")
    ui_parser.add_argument("--config", "-c", type=str, default="config.yaml", help="Path to config.yaml")
    ui_parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ui_parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    ui_parser.add_argument("--no-open", action="store_true", help="Do not automatically open a web browser")

    # history command
    hist_parser = subparsers.add_parser("history", help="View historical execution ledger and quality scores")
    hist_parser.add_argument("--config", "-c", type=str, default=None, help="Path to config.yaml")
    hist_parser.add_argument("--limit", "-l", type=int, default=15, help="Number of recent runs to show")

    # doctor command
    doc_parser = subparsers.add_parser("doctor", help="Run comprehensive health check on environment and connections")
    for subparser in (run_parser, doc_parser):
        subparser.add_argument("--scout-provider", choices=ACP_PROVIDERS, help="Choose an ACP provider for this invocation")
        subparser.add_argument("--acp-model", help="Override the Scout model ID for the selected ACP provider")
    doc_parser.add_argument("--check-search", action="store_true", help="Send a live prompt to verify Scout login and web search")
    doc_parser.add_argument("--config", "-c", type=str, default="config.yaml", help="Path to config.yaml")

    # test-llm command
    test_parser = subparsers.add_parser("test-llm", help="Test configured LLM provider, host, and model")
    test_parser.add_argument("--config", "-c", type=str, default="config.yaml", help="Path to config.yaml")

    # cron-help command
    subparsers.add_parser("cron-help", help="Display ready-to-use cronjob configurations")

    args = parser.parse_args()

    if args.subcommand == "run":
        cmd_run(args)
    elif args.subcommand == "ui":
        cmd_ui(args)
    elif args.subcommand == "history":
        cmd_history(args)
    elif args.subcommand == "doctor":
        cmd_doctor(args)
    elif args.subcommand == "test-llm":
        cmd_test_llm(args)
    elif args.subcommand == "cron-help":
        cmd_cron_help(args)
    else:
        cmd_run(
            argparse.Namespace(
                config="config.yaml",
                niche=None,
                competitors=None,
                geography=None,
                platform=None,
                mode=None,
                acp_model=None,
            )
        )


if __name__ == "__main__":
    main()
