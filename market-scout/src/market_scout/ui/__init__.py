"""Terminal and Web UI components for Market Scout."""

from .diagnostics import run_diagnostics
from .terminal import TerminalDashboard, render_doctor_view, render_history_view

__all__ = [
    "TerminalDashboard",
    "render_doctor_view",
    "render_history_view",
    "run_diagnostics",
]
