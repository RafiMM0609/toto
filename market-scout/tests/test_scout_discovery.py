"""Regression tests for provider discovery and the native Codex transport."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from market_scout.acp.client import ACPError, OpenCodeACPClient, ScoutExecutable
from market_scout.acp.discovery import executable_directories, resolve_executable
from market_scout.config import ACPConfig
from market_scout.ui.diagnostics import detect_scout_providers
from market_scout.utils.lock import ProcessLock


class TestScoutDiscovery(unittest.TestCase):
    def test_agy_rejects_print_mode_and_other_custom_launch_flags(self):
        with patch.dict(os.environ, {"ACP_PROVIDER": "agy"}):
            client = OpenCodeACPClient(ACPConfig(provider="agy"))
            executable = ScoutExecutable("/installed/agy", "acp")
            with patch("market_scout.acp.client.subprocess.Popen") as launch:
                for args in (["-p"], ["acp", "-p=prompt"], ["acp", "--print"], ["acp", "--prompt=prompt"],
                             ["acp", "--dangerously-skip-permissions"], ["acp", "--sandbox=false"]):
                    with self.subTest(args=args), self.assertRaisesRegex(ACPError, "ACP preset"):
                        client._spawn_process(executable, args, ".", True)
                for path in ("/installed/agy-wrapper", "/installed/agy.cmd"):
                    with self.subTest(path=path), self.assertRaisesRegex(ACPError, "official agy"):
                        client._spawn_process(ScoutExecutable(path, "acp"), ["acp"], ".", True)
                launch.assert_not_called()
                launch.side_effect = OSError("test stopped before launch")
                with self.assertRaises(ACPError):
                    client._spawn_process(executable, ["acp"], ".", True)
                self.assertEqual(launch.call_args.args[0], [
                    "/installed/agy", "acp", "--sandbox", "--include-default-customizations=false",
                ])

    def test_user_installations_with_minimal_vps_path(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"PATH": ""}, clear=True):
            home = Path(tmp)
            suffix = ".EXE" if os.name == "nt" else ""
            for name, folder in (
                ("agy", home / ".local" / "bin"),
                ("opencode", home / ".opencode" / "bin"),
                ("codex", home / ".codex" / "packages" / "standalone" / "current" / "bin"),
            ):
                folder.mkdir(parents=True)
                tool = folder / (name + suffix)
                tool.touch(mode=0o755)

            with patch("market_scout.acp.discovery.Path.home", return_value=home):
                local_dirs = [path for path in executable_directories() if path.is_relative_to(home)]
            with patch("market_scout.acp.client.executable_directories", return_value=local_dirs):
                providers = {item["id"]: item for item in detect_scout_providers(ACPConfig())}
            self.assertTrue(all(item["installed"] for item in providers.values()))
            self.assertEqual(providers["codex"]["transport"], "cli")

    def test_windows_npm_winget_and_local_programs(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            appdata = home / "AppData" / "Roaming"
            local = home / "AppData" / "Local"
            fixtures = {
                "codex": appdata / "npm" / "codex.CMD",
                "opencode": local / "Microsoft" / "WinGet" / "Links" / "opencode.EXE",
                "agy": local / "Programs" / "Antigravity" / "bin" / "agy.EXE",
            }
            for file in fixtures.values():
                file.parent.mkdir(parents=True)
                file.touch()
            with patch.dict(os.environ, {"PATH": "", "APPDATA": str(appdata), "LOCALAPPDATA": str(local)}, clear=True):
                with patch("market_scout.acp.discovery.Path.home", return_value=home):
                    directories = executable_directories(windows=True)
                    for name, file in fixtures.items():
                        self.assertEqual(resolve_executable(name, directories, windows=True), str(file))

    def test_lock_survives_consecutive_openers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "market.lock"
            first, second = ProcessLock(path), ProcessLock(path)
            with first:
                self.assertFalse(second.acquire())
            with second:
                self.assertFalse(first.acquire())
            self.assertTrue(path.is_file())


    def test_native_codex_reads_stdin_and_emits_search_events(self):
        script = """
import json
import sys

assert "--ephemeral" in sys.argv and "--ignore-user-config" in sys.argv
assert "web_search=live" in sys.argv
assert sys.stdin.read() == "Search prompt including & and |"
for event in [
    {"type": "thread.started", "thread_id": "local-thread"},
    {"type": "item.started", "item": {"id": "s1", "type": "web_search", "query": ""}},
    {"type": "item.completed", "item": {"id": "s1", "type": "web_search", "query": "official source"}},
    {"type": "item.completed", "item": {"type": "agent_message", "text": "https://example.com"}},
    {"type": "turn.completed", "usage": {"input_tokens": 8}},
]:
    print(json.dumps(event), flush=True)
"""
        client = OpenCodeACPClient(ACPConfig(provider="codex", max_tool_calls=1))
        executable = ScoutExecutable(sys.executable, "cli")
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "fake_codex.py"
            fixture.write_text(script, encoding="utf-8")
            spawn = client._spawn_process
            with patch.object(client, "discover", return_value=executable), patch.object(
                client, "_spawn_process", side_effect=lambda exe, args, cwd, web: spawn(exe, [str(fixture), *args], cwd, web),
            ):
                events = []
                progress = []
                client.progress_callback = progress.append
                result = client.run_prompt("Search prompt including & and |", event_callback=events.append)

        self.assertEqual(result.transport, "cli")
        self.assertEqual(result.session_id, "local-thread")
        self.assertEqual(result.text, "https://example.com")
        self.assertEqual(result.usage, {"input_tokens": 8})
        self.assertEqual([call.status for call in result.tool_calls], ["completed"])
        self.assertEqual([event["data"]["status"] for event in events], ["in_progress", "completed"])
        self.assertEqual([event["data"]["phase"] for event in progress],
                         ["session_start", "session_ready", "tool", "tool", "response_started", "response_completed"])
        self.assertTrue(all(event["data"]["transport"] == "cli" for event in progress))
        self.assertNotIn("official source", str(progress))
