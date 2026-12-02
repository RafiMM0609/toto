"""JSON-RPC over stdio client for Scout's Agent Client Protocol providers."""

from __future__ import annotations

import collections
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

from ..config import ACP_PROVIDERS, ACPConfig
from .discovery import executable_directories, resolve_executable
from .progress import ProviderProgress


class ACPError(RuntimeError):
    """Raised when an ACP operation fails or times out."""

    def __init__(self, message: str, code: Optional[int] = None, stderr_tail: str = ""):
        super().__init__(message)
        self.code = code
        self.stderr_tail = stderr_tail


@dataclass
class ACPToolCall:
    """Normalized record of a tool invocation streamed via ACP."""

    tool_call_id: str
    title: str
    kind: str = ""
    status: str = "pending"
    raw_input: Any = None
    output_preview: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "title": self.title,
            "kind": self.kind,
            "status": self.status,
            "raw_input": self.raw_input,
            "output_preview": self.output_preview,
        }


@dataclass
class ACPResult:
    """Structured result returned from an ACP session/prompt call."""

    text: str
    thoughts: str = ""
    tool_calls: List[ACPToolCall] = field(default_factory=list)
    usage: Dict[str, Any] = field(default_factory=dict)
    stop_reason: str = "end_turn"
    session_id: str = ""
    model: str = ""
    duration_seconds: float = 0.0
    available_models: List[Dict[str, str]] = field(default_factory=list)
    transport: str = "acp"


@dataclass(frozen=True)
class ScoutExecutable:
    path: str
    transport: str


class OpenCodeACPClient:
    """Client orchestrating ACP sessions in temporary working directories."""

    _WEB_TOOLS = {
        "agy": {"search_web": "search", "read_url": "fetch", "fetch_url": "fetch"},
        "codex": {"web_search": "search"},
    }

    _DENIED_TOOLS = {
        "bash",
        "shell",
        "terminal",
        "edit",
        "write",
        "delete",
        "remove",
        "patch",
        "read",
        "glob",
        "grep",
        "list",
        "fs",
        "execute",
    }

    def __init__(self, acp_cfg: ACPConfig):
        self.acp_cfg = acp_cfg
        self._directories = executable_directories()
        self.progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None

    def discover(self) -> ScoutExecutable | None:
        command = self.acp_cfg.get_effective_command()
        path = resolve_executable(command, self._directories)
        if self.acp_cfg.get_effective_provider() != "codex":
            return ScoutExecutable(path, "acp") if path else None
        if path:
            is_native = Path(command).stem.lower() == "codex" and not self.acp_cfg.get_effective_args()
            return ScoutExecutable(path, "cli" if is_native else "acp")
        if self.acp_cfg.get_command_override():
            return None
        codex = resolve_executable("codex", self._directories)
        return ScoutExecutable(codex, "cli") if codex else None

    def _build_env(self, allow_web_tools: bool, executable: ScoutExecutable) -> Dict[str, str]:
        """Construct sanitized subprocess environment with strict permission overrides."""
        env = os.environ.copy()
        directories = dict.fromkeys([*self._directories, Path(executable.path).parent])
        env["PATH"] = os.pathsep.join(map(str, directories))
        for key in ("OPENROUTER_API_KEY", "TAVILY_API_KEY"):
            env.pop(key, None)
        provider = self.acp_cfg.get_effective_provider()
        if provider == "codex":
            env["INITIAL_AGENT_MODE"] = "read-only"
            env["CODEX_CONFIG"] = json.dumps({
                "sandbox_mode": "read-only",
                "approval_policy": "on-request",
                "web_search": "live" if allow_web_tools else "disabled",
                "mcp_servers": {},
            })
            return env
        if provider != "opencode":
            return env

        if allow_web_tools and self.acp_cfg.get_effective_enable_exa():
            env["OPENCODE_ENABLE_EXA"] = "1"
        else:
            env.pop("OPENCODE_ENABLE_EXA", None)

        permissions: Dict[str, str] = {
            "*": "deny",
            "bash": "deny",
            "edit": "deny",
            "write": "deny",
            "read": "deny",
            "glob": "deny",
            "grep": "deny",
            "websearch": "deny",
            "webfetch": "deny",
        }
        if allow_web_tools:
            for tool_name in self.acp_cfg.allowed_tools:
                clean = str(tool_name).strip().lower()
                if clean and clean not in self._DENIED_TOOLS:
                    permissions[clean] = "allow"

        env["OPENCODE_CONFIG_CONTENT"] = json.dumps({"permission": permissions})
        return env

    def _spawn_process(
        self, executable: ScoutExecutable, args: list[str], workdir: str, allow_web_tools: bool,
    ) -> tuple[subprocess.Popen[str], queue.Queue[tuple[str, Any]], Deque[str]]:
        provider = self.acp_cfg.get_effective_provider()
        is_agy = Path(executable.path).stem.lower() == "agy"
        if provider == "agy":
            if Path(executable.path).name.lower() not in {"agy", "agy.exe"} or executable.transport != "acp":
                raise ACPError("Antigravity requires the official agy executable and ACP transport.")
            preset = ACP_PROVIDERS["agy"][2]
            if args[:1] != ["acp"] or any(arg not in preset[1:] for arg in args[1:]):
                raise ACPError("Antigravity only supports the Market Scout ACP preset. Remove custom acp.args.")
            args = preset
        elif is_agy or Path(executable.path).resolve().stem.lower() == "agy":
            raise ACPError("Select the Antigravity provider to use the agy executable.")

        try:
            proc = subprocess.Popen(
                [executable.path, *args],
                cwd=workdir,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=self._build_env(allow_web_tools, executable),
            )
        except OSError as exc:
            raise ACPError(f"Could not start Scout command: {exc}") from exc

        msg_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        stderr_lines: Deque[str] = collections.deque(maxlen=50)

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    msg_queue.put(("line", line))
            except Exception as exc:
                msg_queue.put(("reader_error", str(exc)))
            finally:
                msg_queue.put(("eof", None))

        def _read_stderr() -> None:
            assert proc.stderr is not None
            try:
                for line in proc.stderr:
                    clean = line.rstrip("\r\n")
                    if clean:
                        stderr_lines.append(clean)
            except Exception:
                pass

        threading.Thread(target=_read_stdout, daemon=True).start()
        threading.Thread(target=_read_stderr, daemon=True).start()
        return proc, msg_queue, stderr_lines

    def _acp_args(self, workdir: str) -> list[str]:
        args = self.acp_cfg.get_effective_args()
        if os.name != "nt" and self.acp_cfg.get_effective_provider() == "opencode" and "--cwd" not in args:
            args.extend(["--cwd", workdir])
        return args

    def _missing_command(self) -> str:
        command = self.acp_cfg.get_effective_command()
        if self.acp_cfg.get_effective_provider() == "codex" and not self.acp_cfg.get_command_override():
            command = "codex or codex-acp"
        return f"'{command}' was not found in PATH or common install locations."

    @staticmethod
    def _send_json(proc: subprocess.Popen[str], payload: Dict[str, Any]) -> None:
        if proc.stdin is None or proc.stdin.closed:
            raise ACPError("ACP stdin pipe is closed.")
        try:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
        except OSError as exc:
            raise ACPError("ACP process closed its input before the request could be sent.") from exc

    @staticmethod
    def _cleanup_process(proc: Optional[subprocess.Popen[str]]) -> None:
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass
        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe and not pipe.closed:
                    pipe.close()
            except Exception:
                pass

    @staticmethod
    def _extract_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, dict):
            if isinstance(content.get("text"), str):
                return content["text"]
            if "content" in content:
                return OpenCodeACPClient._extract_text(content["content"])
            return ""
        if isinstance(content, list):
            return "".join(OpenCodeACPClient._extract_text(item) for item in content)
        return str(content)

    def _is_tool_allowed(self, tool_call: Dict[str, Any], allow_web_tools: bool) -> bool:
        if not allow_web_tools:
            return False

        provider = self.acp_cfg.get_effective_provider()
        if provider in self._WEB_TOOLS:
            return self._web_tool_kind(tool_call) is not None

        allowed_set = {t.strip().lower() for t in self.acp_cfg.allowed_tools if str(t).strip()}
        if "webfetch" in allowed_set:
            allowed_set.add("fetch")
        if "websearch" in allowed_set:
            allowed_set.add("search")

        tool_name = str(tool_call.get("name") or tool_call.get("toolName") or "").strip().lower()
        kind = str(tool_call.get("kind") or tool_call.get("toolKind") or "").strip().lower()
        title = str(tool_call.get("title") or "").strip().lower()
        title_head = title.split(" ", 1)[0].split(":", 1)[0] if title else ""

        if tool_name in self._DENIED_TOOLS or kind in self._DENIED_TOOLS:
            return False
        if not tool_name and not kind and title_head in self._DENIED_TOOLS:
            return False

        candidates = [c for c in (tool_name, kind, title_head) if c]
        for cand in candidates:
            if cand in allowed_set:
                return True
            if any(cand.startswith(allowed) for allowed in allowed_set):
                return True

        return False

    def _web_tool_kind(self, call: Dict[str, Any]) -> Optional[str]:
        provider = self.acp_cfg.get_effective_provider()
        name = str(call.get("name") or call.get("toolName") or "").lower()
        kind = str(call.get("kind") or call.get("toolKind") or "").lower()
        title = str(call.get("title") or "").lower()
        if provider == "codex" and not name and kind == "search" and title.startswith("web search"):
            name = "web_search"
        if provider in self._WEB_TOOLS:
            return self._WEB_TOOLS[provider].get(name)
        if name in self._DENIED_TOOLS or kind in self._DENIED_TOOLS:
            return None
        if self._is_tool_allowed(call, allow_web_tools=True):
            if kind in {"search", "fetch"}:
                return kind
            head = name or title.split(" ", 1)[0].rstrip(":")
            return {"websearch": "search", "webfetch": "fetch"}.get(head)
        return None

    @staticmethod
    def _pick_permission_response(options: List[Dict[str, Any]], allow: bool) -> Dict[str, Any]:
        target_kinds = ("allow_once",) if allow else ("reject_once",)
        for kind in target_kinds:
            for opt in options:
                if opt.get("kind") == kind and opt.get("optionId"):
                    return {"outcome": {"outcome": "selected", "optionId": opt["optionId"]}}
        return {"outcome": {"outcome": "cancelled"}}

    @staticmethod
    def _parse_config_options(config_options: List[Dict[str, Any]]) -> Dict[str, Any]:
        parsed: Dict[str, Any] = {
            "default_model": "",
            "available_models": [],
            "modes": [],
            "efforts": [],
        }
        for opt in config_options or []:
            opt_id = opt.get("id")
            if opt_id == "model":
                parsed["default_model"] = opt.get("currentValue", "")
                parsed["available_models"] = [
                    {"value": str(o.get("value", "")), "name": str(o.get("name", o.get("value", "")))}
                    for o in opt.get("options", [])
                    if o.get("value")
                ]
            elif opt_id == "mode":
                parsed["modes"] = [str(o.get("value", "")) for o in opt.get("options", []) if o.get("value")]
            elif opt_id == "effort":
                parsed["efforts"] = [str(o.get("value", "")) for o in opt.get("options", []) if o.get("value")]
        return parsed

    def _pump_until_response(
        self,
        proc: subprocess.Popen[str],
        msg_queue: queue.Queue[tuple[str, Any]],
        stderr_lines: Deque[str],
        target_id: int,
        deadline: float,
        allow_web_tools: bool,
        tool_calls_map: Dict[str, ACPToolCall],
        approved_tools: List[int],
        text_chunks: List[str],
        thought_chunks: List[str],
        usage_box: Dict[str, Any],
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        session_id: str = "",
        progress: ProviderProgress | None = None,
    ) -> Dict[str, Any]:
        last_stream_emit = 0.0

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if progress:
                    progress.timed_out()
                if session_id:
                    try:
                        self._send_json(
                            proc,
                            {
                                "jsonrpc": "2.0",
                                "method": "session/cancel",
                                "params": {"sessionId": session_id},
                            },
                        )
                    except Exception:
                        pass
                raise ACPError(
                    f"ACP request (id={target_id}) timed out.",
                    stderr_tail="\n".join(stderr_lines),
                )

            try:
                kind, payload = msg_queue.get(timeout=min(0.25, remaining))
            except queue.Empty:
                if proc.poll() is not None and msg_queue.empty():
                    raise ACPError(
                        f"ACP process exited unexpectedly (code={proc.returncode}).",
                        stderr_tail="\n".join(stderr_lines),
                    )
                continue

            if kind == "eof":
                raise ACPError(
                    "ACP stdout stream closed before response arrived.",
                    stderr_tail="\n".join(stderr_lines),
                )
            if kind == "reader_error":
                raise ACPError(f"ACP stdout reader failed: {payload}", stderr_tail="\n".join(stderr_lines))

            raw_line = str(payload).strip()
            if not raw_line:
                continue

            try:
                msg = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if not isinstance(msg, dict):
                continue
            if progress:
                progress.activity()

            # Server -> Client permission request
            if msg.get("method") == "session/request_permission" and "id" in msg:
                params = msg.get("params") or {}
                tc = params.get("toolCall") or {}
                options = params.get("options") or []
                tool_allowed = self._is_tool_allowed(tc, allow_web_tools=allow_web_tools)
                within_budget = approved_tools[0] < max(1, self.acp_cfg.max_tool_calls)
                allow = tool_allowed and within_budget
                if allow:
                    approved_tools[0] += 1
                else:
                    reason = (
                        f"Tool limit reached ({self.acp_cfg.max_tool_calls})"
                        if tool_allowed and not within_budget
                        else f"Disallowed tool '{tc.get('title') or tc.get('kind') or 'unknown'}' blocked"
                    )
                    if event_callback:
                        event_callback({
                            "type": "warning",
                            "message": f"ACP permission denied: {reason}",
                            "data": {"toolCall": tc},
                        })

                self._send_json(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": msg["id"],
                        "result": self._pick_permission_response(options, allow=allow),
                    },
                )
                continue

            if msg.get("method") and "id" in msg:
                self._send_json(proc, {
                    "jsonrpc": "2.0", "id": msg["id"],
                    "error": {"code": -32601, "message": "Client method unavailable"},
                })
                continue

            # Streaming notifications
            if msg.get("method") == "session/update":
                update = (msg.get("params") or {}).get("update") or {}
                update_type = update.get("sessionUpdate", "")

                if update_type == "agent_message_chunk":
                    chunk = self._extract_text(update.get("content"))
                    if chunk:
                        text_chunks.append(chunk)
                        if progress and progress.operation == "session/prompt":
                            progress.first_response()
                        now = time.monotonic()
                        if event_callback and (now - last_stream_emit >= 0.35):
                            last_stream_emit = now
                            event_callback({
                                "type": "stream_chunk",
                                "message": chunk,
                                "data": {"chars": sum(len(c) for c in text_chunks)},
                            })

                elif update_type == "agent_thought_chunk":
                    chunk = self._extract_text(update.get("content"))
                    if chunk:
                        thought_chunks.append(chunk)

                elif update_type in ("tool_call", "tool_call_update"):
                    tc_id = str(update.get("toolCallId") or update.get("id") or f"tc_{len(tool_calls_map) + 1}")
                    existing = tool_calls_map.get(tc_id)
                    title = str(update.get("title") or update.get("name") or update.get("toolName") or (existing.title if existing else ""))
                    web_kind = self._web_tool_kind(update)
                    tc_kind = web_kind or (existing.kind if existing else "")
                    status = str(update.get("status") or (existing.status if existing else "pending"))
                    if tc_kind in {"search", "fetch"} and not allow_web_tools and status in {"in_progress", "completed"}:
                        raise ACPError("Provider attempted a web tool in a tool-free session.")
                    if not tc_kind:
                        continue
                    raw_input = update.get("rawInput") or update.get("input") or update.get("arguments")
                    if raw_input is None and existing is not None:
                        raw_input = existing.raw_input
                    raw_out = update.get("rawOutput") or update.get("output") or update.get("content")
                    out_preview = self._extract_text(raw_out)[:300] if raw_out is not None else (existing.output_preview if existing else "")

                    prev_status = existing.status if existing else None
                    record = ACPToolCall(
                        tool_call_id=tc_id,
                        title=title or tc_kind or "tool",
                        kind=tc_kind,
                        status=status,
                        raw_input=raw_input,
                        output_preview=out_preview,
                    )
                    tool_calls_map[tc_id] = record
                    if progress:
                        progress.tool(tc_id, tc_kind, status)

                    web_calls = sum(call.kind in {"search", "fetch"} for call in tool_calls_map.values())
                    if web_calls > max(1, self.acp_cfg.max_tool_calls):
                        raise ACPError(f"ACP web tool limit exceeded ({self.acp_cfg.max_tool_calls}).")

                    if event_callback and (existing is None or status != prev_status):
                        event_callback({
                            "type": "tool_call",
                            "message": f"[{record.kind or 'tool'}] {record.title} ({record.status})",
                            "data": record.to_dict(),
                        })

                elif update_type == "usage_update":
                    usage_box.update({
                        "used": update.get("used", usage_box.get("used", 0)),
                        "size": update.get("size", usage_box.get("size", 0)),
                        "cost": update.get("cost", usage_box.get("cost", {})),
                    })
                continue

            # Response to our target request
            if msg.get("id") == target_id and ("result" in msg or "error" in msg):
                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    err_msg = err.get("message") if isinstance(err, dict) else str(err)
                    err_code = err.get("code") if isinstance(err, dict) else None
                    raise ACPError(
                        f"ACP error ({err_code}): {err_msg}",
                        code=err_code,
                        stderr_tail="\n".join(stderr_lines),
                    )
                return msg.get("result") or {}

    def probe(self, timeout_seconds: float = 15.0) -> Dict[str, Any]:
        """Run non-billable initialize + session/new handshake to inspect ACP readiness and models."""
        executable = self.discover()
        if not executable:
            return {
                "available": False,
                "installed": False,
                "command": self.acp_cfg.get_effective_command(),
                "error": self._missing_command(),
                "available_models": [],
            }
        cmd_path = executable.path
        if executable.transport == "cli":
            info = {"installed": True, "command": cmd_path, "transport": "cli", "available_models": []}
            try:
                completed = subprocess.run(
                    [cmd_path, "--version"], capture_output=True, text=True, check=True,
                    env=self._build_env(False, executable), timeout=timeout_seconds,
                )
                version = completed.stdout.strip().removeprefix("codex-cli ")
                return {**info, "available": True, "agent_name": "Codex CLI", "agent_version": version, "error": ""}
            except (OSError, subprocess.SubprocessError) as exc:
                return {**info, "available": False, "error": str(exc)}

        proc: Optional[subprocess.Popen[str]] = None
        try:
            with tempfile.TemporaryDirectory(prefix="market_scout_acp_probe_") as tmpdir:
                proc, msg_queue, stderr_lines = self._spawn_process(executable, self._acp_args(tmpdir), tmpdir, False)
                deadline = time.monotonic() + timeout_seconds
                tool_calls_map: Dict[str, ACPToolCall] = {}
                approved = [0]
                text_chunks: List[str] = []
                thought_chunks: List[str] = []
                usage_box: Dict[str, Any] = {}

                self._send_json(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": 1,
                            "clientCapabilities": {},
                            "clientInfo": {"name": "market-scout", "version": "0.1.0"},
                        },
                    },
                )
                init_res = self._pump_until_response(
                    proc, msg_queue, stderr_lines, 1, deadline, False, tool_calls_map, approved, text_chunks, thought_chunks, usage_box
                )

                self._send_json(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "session/new",
                        "params": {"cwd": tmpdir, "mcpServers": []},
                    },
                )
                sess_res = self._pump_until_response(
                    proc, msg_queue, stderr_lines, 2, deadline, False, tool_calls_map, approved, text_chunks, thought_chunks, usage_box
                )

                agent_info = init_res.get("agentInfo") or {}
                opts = self._parse_config_options(sess_res.get("configOptions") or [])
                return {
                    "available": True,
                    "installed": True,
                    "transport": "acp",
                    "command": cmd_path,
                    "agent_name": agent_info.get("name", self.acp_cfg.get_provider_label()),
                    "agent_version": agent_info.get("version", "unknown"),
                    "session_id": sess_res.get("sessionId", ""),
                    "default_model": opts["default_model"],
                    "available_models": opts["available_models"],
                    "modes": opts["modes"],
                    "efforts": opts["efforts"],
                    "exa_enabled": self.acp_cfg.get_effective_provider() == "opencode" and self.acp_cfg.get_effective_enable_exa(),
                    "error": "",
                }
        except Exception as exc:
            return {
                "available": False,
                "installed": True,
                "transport": "acp",
                "command": cmd_path,
                "error": str(exc),
                "available_models": [],
            }
        finally:
            self._cleanup_process(proc)

    def _run_codex_cli(
        self, executable: ScoutExecutable, prompt: str, allow_web_tools: bool,
        model: Optional[str], effort: Optional[str], timeout: float,
        notify: Optional[Callable[[Dict[str, Any]], None]],
        progress: ProviderProgress,
    ) -> ACPResult:
        """Use the installed Codex CLI when a separate ACP adapter is unavailable."""
        start = progress.started
        progress.request("codex exec")
        progress.record("session_start", "Starting provider session", timeout_seconds=timeout)
        args = [
            "-a", "never", "-s", "read-only", "--disable", "shell_tool",
            "-c", "web_search=live" if allow_web_tools else "web_search=disabled",
        ]
        if model:
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}", model):
                raise ACPError("Invalid Codex model ID.")
            args.extend(["-m", model])
        if effort:
            if effort not in {"minimal", "low", "medium", "high", "xhigh", "max"}:
                raise ACPError("Invalid Codex reasoning effort.")
            args.extend(["-c", f"model_reasoning_effort={effort}"])
        args.extend(["exec", "--json", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check", "-"])

        with tempfile.TemporaryDirectory(prefix="market_scout_codex_") as tmpdir:
            proc, events, stderr = self._spawn_process(executable, args, tmpdir, allow_web_tools)

            def send_prompt() -> None:
                try:
                    assert proc.stdin is not None
                    with proc.stdin:
                        proc.stdin.write(prompt)
                except (OSError, ValueError):
                    pass

            threading.Thread(target=send_prompt, daemon=True).start()
            result = ACPResult(text="", model=model or "", transport="cli")
            calls: Dict[str, ACPToolCall] = {}
            error = ""
            completed = False
            try:
                while True:
                    try:
                        category, line = events.get(timeout=max(0.01, start + timeout - time.monotonic()))
                    except queue.Empty:
                        progress.timed_out()
                        raise ACPError("Codex CLI prompt timed out.") from None
                    if time.monotonic() > start + timeout:
                        progress.timed_out()
                        raise ACPError("Codex CLI prompt timed out.")
                    if category == "eof":
                        break
                    if category == "reader_error":
                        raise ACPError(f"Codex CLI output could not be read: {line}")
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    progress.activity()
                    kind = event.get("type")
                    item = event.get("item") or {}
                    if kind == "thread.started":
                        result.session_id = event.get("thread_id") or ""
                        progress.set_model(event.get("model") or model)
                        progress.record("session_ready", "Provider session ready")
                    elif kind == "turn.started":
                        progress.set_model(event.get("model"))
                        progress.record("prompt_started", "Provider is processing the request")
                    elif kind == "turn.completed":
                        result.usage = event.get("usage") or {}
                        completed = True
                        progress.record("response_completed", "Provider response completed")
                    elif kind in {"turn.failed", "error"}:
                        details = event.get("error")
                        message = details.get("message") if isinstance(details, dict) else details
                        error = str(message or event.get("message") or "turn failed")
                    elif kind == "item.completed" and item.get("type") == "agent_message":
                        result.text = item.get("text") or result.text
                        if result.text:
                            progress.first_response()
                    elif kind in {"item.started", "item.updated", "item.completed"} and item.get("type") == "web_search":
                        if not allow_web_tools:
                            raise ACPError("Codex attempted web search in a tool-free session.")
                        action = item.get("action") or {}
                        query = item.get("query") or action.get("url") or ""
                        tool_kind = "fetch" if action.get("type") in {"open_page", "find_in_page"} else "search"
                        record = ACPToolCall(
                            tool_call_id=str(item["id"]), title=f"Web {tool_kind}" + (f": {query}" if query else ""),
                            kind=tool_kind, status="completed" if kind == "item.completed" else "in_progress",
                            raw_input=action,
                        )
                        calls[record.tool_call_id] = record
                        progress.tool(record.tool_call_id, tool_kind, record.status)
                        if len(calls) > max(1, self.acp_cfg.max_tool_calls):
                            raise ACPError(f"Codex web tool limit exceeded ({self.acp_cfg.max_tool_calls}).")
                        if notify:
                            notify({"type": "tool_call", "message": f"{record.title} ({record.status})", "data": record.to_dict()})
                if not completed or not result.text.strip():
                    raise ACPError(f"Codex CLI did not finish: {(error or next(iter(reversed(stderr)), 'empty response'))[:300]}")
                result.tool_calls = list(calls.values())
                result.duration_seconds = round(time.monotonic() - start, 2)
                return result
            finally:
                # Stop a child that may be blocking the stdin writer before closing its pipes.
                if proc.poll() is None:
                    proc.terminate()
                self._cleanup_process(proc)

    def run_prompt(
        self,
        prompt: str,
        allow_web_tools: bool = True,
        model: Optional[str] = None,
        effort: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        event_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> ACPResult:
        """Execute an isolated ACP session prompt and collect streamed output + tool telemetry."""
        t0 = time.monotonic()
        timeout = float(timeout_seconds or self.acp_cfg.timeout_seconds or 240.0)
        deadline = t0 + timeout
        executable = self.discover()
        if not executable:
            raise ACPError(self._missing_command())
        progress = ProviderProgress(self.progress_callback, self.acp_cfg.get_effective_provider(), executable.transport, timeout, t0)
        if executable.transport == "cli":
            try:
                return self._run_codex_cli(
                    executable, prompt, allow_web_tools, model,
                    effort or self.acp_cfg.get_effective_effort(), timeout, event_callback, progress,
                )
            except ACPError:
                progress.record("session_failed", "Provider session ended without a usable response")
                raise
        proc: Optional[subprocess.Popen[str]] = None

        progress.request("initialize", 1)
        progress.record("session_start", "Starting provider session", timeout_seconds=timeout)
        try:
            with tempfile.TemporaryDirectory(prefix="market_scout_acp_") as tmpdir:
                proc, msg_queue, stderr_lines = self._spawn_process(executable, self._acp_args(tmpdir), tmpdir, allow_web_tools)
                tool_calls_map: Dict[str, ACPToolCall] = {}
                approved = [0]
                text_chunks: List[str] = []
                thought_chunks: List[str] = []
                usage_box: Dict[str, Any] = {}
                next_id = 1

                # 1. initialize
                self._send_json(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": next_id,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": 1,
                            "clientCapabilities": {},
                            "clientInfo": {"name": "market-scout", "version": "0.1.0"},
                        },
                    },
                )
                self._pump_until_response(
                    proc, msg_queue, stderr_lines, next_id, deadline, allow_web_tools,
                    tool_calls_map, approved, text_chunks, thought_chunks, usage_box, event_callback, progress=progress
                )
                next_id += 1

                # 2. session/new
                progress.request("session/new", next_id)
                self._send_json(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": next_id,
                        "method": "session/new",
                        "params": {"cwd": tmpdir, "mcpServers": []},
                    },
                )
                sess_res = self._pump_until_response(
                    proc, msg_queue, stderr_lines, next_id, deadline, allow_web_tools,
                    tool_calls_map, approved, text_chunks, thought_chunks, usage_box, event_callback, progress=progress
                )
                next_id += 1

                session_id = str(sess_res.get("sessionId") or "")
                opts = self._parse_config_options(sess_res.get("configOptions") or [])
                active_model = model or opts["default_model"]
                progress.set_model(opts["default_model"])
                progress.record("session_ready", "Provider session ready")

                # 3. Optional session/set_config_option overrides
                if model:
                    progress.request("session/set_config_option", next_id)
                    self._send_json(
                        proc,
                        {
                            "jsonrpc": "2.0",
                            "id": next_id,
                            "method": "session/set_config_option",
                            "params": {"sessionId": session_id, "configId": "model", "value": model},
                        },
                    )
                    self._pump_until_response(
                        proc, msg_queue, stderr_lines, next_id, deadline, allow_web_tools,
                        tool_calls_map, approved, text_chunks, thought_chunks, usage_box, event_callback, session_id, progress
                    )
                    progress.set_model(model)
                    progress.record("model_selected", "Provider accepted model selection")
                    next_id += 1

                eff = effort or self.acp_cfg.get_effective_effort()
                if eff:
                    progress.request("session/set_config_option", next_id)
                    self._send_json(
                        proc,
                        {
                            "jsonrpc": "2.0",
                            "id": next_id,
                            "method": "session/set_config_option",
                            "params": {"sessionId": session_id, "configId": "effort", "value": eff},
                        },
                    )
                    self._pump_until_response(
                        proc, msg_queue, stderr_lines, next_id, deadline, allow_web_tools,
                        tool_calls_map, approved, text_chunks, thought_chunks, usage_box, event_callback, session_id, progress
                    )
                    next_id += 1

                if not allow_web_tools and "plan" in opts.get("modes", []):
                    progress.request("session/set_config_option", next_id)
                    self._send_json(
                        proc,
                        {
                            "jsonrpc": "2.0",
                            "id": next_id,
                            "method": "session/set_config_option",
                            "params": {"sessionId": session_id, "configId": "mode", "value": "plan"},
                        },
                    )
                    self._pump_until_response(
                        proc, msg_queue, stderr_lines, next_id, deadline, allow_web_tools,
                        tool_calls_map, approved, text_chunks, thought_chunks, usage_box, event_callback, session_id, progress
                    )
                    next_id += 1

                # 4. session/prompt
                progress.request("session/prompt", next_id)
                progress.record("prompt_started", "Provider is processing the request")
                self._send_json(
                    proc,
                    {
                        "jsonrpc": "2.0",
                        "id": next_id,
                        "method": "session/prompt",
                        "params": {
                            "sessionId": session_id,
                            "prompt": [{"type": "text", "text": prompt}],
                        },
                    },
                )
                prompt_res = self._pump_until_response(
                    proc, msg_queue, stderr_lines, next_id, deadline, allow_web_tools,
                    tool_calls_map, approved, text_chunks, thought_chunks, usage_box, event_callback, session_id, progress
                )
                progress.record("response_completed", "Provider response completed")

                final_text = "".join(text_chunks).strip()
                if not final_text and isinstance(prompt_res.get("text"), str):
                    final_text = prompt_res["text"].strip()
                if not final_text:
                    raise ACPError(
                        "ACP session returned empty response text.",
                        stderr_tail="\n".join(stderr_lines),
                    )

                return ACPResult(
                    text=final_text,
                    thoughts="".join(thought_chunks).strip(),
                    tool_calls=list(tool_calls_map.values()),
                    usage=usage_box,
                    stop_reason=str(prompt_res.get("stopReason") or "end_turn"),
                    session_id=session_id,
                    model=active_model,
                    duration_seconds=round(time.monotonic() - t0, 2),
                    available_models=opts["available_models"],
                )
        except ACPError:
            progress.record("session_failed", "Provider session ended without a usable response")
            raise
        finally:
            self._cleanup_process(proc)
