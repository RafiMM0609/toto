"""Universal configurable LLM Client supporting OpenRouter, OpenAI, Ollama, and Custom hosters."""

import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple
from openai import OpenAI, APIConnectionError, RateLimitError, APIStatusError
from ..config import LLMConfig

logger = logging.getLogger(__name__)


class UniversalLLMClient:
    """Configurable client interfacing with OpenRouter or any OpenAI-compatible API."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.api_key = config.get_api_key()
        self.base_url = config.get_effective_base_url()

        # Set headers for OpenRouter if applicable
        default_headers = {}
        if "openrouter.ai" in self.base_url:
            default_headers = {
                "HTTP-Referer": "https://github.com/market-scout/market-scout",
                "X-Title": "Market Scout Autonomous Research Agent",
            }

        # Handle local ollama where API key is not strictly required
        effective_key = self.api_key or ("ollama" if "localhost" in self.base_url or "127.0.0.1" in self.base_url else "dummy-key")

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=effective_key,
            default_headers=default_headers,
            timeout=90.0,  # 90s timeout to allow complex synthesis without early abort
            max_retries=2,  # SDK built-in automatic retries
        )
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0

    def get_cumulative_tokens(self) -> Tuple[int, int]:
        """Return total (prompt_tokens, completion_tokens) recorded during this session."""
        return self.total_prompt_tokens, self.total_completion_tokens

    def generate(
        self,
        prompt: str,
        system_prompt: str = "You are a senior market research analyst.",
        model: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 16000,
    ) -> str:
        """Generate response with polite pre-call jitter, retry, and clean error propagation."""
        target_model = model or self.config.default_model

        # Polite pre-call jitter to avoid burst-firing / rate-limits against LLM hosters
        pre_jitter = random.uniform(0.8, 1.8)
        time.sleep(pre_jitter)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        # Configure OpenRouter provider/hoster routing preferences if provided
        extra_body = {}
        if "openrouter" in self.base_url:
            extra_body["include_reasoning"] = False
            providers = self.config.get_openrouter_providers()
            if providers:
                extra_body["provider"] = {
                    "order": providers,
                    "allow_fallbacks": True,
                }

        retries = 3
        for attempt in range(retries + 1):
            try:
                call_kwargs = {
                    "model": target_model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if extra_body:
                    call_kwargs["extra_body"] = extra_body

                response = self.client.chat.completions.create(**call_kwargs)
                msg = response.choices[0].message
                content = msg.content or ""

                # Handle reasoning models where output might reside in reasoning field
                if not content.strip():
                    if response.choices[0].finish_reason == "length":
                        raise ValueError("LLM response was truncated due to token limit (finish_reason=length).")
                    reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
                    if reasoning and isinstance(reasoning, str) and reasoning.strip():
                        content = reasoning.strip()

                if hasattr(response, "usage") and response.usage:
                    self.total_prompt_tokens += getattr(response.usage, "prompt_tokens", 0)
                    self.total_completion_tokens += getattr(response.usage, "completion_tokens", 0)

                if not content.strip():
                    raise ValueError("LLM provider returned an empty response.")

                return content
            except (RateLimitError, APIConnectionError, APIStatusError, ValueError) as e:
                if attempt < retries:
                    # Exponential backoff with randomized jitter
                    jitter = random.uniform(1.5, 3.5)
                    backoff = (2 ** attempt) + jitter
                    logger.warning(
                        f"LLM call issue ({e}). Retrying in {backoff:.2f}s with jitter (attempt {attempt + 1}/{retries})..."
                    )
                    # On retry, drop pinned provider restrictions to let OpenRouter auto-route freely
                    if extra_body:
                        extra_body = {}
                    time.sleep(backoff)
                else:
                    raise RuntimeError(
                        f"LLM Generation failed after {retries} retries using provider '{self.config.provider}', "
                        f"host '{self.base_url}', model '{target_model}': {str(e)}"
                    ) from e
            except Exception as e:
                raise RuntimeError(
                    f"LLM Unexpected error using provider '{self.config.provider}', "
                    f"host '{self.base_url}', model '{target_model}': {str(e)}"
                ) from e

    def run_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_executor: Callable[[str, Dict[str, Any]], str],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 12000,
        max_turns: int = 6,
        max_tool_calls: int = 10,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Execute a fast native OpenAI-compatible tool-calling loop with parallel tool execution.
        Returns (final_text, meta).
        """
        target_model = model or self.config.default_model
        convo: List[Dict[str, Any]] = [dict(m) for m in messages]
        total_tool_calls = 0
        turns = 0

        extra_body: Dict[str, Any] = {}
        if "openrouter" in self.base_url:
            extra_body["include_reasoning"] = False
            providers = self.config.get_openrouter_providers()
            if providers:
                extra_body["provider"] = {
                    "order": providers,
                    "allow_fallbacks": True,
                }

        def _call_once(allow_tools: bool) -> Any:
            retries = 2
            local_extra = dict(extra_body)
            for attempt in range(retries + 1):
                try:
                    call_kwargs: Dict[str, Any] = {
                        "model": target_model,
                        "messages": convo,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if allow_tools and tools:
                        call_kwargs["tools"] = tools
                        call_kwargs["tool_choice"] = "auto"
                    if local_extra:
                        call_kwargs["extra_body"] = local_extra

                    response = self.client.chat.completions.create(**call_kwargs)
                    if hasattr(response, "usage") and response.usage:
                        self.total_prompt_tokens += getattr(response.usage, "prompt_tokens", 0) or 0
                        self.total_completion_tokens += getattr(response.usage, "completion_tokens", 0) or 0
                    return response
                except (RateLimitError, APIConnectionError, APIStatusError) as exc:
                    if attempt < retries:
                        backoff = (2 ** attempt) + random.uniform(0.8, 2.0)
                        logger.warning(f"LLM tool turn issue ({exc}). Retrying in {backoff:.2f}s...")
                        local_extra = {}
                        time.sleep(backoff)
                    else:
                        raise RuntimeError(
                            f"LLM tool-calling failed using model '{target_model}': {exc}"
                        ) from exc

        for turn in range(max(1, max_turns)):
            turns = turn + 1
            allow_tools = (turn < max_turns - 1) and (total_tool_calls < max_tool_calls)
            if not allow_tools and total_tool_calls > 0:
                convo.append({
                    "role": "user",
                    "content": "Tool budget complete. Synthesize the final Market Intelligence Packet and ```scout-evidence JSON block now.",
                })

            response = _call_once(allow_tools=allow_tools)
            msg = response.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []

            if not tool_calls or not allow_tools:
                content = (msg.content or "").strip()
                if not content:
                    reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
                    if reasoning and isinstance(reasoning, str):
                        content = reasoning.strip()
                if not content:
                    raise RuntimeError("LLM tool-calling loop ended with empty final response.")
                return content, {"turns": turns, "tool_calls_count": total_tool_calls}

            convo.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    for tc in tool_calls
                ],
            })

            # Execute tool calls in parallel while respecting max_tool_calls budget
            scheduled: List[Tuple[Any, bool]] = []
            for tc in tool_calls:
                if total_tool_calls < max_tool_calls:
                    total_tool_calls += 1
                    scheduled.append((tc, True))
                else:
                    scheduled.append((tc, False))

            def _exec_item(item: Tuple[Any, bool]) -> Tuple[str, str]:
                tc_obj, allowed = item
                if not allowed:
                    return tc_obj.id, json.dumps({"error": "Tool call budget reached. Produce the final packet now."})
                raw_args = tc_obj.function.arguments or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                except json.JSONDecodeError:
                    parsed_args = {}
                try:
                    return tc_obj.id, tool_executor(tc_obj.function.name, parsed_args)
                except Exception as exc:
                    return tc_obj.id, json.dumps({"error": str(exc)})

            with ThreadPoolExecutor(max_workers=min(4, max(1, len(scheduled)))) as pool:
                results = list(pool.map(_exec_item, scheduled))

            for tc_id, output_str in results:
                convo.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": output_str,
                })

        raise RuntimeError("LLM tool-calling loop exceeded max_turns without producing a final answer.")
