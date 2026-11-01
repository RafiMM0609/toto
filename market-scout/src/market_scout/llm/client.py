"""Universal configurable LLM Client supporting OpenRouter, OpenAI, Ollama, and Custom hosters."""

import time
import random
import logging
from typing import Any, Dict, List, Optional, Tuple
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
