"""Universal configurable LLM Client supporting OpenRouter, OpenAI, Ollama, and Custom hosters."""

import time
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
            timeout=60.0,  # 60s timeout to prevent cronjobs hanging indefinitely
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
        max_tokens: int = 4000,
    ) -> str:
        """Generate response with retry and clean error propagation."""
        target_model = model or self.config.default_model

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        # Configure OpenRouter provider/hoster routing preferences if provided
        extra_body = {}
        providers = self.config.get_openrouter_providers()
        if "openrouter" in self.base_url and providers:
            extra_body["provider"] = {
                "order": providers,
                "allow_fallbacks": True,
            }

        retries = 2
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
                content = response.choices[0].message.content or ""
                if hasattr(response, "usage") and response.usage:
                    self.total_prompt_tokens += getattr(response.usage, "prompt_tokens", 0)
                    self.total_completion_tokens += getattr(response.usage, "completion_tokens", 0)
                if not content.strip():
                    raise RuntimeError("LLM returned an empty response.")
                return content
            except (RateLimitError, APIConnectionError, APIStatusError) as e:
                if attempt < retries:
                    backoff = 2 ** (attempt + 1)
                    logger.warning(f"LLM API error ({e}). Retrying in {backoff}s (attempt {attempt + 1}/{retries})...")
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
