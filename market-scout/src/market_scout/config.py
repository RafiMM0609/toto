"""Configuration loader and schema definition for Market Scout."""

import os
from pathlib import Path
from typing import List, Optional, Union
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables from .env file if present
for dotenv_candidate in [Path(".env"), Path("market-scout/.env"), Path(__file__).resolve().parent.parent.parent / ".env"]:
    if dotenv_candidate.is_file():
        load_dotenv(dotenv_candidate)
        break


class MarketConfig(BaseModel):
    mode: str = Field(default="market")  # market | clients
    niche: str = Field(default="AI Marketing Tools")
    offer: str = Field(default="")
    target_count: int = Field(default=10)
    target_audience: str = Field(default="")
    competitors: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    geography: str = Field(default="Global")
    platform: str = Field(default="x")
    auto_discover: bool = Field(default=True)

    def get_effective_competitors(self) -> List[str]:
        """Resolve competitors from .env or config, or return empty to trigger auto-discovery."""
        env_comps = os.getenv("COMPETITORS")
        if env_comps and env_comps.strip():
            return [c.strip() for c in env_comps.split(",") if c.strip()]
        return self.competitors


class AgentModelsConfig(BaseModel):
    scout: Optional[str] = None
    analyst: Optional[str] = None
    critic: Optional[str] = None


class LLMConfig(BaseModel):
    provider: str = Field(default="openrouter")
    hoster_base_url: str = Field(default="https://openrouter.ai/api/v1")
    api_key_env: str = Field(default="OPENROUTER_API_KEY")
    api_key: Optional[str] = None
    default_model: str = Field(default="deepseek/deepseek-chat")
    agent_models: AgentModelsConfig = Field(default_factory=AgentModelsConfig)
    openrouter_providers: Optional[Union[List[str], str]] = None

    def get_api_key(self) -> str:
        """Resolve API key from direct config or environment variable."""
        if self.api_key:
            return self.api_key
        env_val = os.getenv(self.api_key_env)
        if env_val:
            return env_val
        # Provider-specific fallbacks
        if self.provider == "opencode-go":
            return os.getenv("OPENCODE_API_KEY", "")
        if self.provider == "openrouter":
            return os.getenv("OPENROUTER_API_KEY", "")
        if self.provider == "openai":
            return os.getenv("OPENAI_API_KEY", "")
        return os.getenv("OPENCODE_API_KEY") or os.getenv("OPENROUTER_API_KEY", "")

    def get_effective_base_url(self) -> str:
        """Return the effective base_url based on provider defaults."""
        return self.hoster_base_url.rstrip("/")

    def get_model_for_agent(self, agent_role: str) -> str:
        """
        Get model configured for specific agent role.
        Priority:
        1. Specific .env variable (e.g. SCOUT_LLM_MODEL, ANALYST_LLM_MODEL, CRITIC_LLM_MODEL)
        2. Config.yaml agent_models entry
        3. Global .env variable (DEFAULT_LLM_MODEL or LLM_MODEL)
        4. Config.yaml default_model
        """
        role = agent_role.lower()
        env_role_keys = {
            "scout": ["SCOUT_LLM_MODEL", "LLM_MODEL_SCOUT"],
            "analyst": ["ANALYST_LLM_MODEL", "LLM_MODEL_ANALYST"],
            "critic": ["CRITIC_LLM_MODEL", "LLM_MODEL_CRITIC"],
        }
        for env_key in env_role_keys.get(role, []):
            val = os.getenv(env_key)
            if val and val.strip():
                return val.strip()

        # Check YAML agent_models
        role_attr = getattr(self.agent_models, role, None)
        if role_attr and role_attr.strip():
            return role_attr.strip()

        # Global env fallback
        global_env = os.getenv("DEFAULT_LLM_MODEL") or os.getenv("LLM_MODEL")
        if global_env and global_env.strip():
            return global_env.strip()

        return self.default_model

    def get_openrouter_providers(self) -> List[str]:
        """
        Retrieve preferred OpenRouter hosters/providers split by comma.
        Priority:
        1. .env variable OPENROUTER_PROVIDERS
        2. config.yaml openrouter_providers (string or list)
        """
        raw = os.getenv("OPENROUTER_PROVIDERS") or os.getenv("OPENROUTER_HOSTERS")
        if not raw and self.openrouter_providers:
            raw = self.openrouter_providers

        if not raw:
            return []

        if isinstance(raw, str):
            return [p.strip() for p in raw.split(",") if p.strip()]
        elif isinstance(raw, list):
            return [str(p).strip() for p in raw if str(p).strip()]
        return []


class SearchConfig(BaseModel):
    enabled: bool = True
    engine: str = "auto"  # auto | exa+tavily | exa | tavily | duckduckgo | mock
    exa_api_key_env: str = "EXA_API_KEY"
    exa_api_key: Optional[str] = None
    exa_search_type: str = "auto"  # auto | fast | neural | deep
    tavily_api_key_env: str = "TAVILY_API_KEY"
    tavily_api_key: Optional[str] = None
    tavily_search_depth: str = "advanced"  # basic | advanced
    serper_api_key_env: str = "SERPER_API_KEY"
    serper_api_key: Optional[str] = None
    direct_agentic: bool = True
    direct_max_tool_calls: int = 10
    direct_max_turns: int = 6
    max_queries: int = 10
    max_results_per_query: int = 6
    min_delay_seconds: float = 2.5
    max_delay_seconds: float = 5.5

    def get_exa_api_key(self) -> str:
        """Resolve Exa AI API Key from direct config or environment variable."""
        key = self.exa_api_key or os.getenv(self.exa_api_key_env) or os.getenv("EXA_API_KEY", "")
        if "your_exa" in key or not key.strip():
            return ""
        return key.strip()

    def get_tavily_api_key(self) -> str:
        """Resolve Tavily API Key from direct config or environment variable."""
        key = self.tavily_api_key or os.getenv(self.tavily_api_key_env) or os.getenv("TAVILY_API_KEY", "")
        # Filter out placeholder template keys
        if "your_tavily" in key or not key.strip():
            return ""
        return key.strip()

    def get_serper_api_key(self) -> str:
        """Resolve Serper.dev API Key (Google Maps + Google Search) from config or environment."""
        key = self.serper_api_key or os.getenv(self.serper_api_key_env) or os.getenv("SERPER_API_KEY", "")
        if "your_serper" in key or not key.strip():
            return ""
        return key.strip()

    def get_effective_engine(self) -> str:
        """
        Auto-detect search engine.
        In 'auto' mode: uses 'exa+tavily' when both keys are present,
        otherwise 'exa' or 'tavily' when one key is present, else 'duckduckgo'.
        """
        eng = self.engine.strip().lower()
        if eng == "mock":
            return "mock"
        has_exa = bool(self.get_exa_api_key())
        has_tavily = bool(self.get_tavily_api_key())
        if eng == "exa+tavily":
            if has_exa and has_tavily:
                return "exa+tavily"
            if has_exa:
                return "exa"
            if has_tavily:
                return "tavily"
            return "duckduckgo"
        if eng == "exa":
            return "exa" if has_exa else ("tavily" if has_tavily else "duckduckgo")
        if eng == "tavily":
            return "tavily" if has_tavily else ("exa" if has_exa else "duckduckgo")
        if eng == "duckduckgo":
            return "duckduckgo"
        # auto
        if has_exa and has_tavily:
            return "exa+tavily"
        if has_exa:
            return "exa"
        if has_tavily:
            return "tavily"
        return "duckduckgo"


class WebhookConfig(BaseModel):
    enabled: bool = False
    url: str = ""


class OutputConfig(BaseModel):
    reports_dir: str = "reports"
    format: str = "markdown"
    webhook: WebhookConfig = Field(default_factory=WebhookConfig)


class AppConfig(BaseModel):
    market: MarketConfig = Field(default_factory=MarketConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """Load configuration from YAML file and environment."""
    if not config_path:
        # Default search path: current working directory or package root
        candidates = [
            Path("config.yaml"),
            Path(__file__).resolve().parent.parent.parent / "config.yaml",
        ]
        for candidate in candidates:
            if candidate.is_file():
                config_path = str(candidate)
                break

    data = {}
    if config_path and Path(config_path).is_file():
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    config = AppConfig(**data)
    # Environment override for NICHE if specified
    env_niche = os.getenv("NICHE") or os.getenv("MARKET_NICHE")
    if env_niche and env_niche.strip():
        config.market.niche = env_niche.strip()

    # Environment override for GEOGRAPHY if specified
    env_geo = os.getenv("GEOGRAPHY") or os.getenv("MARKET_GEOGRAPHY")
    if env_geo and env_geo.strip():
        config.market.geography = env_geo.strip()

    # Environment override for PLATFORM if specified
    env_platform = os.getenv("PLATFORM") or os.getenv("DISTRIBUTION_PLATFORM") or os.getenv("TARGET_PLATFORM")
    if env_platform and env_platform.strip():
        config.market.platform = env_platform.strip()

    return config
