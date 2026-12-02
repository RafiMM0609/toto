"""Configuration loader and schema definition for Market Scout."""

import os
from pathlib import Path
from typing import Dict, List, Literal, Optional, Union
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, PrivateAttr

# Load environment variables from .env file if present
for dotenv_candidate in [Path(".env"), Path("market-scout/.env"), Path(__file__).resolve().parent.parent.parent / ".env"]:
    if dotenv_candidate.is_file():
        load_dotenv(dotenv_candidate)
        break


class MarketConfig(BaseModel):
    niche: str = Field(default="AI Marketing Tools")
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
        if self.provider == "openrouter":
            return os.getenv("OPENROUTER_API_KEY", "")
        if self.provider == "openai":
            return os.getenv("OPENAI_API_KEY", "")
        return os.getenv("OPENROUTER_API_KEY", "")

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


ACP_PROVIDERS = {
    "opencode": ("OpenCode", "opencode", ["acp"]),
    "agy": ("Antigravity", "agy", ["acp", "--sandbox", "--include-default-customizations=false"]),
    "codex": ("Codex", "codex-acp", []),
}


class ACPConfig(BaseModel):
    enabled: bool = True
    workflow_mode: str = "hybrid"  # hybrid | all_acp | direct
    provider: Literal["opencode", "agy", "codex"] = "opencode"
    command: Optional[str] = None
    args: Optional[List[str]] = None
    model: Optional[str] = None
    scout_model: Optional[str] = None
    analyst_model: Optional[str] = None
    critic_model: Optional[str] = None
    effort: Optional[str] = None
    enable_exa: bool = True
    timeout_seconds: float = 240.0
    scout_timeout_seconds: float = Field(default=480.0, gt=0)
    max_tool_calls: int = 18
    allowed_tools: List[str] = Field(default_factory=lambda: ["websearch", "webfetch"])
    fallback_to_search_tool: bool = True
    _run_provider: Optional[str] = PrivateAttr(default=None)
    _run_model: Optional[str] = PrivateAttr(default=None)
    _run_mode: Optional[str] = PrivateAttr(default=None)

    def select_for_run(self, *, provider: str = "", model: str = "", mode: str = "") -> None:
        if provider:
            if provider not in ACP_PROVIDERS:
                raise ValueError(f"Unknown Scout provider: {provider}")
            self._run_provider = provider
        if model:
            self._run_model = model
        if mode:
            if mode not in {"hybrid", "all_acp", "direct"}:
                raise ValueError(f"Unknown workflow mode: {mode}")
            self._run_mode = mode

    def get_configured_provider(self) -> str:
        provider = (os.getenv("ACP_PROVIDER") or "").strip().lower()
        return provider if provider in ACP_PROVIDERS else self.provider

    def get_effective_provider(self) -> str:
        return self._run_provider or self.get_configured_provider()

    def get_provider_label(self) -> str:
        return ACP_PROVIDERS[self.get_effective_provider()][0]

    def get_effective_args(self) -> List[str]:
        if self.get_effective_provider() == self.provider and self.args is not None:
            return list(self.args)
        return list(ACP_PROVIDERS[self.get_effective_provider()][2])

    def get_effective_workflow_mode(self) -> str:
        """Resolve effective workflow mode: hybrid | all_acp | direct."""
        if self._run_mode:
            return self._run_mode
        acp_enabled_env = os.getenv("ACP_ENABLED")
        if acp_enabled_env is not None and acp_enabled_env.strip().lower() in {"false", "0", "no", "off"}:
            return "direct"
        if not self.enabled and not (
            acp_enabled_env is not None and acp_enabled_env.strip().lower() in {"true", "1", "yes", "on"}
        ):
            return "direct"

        raw = (os.getenv("WORKFLOW_MODE") or self.workflow_mode or "hybrid").strip().lower().replace("-", "_")
        if raw in {"hybrid", "all_acp", "direct"}:
            return raw
        if raw == "legacy":
            return "direct"
        return "hybrid"

    def uses_acp_for(self, role: str) -> bool:
        """Determine whether the given agent role executes over OpenCode ACP."""
        mode = self.get_effective_workflow_mode()
        if mode == "direct":
            return False
        if mode == "hybrid":
            return role.strip().lower() == "scout"
        return True

    def get_model_for_role(self, role: str) -> Optional[str]:
        """Resolve optional ACP model override for a role (env -> yaml -> global ACP model)."""
        role_l = role.strip().lower()
        role_u = role_l.upper()
        if role_l == "scout" and self._run_model:
            return self._run_model
        provider = self.get_effective_provider()
        candidates = []
        if provider == self.get_configured_provider():
            candidates.append(os.getenv(f"ACP_{role_u}_MODEL"))
        if provider == self.provider:
            candidates.append(getattr(self, f"{role_l}_model", None))
        if provider == self.get_configured_provider():
            candidates.append(os.getenv("ACP_MODEL"))
        if provider == self.provider:
            candidates.append(self.model)
        for candidate in candidates:
            if candidate and str(candidate).strip():
                return str(candidate).strip()
        return None

    def get_command_override(self) -> Optional[str]:
        if self.get_effective_provider() == self.get_configured_provider():
            command = (os.getenv("ACP_COMMAND") or "").strip()
            if command:
                return command
        if self.get_effective_provider() == self.provider and self.command:
            return self.command.strip() or None
        return None

    def get_effective_command(self) -> str:
        return self.get_command_override() or ACP_PROVIDERS[self.get_effective_provider()][1]

    def get_effective_effort(self) -> Optional[str]:
        """Resolve optional ACP reasoning effort level."""
        val = os.getenv("ACP_EFFORT") if self.get_effective_provider() == self.get_configured_provider() else None
        if not val and self.get_effective_provider() == self.provider:
            val = self.effort
        if val and str(val).strip():
            return str(val).strip()
        return None

    def get_effective_enable_exa(self) -> bool:
        """Resolve whether OPENCODE_ENABLE_EXA=1 should be injected for ACP websearch."""
        env_val = os.getenv("ACP_ENABLE_EXA")
        if env_val is not None and env_val.strip():
            return env_val.strip().lower() in {"1", "true", "yes", "on"}
        return self.enable_exa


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
    acp: ACPConfig = Field(default_factory=ACPConfig)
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
