"""Configuration loading and validation."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv

Provider = Literal["openai", "anthropic", "google", "local"]


@dataclass
class RetryConfig:
    max_attempts: int = 8
    min_wait_s: float = 1
    max_wait_s: float = 60
    jitter: bool = True


@dataclass
class Config:
    dataset_path: Path
    output_dir: Path
    prompt_version: str
    max_tokens: int
    temperature: float
    verify_ssl: bool
    concurrency: dict[Provider, int]
    retries: RetryConfig
    models: dict[Provider, list[str]]
    run_name: str | None = None

    # API keys loaded from env
    openai_api_key: str | None = field(default=None, repr=False)
    anthropic_api_key: str | None = field(default=None, repr=False)
    gemini_api_key: str | None = field(default=None, repr=False)

    # Local LLM server config (LM Studio, Ollama, etc.)
    local_base_url: str = field(default="http://localhost:1234/v1")


def load_config(config_path: Path) -> Config:
    """Load config from YAML file and environment variables."""
    load_dotenv()

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    return Config(
        dataset_path=Path(raw["dataset_path"]),
        output_dir=Path(raw["output_dir"]),
        prompt_version=raw.get("prompt_version", "v1"),
        max_tokens=raw.get("max_tokens", 256),
        temperature=raw.get("temperature", 0),
        verify_ssl=raw.get("verify_ssl", True),
        concurrency={
            "openai": raw.get("concurrency", {}).get("openai", 10),
            "anthropic": raw.get("concurrency", {}).get("anthropic", 5),
            "google": raw.get("concurrency", {}).get("google", 10),
            "local": raw.get("concurrency", {}).get("local", 1),
        },
        retries=RetryConfig(
            max_attempts=raw.get("retries", {}).get("max_attempts", 8),
            min_wait_s=raw.get("retries", {}).get("min_wait_s", 1),
            max_wait_s=raw.get("retries", {}).get("max_wait_s", 60),
            jitter=raw.get("retries", {}).get("jitter", True),
        ),
        models={
            "openai": raw.get("models", {}).get("openai", []),
            "anthropic": raw.get("models", {}).get("anthropic", []),
            "google": raw.get("models", {}).get("google", []),
            "local": raw.get("models", {}).get("local", []),
        },
        run_name=raw.get("run_name"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        local_base_url=os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:1234/v1"),
    )


def get_active_providers(config: Config) -> list[Provider]:
    """Return providers that have both API keys and models configured."""
    active = []
    if config.openai_api_key and config.models["openai"]:
        active.append("openai")
    if config.anthropic_api_key and config.models["anthropic"]:
        active.append("anthropic")
    if config.gemini_api_key and config.models["google"]:
        active.append("google")
    # Local provider doesn't need an API key, just models configured
    if config.models["local"]:
        active.append("local")
    return active

