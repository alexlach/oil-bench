"""Base interface for provider clients."""
from dataclasses import dataclass
from typing import Literal, Protocol

Provider = Literal["openai", "anthropic", "google", "local"]


@dataclass
class ModelResult:
    text: str
    usage: dict | None = None
    finish_reason: str | None = None
    provider_request_id: str | None = None


class ProviderClient(Protocol):
    provider: Provider

    async def generate(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> ModelResult: ...

