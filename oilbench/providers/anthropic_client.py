"""Anthropic API client."""
from typing import Literal

import httpx
from anthropic import AsyncAnthropic

from .base import ModelResult


class AnthropicClient:
    provider: Literal["anthropic"] = "anthropic"

    def __init__(self, api_key: str, *, verify_ssl: bool = True):
        http_client = None if verify_ssl else httpx.AsyncClient(verify=False)
        self.client = AsyncAnthropic(api_key=api_key, http_client=http_client)

    async def generate(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> ModelResult:
        response = await self.client.messages.create(
            model=model,
            system=system,
            messages=[{"role": "user", "content": user}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        text = ""
        for block in response.content:
            if block.type == "text":
                text += block.text
        return ModelResult(
            text=text,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
            finish_reason=response.stop_reason,
            provider_request_id=response.id,
        )

