"""Anthropic API client."""
from typing import Literal

import httpx
from anthropic import AsyncAnthropic

from .base import ModelResult

# Budget for extended thinking (in tokens)
THINKING_BUDGET_TOKENS = 10000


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
        # Check if extended thinking is requested (model ends with -extended-thinking)
        use_thinking = model.endswith("-extended-thinking")
        actual_model = model.removesuffix("-extended-thinking") if use_thinking else model

        kwargs = dict(
            model=actual_model,
            system=system,
            messages=[{"role": "user", "content": user}],
            max_tokens=max_tokens,
        )

        if use_thinking:
            # Extended thinking requires temperature=1 and thinking block
            kwargs["temperature"] = 1
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": THINKING_BUDGET_TOKENS,
            }
        else:
            kwargs["temperature"] = temperature

        response = await self.client.messages.create(**kwargs)

        text = ""
        for block in response.content:
            if block.type == "text":
                text += block.text

        usage = {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }

        # Track thinking tokens if present (extended thinking)
        if hasattr(response.usage, "cache_read_input_tokens"):
            usage["cache_read_input_tokens"] = response.usage.cache_read_input_tokens
        if hasattr(response.usage, "cache_creation_input_tokens"):
            usage["cache_creation_input_tokens"] = response.usage.cache_creation_input_tokens

        return ModelResult(
            text=text,
            usage=usage,
            finish_reason=response.stop_reason,
            provider_request_id=response.id,
        )

