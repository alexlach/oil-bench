"""OpenAI API client."""

from typing import Literal

import httpx
from openai import AsyncOpenAI

from .base import ModelResult


class OpenAIClient:
    provider: Literal["openai"] = "openai"

    def __init__(self, api_key: str, *, verify_ssl: bool = True):
        http_client = None if verify_ssl else httpx.AsyncClient(verify=False)
        self.client = AsyncOpenAI(api_key=api_key, http_client=http_client)

    async def generate(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> ModelResult:
        kwargs = dict(
            model=model,
            instructions=system,
            input=user,
            max_output_tokens=max_tokens,
        )
        if model.startswith("gpt-5") or model.startswith("o3"):
            kwargs["reasoning"] = {"effort": "medium"}
        else:
            kwargs["temperature"] = temperature
        response = await self.client.responses.create(**kwargs)
        usage = None
        if response.usage:
            usage = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            }
            # Include reasoning tokens for o-series models
            if details := response.usage.output_tokens_details:
                if details.reasoning_tokens:
                    usage["reasoning_tokens"] = details.reasoning_tokens
        return ModelResult(
            text=response.output_text,
            usage=usage,
            finish_reason=response.status,
            provider_request_id=response.id,
        )
