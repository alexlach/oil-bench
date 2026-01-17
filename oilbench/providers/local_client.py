"""Local LLM client for LM Studio and other OpenAI-compatible local servers."""

from typing import Literal

import httpx
from openai import AsyncOpenAI

from .base import ModelResult


class LocalClient:
    """Client for local LLM servers (LM Studio, Ollama, etc.) with OpenAI-compatible APIs."""

    provider: Literal["local"] = "local"

    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",
        api_key: str = "not-needed",
        *,
        verify_ssl: bool = True,
    ):
        http_client = None if verify_ssl else httpx.AsyncClient(verify=False)
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            http_client=http_client,
        )

    async def generate(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> ModelResult:
        response = await self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        usage = None
        if response.usage:
            usage = {
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            }
        text = response.choices[0].message.content or "" if response.choices else ""
        finish_reason = response.choices[0].finish_reason if response.choices else None
        return ModelResult(
            text=text,
            usage=usage,
            finish_reason=finish_reason,
            provider_request_id=response.id,
        )
