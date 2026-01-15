"""Google Gemini API client."""

from typing import Literal

import httpx
from google import genai
from google.genai import types

from .base import ModelResult


class GoogleClient:
    provider: Literal["google"] = "google"

    def __init__(self, api_key: str, *, verify_ssl: bool = True):
        http_options = None
        if not verify_ssl:
            http_options = types.HttpOptions(
                httpxAsyncClient=httpx.AsyncClient(verify=False)
            )
        self.client = genai.Client(api_key=api_key, http_options=http_options)

    async def generate(
        self,
        *,
        model: str,
        system: str,
        user: str,
        max_tokens: int,
        temperature: float,
    ) -> ModelResult:
        response = await self.client.aio.models.generate_content(
            model=model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=max_tokens,
                temperature=temperature,
            ),
        )
        usage = None
        if response.usage_metadata:
            usage = {
                "input_tokens": response.usage_metadata.prompt_token_count,
                "output_tokens": response.usage_metadata.candidates_token_count,
            }
            # Include thinking tokens for Gemini thinking models
            if response.usage_metadata.thoughts_token_count:
                usage["reasoning_tokens"] = response.usage_metadata.thoughts_token_count
        return ModelResult(
            text=response.text or "",
            usage=usage,
            finish_reason=(
                response.candidates[0].finish_reason.name
                if response.candidates
                else None
            ),
        )
