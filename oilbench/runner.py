"""Async benchmark runner with parallel execution and retries."""

import asyncio
import json
import logging
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from .config import Config, Provider
from .dataset import Question
from .grading import extract_answer, grade, normalize
from .prompt import get_prompt_hash, get_system_prompt
from .providers import AnthropicClient, GoogleClient, LocalClient, OpenAIClient
from .providers.base import ModelResult, ProviderClient


@dataclass
class RunResult:
    run_id: str
    timestamp: str
    question_id: str
    model_id: str
    provider: Provider
    prompt_version: str
    prompt_hash: str
    response_text: str
    normalized_response: str
    normalized_answer: str
    correct: bool
    latency_ms: int
    attempts: int
    error: str | None
    usage: dict | None


def create_clients(config: Config) -> dict[Provider, ProviderClient]:
    """Create provider clients from config."""
    clients: dict[Provider, ProviderClient] = {}
    if config.openai_api_key and config.models["openai"]:
        clients["openai"] = OpenAIClient(
            config.openai_api_key, verify_ssl=config.verify_ssl
        )
    if config.anthropic_api_key and config.models["anthropic"]:
        clients["anthropic"] = AnthropicClient(
            config.anthropic_api_key, verify_ssl=config.verify_ssl
        )
    if config.gemini_api_key and config.models["google"]:
        clients["google"] = GoogleClient(
            config.gemini_api_key, verify_ssl=config.verify_ssl
        )
    if config.models["local"]:
        clients["local"] = LocalClient(
            base_url=config.local_base_url, verify_ssl=config.verify_ssl
        )
    return clients


def _is_retryable(exc: BaseException) -> bool:
    """Return True if the exception is retryable (rate limits, transient errors)."""
    # Check for HTTP status codes in common exception patterns
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status in (401, 403, 400):
        return False  # Auth errors and bad requests are not retryable
    if status in (429, 500, 502, 503, 504):
        return True  # Rate limits and server errors are retryable
    # Retry connection/timeout errors
    exc_name = type(exc).__name__.lower()
    if any(x in exc_name for x in ("timeout", "connection", "network")):
        return True
    # Default: retry unknown errors (conservative for MVP)
    return True


def make_retryable(config: Config):
    """Create a retry decorator based on config."""
    return retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(config.retries.max_attempts),
        wait=wait_random_exponential(
            min=config.retries.min_wait_s,
            max=config.retries.max_wait_s,
        ),
        reraise=True,
    )


async def run_single(
    client: ProviderClient,
    model: str,
    question: Question,
    config: Config,
    semaphore: asyncio.Semaphore,
    run_id: str,
) -> RunResult:
    """Run a single question against a model."""
    system = get_system_prompt(config.prompt_version)
    prompt_hash = get_prompt_hash(system, question.q)
    timestamp = datetime.now(timezone.utc).isoformat()

    retryable_generate = make_retryable(config)(client.generate)

    attempts = 0
    error: str | None = None
    response_text = ""
    usage: dict | None = None
    latency_ms = 0

    async with semaphore:
        start = time.perf_counter()
        try:
            attempts = 1
            result: ModelResult = await retryable_generate(
                model=model,
                system=system,
                user=question.q,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
            )
            response_text = result.text
            usage = result.usage
        except Exception as e:
            exc_type = type(e).__name__
            exc_msg = str(e)
            # Include chained exception if present
            if e.__cause__:
                exc_msg += f" caused by {type(e.__cause__).__name__}: {e.__cause__}"
            error = f"{exc_type}: {exc_msg}"
            logging.debug(
                "API error for %s:%s - %s\n%s",
                client.provider,
                model,
                error,
                traceback.format_exc(),
            )
        finally:
            latency_ms = int((time.perf_counter() - start) * 1000)

    extracted = extract_answer(response_text) if response_text else ""
    norm_response = normalize(extracted)
    norm_answer = normalize(question.a)
    correct = grade(response_text, question.a) if not error else False

    return RunResult(
        run_id=run_id,
        timestamp=timestamp,
        question_id=question.id,
        model_id=model,
        provider=client.provider,
        prompt_version=config.prompt_version,
        prompt_hash=prompt_hash,
        response_text=response_text,
        normalized_response=norm_response,
        normalized_answer=norm_answer,
        correct=correct,
        latency_ms=latency_ms,
        attempts=attempts,
        error=error,
        usage=usage,
    )


async def run_benchmark(
    config: Config,
    questions: list[Question],
    run_id: str,
) -> AsyncIterator[RunResult]:
    """Run the benchmark, yielding results as they complete."""
    clients = create_clients(config)
    if not clients:
        raise ValueError("No providers configured. Check API keys and models.")

    # Create semaphores per provider
    semaphores: dict[Provider, asyncio.Semaphore] = {
        provider: asyncio.Semaphore(config.concurrency[provider])
        for provider in clients
    }

    # Build all tasks: (model, question) pairs
    tasks: list[asyncio.Task[RunResult]] = []
    for provider, client in clients.items():
        for model in config.models[provider]:
            for question in questions:
                task = asyncio.create_task(
                    run_single(
                        client, model, question, config, semaphores[provider], run_id
                    )
                )
                tasks.append(task)

    # Yield results as they complete
    for coro in asyncio.as_completed(tasks):
        result = await coro
        yield result


def write_result(result: RunResult, output_path: Path) -> None:
    """Append a single result to the output JSONL file."""
    with open(output_path, "a") as f:
        f.write(
            json.dumps(
                {
                    "run_id": result.run_id,
                    "timestamp": result.timestamp,
                    "question_id": result.question_id,
                    "model_id": result.model_id,
                    "provider": result.provider,
                    "prompt_version": result.prompt_version,
                    "prompt_hash": result.prompt_hash,
                    "response_text": result.response_text,
                    "normalized_response": result.normalized_response,
                    "normalized_answer": result.normalized_answer,
                    "correct": result.correct,
                    "latency_ms": result.latency_ms,
                    "attempts": result.attempts,
                    "error": result.error,
                    "usage": result.usage,
                }
            )
            + "\n"
        )
