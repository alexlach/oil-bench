"""Prompt templates for the benchmark."""

import hashlib

SYSTEM_PROMPT_V1 = """You are taking a strict benchmark exam in oil and gas. You may reason through the problem, but you MUST wrap your final answer in <answer></answer> tags. Do not include units unless required. If you cannot determine the answer, respond with <answer>null</answer>.

Example: <answer>42.5</answer>"""


def get_system_prompt(version: str = "v1") -> str:
    """Get system prompt by version."""
    if version == "v1":
        return SYSTEM_PROMPT_V1
    raise ValueError(f"Unknown prompt version: {version}")


def get_prompt_hash(system: str, user: str) -> str:
    """Generate hash of prompt for reproducibility tracking."""
    combined = f"{system}\n---\n{user}"
    return hashlib.sha256(combined.encode()).hexdigest()[:16]
