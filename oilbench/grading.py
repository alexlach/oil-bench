"""Grading logic for benchmark responses."""

import re

ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)


def extract_answer(text: str) -> str:
    """Extract answer from <answer> tags, or return full text if no tags found."""
    match = ANSWER_TAG_RE.search(text)
    return match.group(1) if match else text


def normalize(text: str) -> str:
    """Normalize text for comparison."""
    s = str(text).strip()
    s = re.sub(r"\s+", " ", s)
    s = s.casefold()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'", "`"):
        s = s[1:-1]
    return s


def grade(prediction: str, ground_truth: str) -> bool:
    """Return True if extracted answer matches ground truth after normalization."""
    return normalize(extract_answer(prediction)) == normalize(ground_truth)
