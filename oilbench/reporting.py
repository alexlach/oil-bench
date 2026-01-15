"""Reporting and summary generation."""
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table


@dataclass
class ModelStats:
    model_id: str
    provider: str
    total: int
    correct: int
    errors: int
    accuracy: float
    avg_latency_ms: float
    median_latency_ms: float


def load_results(path: Path) -> list[dict]:
    """Load results from JSONL file."""
    results = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def compute_summary(results: list[dict]) -> list[ModelStats]:
    """Compute per-model statistics from results."""
    by_model: dict[str, list[dict]] = {}
    for r in results:
        key = f"{r['provider']}:{r['model_id']}"
        by_model.setdefault(key, []).append(r)

    stats = []
    for key, model_results in sorted(by_model.items()):
        provider, model_id = key.split(":", 1)
        total = len(model_results)
        correct = sum(1 for r in model_results if r["correct"])
        errors = sum(1 for r in model_results if r["error"])
        latencies = [r["latency_ms"] for r in model_results if not r["error"]]

        stats.append(ModelStats(
            model_id=model_id,
            provider=provider,
            total=total,
            correct=correct,
            errors=errors,
            accuracy=correct / total if total > 0 else 0,
            avg_latency_ms=statistics.mean(latencies) if latencies else 0,
            median_latency_ms=statistics.median(latencies) if latencies else 0,
        ))
    return stats


def write_summary(stats: list[ModelStats], output_path: Path) -> None:
    """Write summary JSON file."""
    data = {
        "models": [
            {
                "model_id": s.model_id,
                "provider": s.provider,
                "total": s.total,
                "correct": s.correct,
                "errors": s.errors,
                "accuracy": round(s.accuracy, 4),
                "avg_latency_ms": round(s.avg_latency_ms, 1),
                "median_latency_ms": round(s.median_latency_ms, 1),
            }
            for s in stats
        ]
    }
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)


def print_summary(stats: list[ModelStats]) -> None:
    """Print summary table to console."""
    console = Console()
    table = Table(title="OilBench Results")

    table.add_column("Provider", style="cyan")
    table.add_column("Model", style="magenta")
    table.add_column("Accuracy", justify="right", style="green")
    table.add_column("N", justify="right")
    table.add_column("Errors", justify="right", style="red")
    table.add_column("Avg Latency (ms)", justify="right")

    for s in stats:
        table.add_row(
            s.provider,
            s.model_id,
            f"{s.accuracy:.1%}",
            str(s.total),
            str(s.errors),
            f"{s.avg_latency_ms:.0f}",
        )

    console.print(table)

