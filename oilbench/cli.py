"""Command-line interface for OilBench."""

import asyncio
import json
import logging
import secrets
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from .config import get_active_providers, load_config
from .dataset import load_dataset
from .reporting import compute_summary, load_results, print_summary, write_summary
from .runner import run_benchmark, write_result

app = typer.Typer(help="OilBench - Oil & Gas LLM Benchmark")
console = Console()


def generate_run_id() -> str:
    """Generate a unique run ID."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = secrets.token_hex(4)
    return f"{ts}_{suffix}"


@app.command()
def run(
    config_path: Path = typer.Option(
        Path("configs/default.yaml"),
        "--config",
        "-c",
        help="Path to config YAML file",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output JSONL file path (default: outputs/{run_id}.jsonl)",
    ),
    models: list[str] | None = typer.Option(
        None,
        "--models",
        "-m",
        help="Override models (format: provider:model_id, e.g., openai:gpt-5.2)",
    ),
    questions_filter: list[str] | None = typer.Option(
        None,
        "--questions",
        "-q",
        help="Run only these question IDs (e.g., ogb-000001)",
    ),
    debug: bool = typer.Option(
        False,
        "--debug",
        "-d",
        help="Enable debug logging to see full error tracebacks",
    ),
) -> None:
    """Run the benchmark against configured models."""
    if debug:
        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s: %(message)s")

    config = load_config(config_path)

    # Override models if specified
    if models:
        config.models = {"openai": [], "anthropic": [], "google": [], "local": []}
        for m in models:
            if ":" not in m:
                console.print(
                    f"[red]Invalid model format: {m}. Use provider:model_id[/red]"
                )
                raise typer.Exit(1)
            provider, model_id = m.split(":", 1)
            if provider not in config.models:
                console.print(f"[red]Unknown provider: {provider}[/red]")
                raise typer.Exit(1)
            config.models[provider].append(model_id)

    # Check we have providers
    active = get_active_providers(config)
    if not active:
        console.print(
            "[red]No providers configured. Check API keys and models in config.[/red]"
        )
        raise typer.Exit(1)

    console.print(f"[cyan]Active providers:[/cyan] {', '.join(active)}")

    # Load dataset
    try:
        questions = load_dataset(config.dataset_path)
    except Exception as e:
        console.print(f"[red]Failed to load dataset: {e}[/red]")
        raise typer.Exit(1)

    # Filter questions if specified
    if questions_filter:
        id_set = set(questions_filter)
        questions = [q for q in questions if q.id in id_set]
        if not questions:
            console.print("[red]No matching questions found[/red]")
            raise typer.Exit(1)

    console.print(f"[cyan]Loaded {len(questions)} questions[/cyan]")

    # Setup output
    run_id = generate_run_id()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output or (config.output_dir / f"{run_id}.jsonl")

    total_tasks = sum(len(config.models[p]) for p in active) * len(questions)
    console.print(f"[cyan]Running {total_tasks} tasks...[/cyan]")

    # Run benchmark
    completed = 0
    errors = 0

    async def _run():
        nonlocal completed, errors
        async for result in run_benchmark(config, questions, run_id):
            write_result(result, output_path)
            completed += 1
            if result.error:
                errors += 1
            console.print(
                f"[{'red' if result.error else 'green'}]"
                f"[{completed}/{total_tasks}] {result.provider}:{result.model_id} "
                f"q={result.question_id} {'✗ ' + result.error[:50] if result.error else '✓' if result.correct else '✗'}[/]"
            )

    asyncio.run(_run())

    console.print(f"\n[green]Completed {completed} tasks with {errors} errors[/green]")
    console.print(f"[cyan]Results written to: {output_path}[/cyan]")

    # Print summary
    results = load_results(output_path)
    stats = compute_summary(results)
    print_summary(stats)

    # Write summary file
    summary_path = output_path.parent / f"{output_path.stem}_summary.json"
    write_summary(stats, summary_path)
    console.print(f"[cyan]Summary written to: {summary_path}[/cyan]")


@app.command()
def report(
    input_path: Path = typer.Argument(..., help="Path to results JSONL file"),
) -> None:
    """Generate a summary report from existing results."""
    try:
        results = load_results(input_path)
    except Exception as e:
        console.print(f"[red]Failed to load results: {e}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Loaded {len(results)} results[/cyan]")

    stats = compute_summary(results)
    print_summary(stats)

    summary_path = input_path.parent / f"{input_path.stem}_summary.json"
    write_summary(stats, summary_path)
    console.print(f"[cyan]Summary written to: {summary_path}[/cyan]")


@app.command()
def merge(
    input_files: list[Path] = typer.Argument(..., help="JSONL files to merge"),
    output: Path = typer.Option(
        None,
        "--output",
        "-o",
        help="Output JSONL path (default: outputs/{timestamp}_merged.jsonl)",
    ),
) -> None:
    """Merge multiple result files into one comprehensive file.

    Useful when running new models incrementally:
      1. oilbench run --models openai:new-model
      2. oilbench merge outputs/old_run.jsonl outputs/new_run.jsonl

    Duplicate (model_id, question_id) pairs keep the latest result.
    """
    if len(input_files) < 2:
        console.print("[red]Need at least 2 files to merge[/red]")
        raise typer.Exit(1)

    # Load all results, keyed by (model_id, question_id) to dedupe
    merged: dict[tuple[str, str], dict] = {}
    for path in input_files:
        if not path.exists():
            console.print(f"[red]File not found: {path}[/red]")
            raise typer.Exit(1)
        results = load_results(path)
        console.print(f"[cyan]Loaded {len(results)} results from {path.name}[/cyan]")
        for r in results:
            key = (r["model_id"], r["question_id"])
            # Later files overwrite earlier (keeps latest)
            merged[key] = r

    console.print(
        f"[green]Merged: {len(merged)} unique (model, question) pairs[/green]"
    )

    # Write merged output
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_merged"
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output or (output_dir / f"{run_id}.jsonl")

    with open(output_path, "w") as f:
        for r in merged.values():
            f.write(json.dumps(r) + "\n")

    console.print(f"[cyan]Merged results written to: {output_path}[/cyan]")

    # Generate summary
    stats = compute_summary(list(merged.values()))
    print_summary(stats)
    summary_path = output_path.parent / f"{output_path.stem}_summary.json"
    write_summary(stats, summary_path)
    console.print(f"[cyan]Summary written to: {summary_path}[/cyan]")


if __name__ == "__main__":
    app()
