# OilBench

![Model Performance vs. Cost](outputs/model_performance_scatter.png)

A small benchmark for evaluating LLMs on oil & gas tasks.

## Setup

### Requirements

- Python 3.10+
- API keys for providers you want to test

### Configuration

1. Copy `.env.example` to `.env` and add your API keys:

```bash
cp .env.example .env
```

2. Edit `.env`:

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

3. (Optional) Edit `configs/default.yaml` to customize models, concurrency, etc.

## Usage

### Run the full benchmark

```bash
python -m oilbench.cli run --config configs/default.yaml
```
### Add a new model without re-running others

Run only the new model, then merge with previous results:

```bash
python -m oilbench.cli run --models openai:gpt-6
python -m oilbench.cli merge outputs/previous_run.jsonl outputs/new_run.jsonl
```

The merged file works with the dashboard and contains all models. Duplicates are resolved by keeping the latest result.

### Add new questions without re-running old ones

Run specific questions across all models, then merge:

```bash
python -m oilbench.cli run --questions ogb-000001 --questions ogb-000002
python -m oilbench.cli merge outputs/previous_run.jsonl outputs/new_run.jsonl
```

## Output

Results are written to `outputs/`:

- `{run_id}.jsonl` - One line per (question, model) attempt
- `{run_id}_summary.json` - Per-model accuracy and latency stats


## Dashboard

View a dashboard to compare results:
```bash
streamlit run dashboard.py
```

## Dataset Format

Questions are stored in `data/oilbench_v1.jsonl`, with an example available in `data/oilbench_v1.jsonl.example`. Note that the real dataset is private, to avoid contamination of the benchmark.

## Contributing

For any code contributions, feel free to make a PR. If you would like a sample of the private question dataset, please contact me. If you have questions to add to the benchmark, I will be deeply grateful! You can reach me at alex@oxy.com or on [LinkedIn](https://www.linkedin.com/in/alexander-lach-0953b572/).

## License

MIT