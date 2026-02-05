"""Interactive dashboard for reviewing oil-bench eval results."""

import html
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from oilbench.grading import normalize

# models:
#   openai:
#     - gpt-5.2
#     - gpt-5
#     - gpt-5-mini
#     - gpt-5-nano
#     - gpt-4.1
#     - gpt-4.1-mini
#     - gpt-4.1-nano
#     - gpt-4o
#     - gpt-4o-mini
#     - o3
#   anthropic:
#     - claude-haiku-4-5-20251001
#     - claude-sonnet-4-5-20250929
#     - claude-opus-4-5-20251101
#     - claude-sonnet-4-20250514
#     - claude-3-7-sonnet-20250219

# Display name aliases for models
MODEL_ALIASES = {
    "claude-haiku-4-5-20251001": "claude-haiku-4-5",
    "claude-sonnet-4-5-20250929": "claude-sonnet-4-5",
    "claude-opus-4-5-20251101": "claude-opus-4-5",
    "claude-sonnet-4-20250514": "claude-sonnet-4",
    "claude-3-7-sonnet-20250219": "claude-3-7-sonnet",
    "claude-opus-4-6": "claude-opus-4-6",
    "claude-opus-4-6-extended-thinking": "opus-4-6-ext-thinking",
    "claude-haiku-4-5-20251001-extended-thinking": "haiku-4-5-ext-thinking",
    "claude-sonnet-4-5-20250929-extended-thinking": "sonnet-4-5-ext-thinking",
    "claude-opus-4-5-20251101-extended-thinking": "opus-4-5-ext-thinking",
    "gemini-3-pro-preview": "gemini-3-pro",
    "gemini-3-flash-preview": "gemini-3-flash",
}

# Pricing per 1M tokens (estimated 2026 rates)
MODEL_PRICING = {
    "gpt-5.2": {"input": 1.75, "output": 14.0},
    "gpt-5": {"input": 1.25, "output": 10.0},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "gpt-5-nano": {"input": 0.05, "output": 0.40},
    "gpt-4.1": {"input": 2.0, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "o3": {"input": 2.00, "output": 8.00},
    "claude-haiku-4-5-20251001": {"input": 1.0, "output": 5.0},
    "claude-sonnet-4-5-20250929": {"input": 3.0, "output": 15.0},
    "claude-opus-4-5-20251101": {"input": 5.0, "output": 25.0},
    "claude-sonnet-4-20250514": {"input": 3.0, "output": 15.0},
    "claude-3-7-sonnet-20250219": {"input": 3.0, "output": 15.0},
    "claude-opus-4-6": {"input": 5.0, "output": 25.0},
    "claude-opus-4-6-extended-thinking": {"input": 5.0, "output": 25.0},
    "claude-haiku-4-5-20251001-extended-thinking": {"input": 1.0, "output": 5.0},
    "claude-sonnet-4-5-20250929-extended-thinking": {"input": 3.0, "output": 15.0},
    "claude-opus-4-5-20251101-extended-thinking": {"input": 5.0, "output": 25.0},
    "gemini-3-pro-preview": {"input": 2.0, "output": 12.0},
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},
}

# Label position overrides by model_id (default: "top")
# Options: "left", "right", "bottom"
LABEL_POSITIONS = {
    "claude-haiku-4-5-20251001": "bottom",
    "claude-opus-4-5-20251101": "right",
    "gpt-5.2": "bottom",
    "gpt-4.1-nano": "right",
}

# Marker color overrides by model_id (falls back to provider color)
MARKER_COLORS = {
    # OpenAI 4.1 series
    "gpt-4.1": "#40cda8",
    "gpt-4.1-mini": "#40cda8",
    "gpt-4.1-nano": "#40cda8",
    # OpenAI 5 series
    "gpt-5": "#95e3cf",
    "gpt-5.2": "#95e3cf",
    "gpt-5-mini": "#95e3cf",
    "gpt-5-nano": "#95e3cf",
    # OpenAI other (4o, o3) use default provider color
}

# Provider default colors
PROVIDER_COLORS = {
    "openai": "#1e8c6f",
    "anthropic": "#d97706",
    "google": "#4285f4",
}

OUTPUTS_DIR = Path("outputs")
DATA_FILE = Path("data/oilbench_v1.jsonl")


@st.cache_data
def load_questions() -> dict[str, dict]:
    """Load benchmark questions from data file."""
    questions = {}
    if DATA_FILE.exists():
        with open(DATA_FILE, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    q = json.loads(line)
                    questions[q["id"]] = q
    return questions


@st.cache_data
def load_results(file_path: str) -> pd.DataFrame:
    """Load eval results from JSONL file."""
    records = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return pd.DataFrame(records)


def get_output_files() -> list[str]:
    """Get list of output JSONL files."""
    return sorted([f.name for f in OUTPUTS_DIR.glob("*.jsonl")], reverse=True)


def calculate_cost(row: pd.Series) -> float:
    """Calculate cost for a single result based on token usage."""
    usage = row.get("usage", {})
    if not usage:
        return 0.0
    input_tokens = usage.get("input_tokens", 0) or 0
    output_tokens = usage.get("output_tokens", 0) or 0
    reasoning_tokens = usage.get("reasoning_tokens", 0) or 0
    pricing = MODEL_PRICING[row["model_id"]]
    # Reasoning tokens billed at output rate
    return (
        input_tokens * pricing["input"]
        + (output_tokens + reasoning_tokens) * pricing["output"]
    ) / 1_000_000


def get_output_tokens(row: pd.Series) -> int:
    """Extract output tokens from usage dict."""
    usage = row.get("usage", {})
    if not usage:
        return 0
    return (usage.get("output_tokens", 0) or 0) + (
        usage.get("reasoning_tokens", 0) or 0
    )


def display_name(model_id: str) -> str:
    """Get display name for a model, using alias if available."""
    return MODEL_ALIASES.get(model_id, model_id)


def compute_model_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-model statistics."""
    df = df.copy()
    df["cost"] = df.apply(calculate_cost, axis=1)
    df["output_tokens"] = df.apply(get_output_tokens, axis=1)

    stats = (
        df.groupby("model_id")
        .agg(
            provider=("provider", "first"),
            total_questions=("correct", "count"),
            correct=("correct", "sum"),
            total_cost=("cost", "sum"),
            avg_latency_ms=("latency_ms", "mean"),
            total_output_tokens=("output_tokens", "sum"),
            max_output_tokens=("output_tokens", "max"),
        )
        .reset_index()
    )

    stats["display_name"] = stats["model_id"].apply(display_name)
    stats["accuracy"] = (stats["correct"] / stats["total_questions"] * 100).round(1)
    stats["cost_per_1k"] = (
        stats["total_cost"] / stats["total_questions"] * 1000
    ).round(4)
    return stats


def main():
    st.set_page_config(page_title="Oil-Bench Dashboard", layout="wide", page_icon="🛢️")

    st.markdown(
        """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Space+Grotesk:wght@400;600;700&display=swap');
    
    .stApp { background: linear-gradient(135deg, #0f0f23 0%, #1a1a2e 50%, #16213e 100%); }
    h1, h2, h3 { font-family: 'JetBrains Mono', monospace !important; color: #00d4aa !important; }
    .stSelectbox label, .stRadio label, .stRadio div[role="radiogroup"] label { color: #e6e6e6 !important; }
    .stRadio div[data-baseweb="radio"] { color: #e6e6e6 !important; }
    .metric-card {
        background: linear-gradient(145deg, #1e1e3f, #2a2a4a);
        border: 1px solid #00d4aa33;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .metric-value { font-size: 2rem; font-weight: 700; color: #00d4aa; font-family: 'JetBrains Mono', monospace; }
    .metric-label { font-size: 0.85rem; color: #c9d1e0; margin-top: 0.3rem; }
    .question-box {
        background: #1e1e3f;
        border-left: 4px solid #00d4aa;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        font-family: 'Space Grotesk', sans-serif;
    }
    .correct { border-left-color: #00d4aa !important; }
    .incorrect { border-left-color: #ff6b6b !important; }
    .response-label { font-size: 0.75rem; color: #c9d1e0; text-transform: uppercase; margin-top: 0.8rem; }
    .response-text { color: #e6e6e6; margin-top: 0.2rem; white-space: pre-wrap; }
    </style>
    """,
        unsafe_allow_html=True,
    )

    st.title("🛢️ Oil-Bench Eval Dashboard")

    output_files = get_output_files()
    if not output_files:
        st.error("No output files found in outputs/ directory")
        return

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Controls")
        selected_file = st.selectbox(
            "Select Run", output_files, help="Choose an eval run to analyze"
        )

    # Load data
    questions = load_questions()
    df = load_results(OUTPUTS_DIR / selected_file)

    if df.empty:
        st.warning("No results in selected file")
        return

    model_stats = compute_model_stats(df)

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-value">{len(df)}</div>
            <div class="metric-label">Total Responses</div>
        </div>""",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-value">{len(model_stats)}</div>
            <div class="metric-label">Models Tested</div>
        </div>""",
            unsafe_allow_html=True,
        )
    with col3:
        overall_acc = df["correct"].sum() / len(df) * 100
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-value">{overall_acc:.1f}%</div>
            <div class="metric-label">Overall Accuracy</div>
        </div>""",
            unsafe_allow_html=True,
        )
    with col4:
        total_cost = model_stats["total_cost"].sum()
        st.markdown(
            f"""<div class="metric-card">
            <div class="metric-value">${total_cost:.4f}</div>
            <div class="metric-label">Total Cost</div>
        </div>""",
            unsafe_allow_html=True,
        )

    st.divider()

    # Performance vs Cost scatter
    st.subheader("📊 Model Performance vs. Cost")

    # Compute per-model colors (override or provider default)
    model_stats["marker_color"] = model_stats.apply(
        lambda r: MARKER_COLORS.get(
            r["model_id"], PROVIDER_COLORS.get(r["provider"], "#888")
        ),
        axis=1,
    )
    color_map = dict(zip(model_stats["model_id"], model_stats["marker_color"]))

    fig = px.scatter(
        model_stats,
        x="total_cost",
        y="accuracy",
        size="total_questions",
        size_max=22,
        color="model_id",
        hover_name="display_name",
        hover_data={
            "accuracy": ":.1f",
            "total_cost": ":.4f",
            "avg_latency_ms": ":.0f",
            "total_output_tokens": ":,",
            "display_name": False,
            "model_id": False,
        },
        labels={
            "total_cost": "Benchmark Cost ($)",
            "accuracy": "Accuracy (%)",
            "total_output_tokens": "Total Output Tokens",
        },
        text="display_name",
        log_x=True,
        color_discrete_map=color_map,
    )
    position_map = {
        "left": "middle left",
        "right": "middle right",
        "bottom": "bottom center",
    }
    text_position_map = {
        model_id: position_map.get(LABEL_POSITIONS.get(model_id), "top center")
        for model_id in model_stats["model_id"]
    }

    fig.update_layout(
        plot_bgcolor="#1a1a2e",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c9d1e0", family="JetBrains Mono"),
        xaxis=dict(gridcolor="#2a2a4a", zerolinecolor="#2a2a4a"),
        yaxis=dict(gridcolor="#2a2a4a", zerolinecolor="#2a2a4a"),
        showlegend=False,
        height=630,
        margin=dict(r=200),
    )

    for trace in fig.data:
        model_id = trace.name
        trace.update(
            marker=dict(opacity=0.9),
            textfont=dict(size=10, color="#8a8aa0"),
            textposition=text_position_map.get(model_id, "top center"),
        )
    st.plotly_chart(fig, use_container_width=True)

    # Model stats table
    st.subheader("📋 Model Summary")
    display_stats = model_stats[
        [
            "display_name",
            "provider",
            "accuracy",
            "correct",
            "total_questions",
            "total_cost",
            "avg_latency_ms",
            "total_output_tokens",
            "max_output_tokens",
        ]
    ].copy()
    display_stats.columns = [
        "Model",
        "Provider",
        "Accuracy (%)",
        "Correct",
        "Total",
        "Cost ($)",
        "Avg Latency (ms)",
        "Total Output Tokens",
        "Max Output Tokens",
    ]
    display_stats = display_stats.sort_values("Accuracy (%)", ascending=False)
    st.dataframe(display_stats, use_container_width=True, hide_index=True)

    st.divider()

    # Question inspection
    st.subheader("🔍 Inspect Individual Responses")

    view_mode = st.radio("View by", ["Question", "Model"], horizontal=True)

    if view_mode == "Question":
        col1, col2, col3 = st.columns([2, 2, 1])
        with col1:
            question_ids = sorted(df["question_id"].unique())
            selected_question = st.selectbox("Select Question", question_ids)
        with col2:
            model_ids = sorted(df["model_id"].unique())
            selected_models = st.multiselect(
                "Filter Models", model_ids, default=model_ids
            )
        with col3:
            show_only = st.radio(
                "Show", ["All", "Correct", "Incorrect"], horizontal=True
            )

        if selected_question and selected_question in questions:
            q = questions[selected_question]
            normalized_answer = normalize(q["a"])
            q_text = html.escape(q["q"][:1000]).replace("$", "&#36;") + (
                "..." if len(q["q"]) > 1000 else ""
            )
            a_text = html.escape(str(q["a"])).replace("$", "&#36;")
            norm_text = html.escape(str(normalized_answer)).replace("$", "&#36;")
            st.markdown(
                f'<div class="question-box">'
                f'<div class="response-label">Question</div>'
                f'<div class="response-text">{q_text}</div>'
                f'<div class="response-label" style="margin-top: 1rem;">Expected Answer</div>'
                f'<div class="response-text" style="color: #00d4aa; font-weight: 600;">{a_text}</div>'
                f'<div class="response-label">Normalized</div>'
                f'<div class="response-text" style="color: #00d4aa;">{norm_text}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        filtered = df[
            (df["question_id"] == selected_question)
            & (df["model_id"].isin(selected_models))
        ].copy()

        if show_only == "Correct":
            filtered = filtered[filtered["correct"] == True]
        elif show_only == "Incorrect":
            filtered = filtered[filtered["correct"] == False]

    else:  # View by Model
        col1, col2 = st.columns([2, 1])
        with col1:
            model_ids = sorted(df["model_id"].unique())
            selected_model = st.selectbox("Select Model", model_ids)
        with col2:
            show_only = st.radio(
                "Show", ["All", "Correct", "Incorrect"], horizontal=True
            )

        filtered = df[df["model_id"] == selected_model].copy()
        if show_only == "Correct":
            filtered = filtered[filtered["correct"] == True]
        elif show_only == "Incorrect":
            filtered = filtered[filtered["correct"] == False]

        model_acc = filtered["correct"].mean() * 100 if len(filtered) > 0 else 0
        st.markdown(
            f"**{display_name(selected_model)}**: {len(filtered)} responses shown, {model_acc:.1f}% accuracy"
        )

    if filtered.empty:
        st.info("No responses match the current filters")
    else:
        for _, row in filtered.sort_values(
            (
                ["correct", "question_id"]
                if view_mode == "Model"
                else ["correct", "model_id"]
            ),
            ascending=[False, True],
        ).iterrows():
            status_class = "correct" if row["correct"] else "incorrect"
            status_icon = "✅" if row["correct"] else "❌"
            cost = calculate_cost(row)
            qid = row["question_id"]
            q = questions.get(qid, {})

            if view_mode == "Model":
                header_left = qid
                raw_q = q.get("q", "")
                question_text = html.escape(raw_q[:200]).replace("$", "&#36;") + (
                    "..." if len(raw_q) > 200 else ""
                )
                expected = html.escape(str(q.get("a", "N/A"))).replace("$", "&#36;")
            else:
                header_left = display_name(row["model_id"])
                question_text = None
                expected = None

            # Escape HTML and also $ to prevent LaTeX parsing conflicts
            response_escaped = html.escape(str(row["response_text"])).replace(
                "$", "&#36;"
            )
            normalized_escaped = html.escape(str(row["normalized_response"])).replace(
                "$", "&#36;"
            )
            norm_color = "#00d4aa" if row["correct"] else "#ff6b6b"
            status_text = "Correct" if row["correct"] else "Incorrect"

            parts = [
                f'<div class="question-box {status_class}">',
                '<div style="display: flex; justify-content: space-between; align-items: center;">',
                f'<span style="color: #00d4aa; font-weight: 600;">{html.escape(str(header_left))}</span>',
                f'<span>{status_icon} {status_text} | {row["latency_ms"]:.0f}ms | ${cost:.6f}</span>',
                "</div>",
            ]
            if question_text:
                parts.append(
                    f'<div class="response-label">Question</div><div class="response-text" style="color: #c9d1e0;">{question_text}</div>'
                )
            if expected:
                parts.append(
                    f'<div class="response-label">Expected</div><div class="response-text" style="color: #00d4aa;">{expected}</div>'
                )
            parts.extend(
                [
                    '<div class="response-label">Model Response</div>',
                    f'<div class="response-text">{response_escaped}</div>',
                    '<div class="response-label">Normalized</div>',
                    f'<div class="response-text" style="color: {norm_color};">{normalized_escaped}</div>',
                    "</div>",
                ]
            )
            st.markdown("".join(parts), unsafe_allow_html=True)

    # Question stats
    st.divider()
    st.subheader("📝 Question Stats")

    df_with_extra = df.copy()
    df_with_extra["cost"] = df_with_extra.apply(calculate_cost, axis=1)
    df_with_extra["output_tokens"] = df_with_extra.apply(get_output_tokens, axis=1)
    question_stats = (
        df_with_extra.groupby("question_id")
        .agg(
            correct=("correct", "sum"),
            total=("correct", "count"),
            total_cost=("cost", "sum"),
            total_output_tokens=("output_tokens", "sum"),
            max_output_tokens=("output_tokens", "max"),
        )
        .reset_index()
    )
    question_stats["accuracy"] = (
        question_stats["correct"] / question_stats["total"] * 100
    ).round(1)
    question_stats = question_stats[
        [
            "question_id",
            "accuracy",
            "correct",
            "total",
            "total_cost",
            "total_output_tokens",
            "max_output_tokens",
        ]
    ]
    question_stats.columns = [
        "Question ID",
        "Accuracy (%)",
        "Correct",
        "Total",
        "Cost ($)",
        "Total Output Tokens",
        "Max Output Tokens",
    ]
    question_stats = question_stats.sort_values("Accuracy (%)", ascending=True)
    st.dataframe(question_stats, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
