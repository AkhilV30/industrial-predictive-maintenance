"""Interactive demo: calibrated RUL and maintenance decisions on NASA C-MAPSS test engines.

Run locally with ``make demo`` (``streamlit run demo/app.py``). The app needs the
exported bundles in ``models/`` (committed) and the C-MAPSS files, which it
downloads and checksums on first start if they are missing.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.data.cmapss import load_subset, resolve_data_dir  # noqa: E402
from pdm.serving.bundle import RULPredictor  # noqa: E402

MODELS = ROOT / "models"
RESULTS = ROOT / "results"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"

st.set_page_config(page_title="Calibrated RUL for turbofan engines", layout="wide")


@st.cache_resource(show_spinner="Downloading NASA C-MAPSS (one time)...")
def ensure_data() -> Path:
    data_dir = resolve_data_dir()
    if not (data_dir / "test_FD001.txt").exists():
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "download_cmapss.py"), "--dest", str(data_dir)],
            check=True,
        )
    return data_dir


@st.cache_resource(show_spinner="Loading model bundle...")
def predictor(subset: str) -> RULPredictor:
    return RULPredictor(MODELS / subset)


@st.cache_data
def test_frame(subset: str) -> pd.DataFrame:
    return load_subset(subset, ensure_data()).test


def engine_chart(traj: pd.DataFrame, truth: pd.Series, threshold: float, upto: int) -> go.Figure:
    shown = traj[traj.cycle <= upto]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pd.concat([shown.cycle, shown.cycle[::-1]]),
            y=pd.concat([shown.interval_high, shown.interval_low[::-1]]),
            fill="toself",
            fillcolor="rgba(37,125,224,0.15)",
            line={"width": 0},
            name="90% conformal interval",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(x=shown.cycle, y=shown.rul, name="Predicted RUL", line={"color": BLUE})
    )
    fig.add_trace(
        go.Scatter(
            x=shown.cycle,
            y=shown.rul_lower_bound,
            name="Lower bound used by the policy",
            line={"color": ORANGE, "dash": "dot"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=truth.index,
            y=truth.values,
            name="True RUL (capped at 125)",
            line={"color": MUTED, "dash": "dash", "width": 1.5},
        )
    )
    fig.add_hline(
        y=threshold,
        line={"color": INK, "width": 1},
        annotation_text=f"replace threshold ({threshold:.0f})",
        annotation_position="top left",
    )
    fig.update_layout(
        height=420,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        xaxis_title="Cycle",
        yaxis_title="Remaining useful life (cycles)",
        legend={"orientation": "h", "y": -0.2},
        plot_bgcolor="white",
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor="#e6e6e6")
    fig.update_yaxes(gridcolor="#e6e6e6", rangemode="tozero")
    return fig


def explorer() -> None:
    subsets = sorted(p.name for p in MODELS.iterdir() if (p / "manifest.json").exists())
    if not subsets:
        st.error("No bundles in models/. Run `make reproduce` (or `make uq export`) first.")
        return
    left, right = st.columns([1, 3])
    with left:
        subset = st.selectbox("Fleet (C-MAPSS subset)", subsets)
        pred = predictor(subset)
        frame = test_frame(subset)
        units = sorted(frame.unit.unique())
        unit = st.selectbox("Test engine", units, index=min(30, len(units) - 1))
        engine = frame[frame.unit == unit].sort_values("cycle")
        first, last = int(engine.cycle.iloc[0]), int(engine.cycle.iloc[-1])
        lo_cycle = min(first + pred.window - 1, last)
        upto = st.slider("Observed up to cycle", lo_cycle, last, last) if lo_cycle < last else last
        level = st.select_slider("Interval level", [0.8, 0.9, 0.95], value=0.9)

    history = engine[engine.cycle <= upto].drop(columns=["unit", "rul"])
    now = pred.predict(history, level=level)
    traj = pred.trajectory(engine.drop(columns=["unit", "rul"]), level=level)
    truth = engine.set_index("cycle")["rul"].clip(upper=pred.cap)

    with right:
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted RUL", f"{now.rul:.0f} cycles")
        c2.metric(f"{level:.0%} interval", f"{now.interval_low:.0f} – {now.interval_high:.0f}")
        c3.metric(f"P(failure within {now.risk_horizon} cycles)", f"{now.failure_probability:.1%}")
        if now.maintenance_recommended:
            st.warning(
                f"**Order a replacement.** The lower bound ({now.rul_lower_bound:.0f} cycles) "
                f"is at or below the threshold of {now.replace_threshold:.0f}."
            )
        else:
            st.success(
                f"**Keep running.** The lower bound ({now.rul_lower_bound:.0f} cycles) is "
                f"above the threshold of {now.replace_threshold:.0f}."
            )
        st.plotly_chart(engine_chart(traj, truth, now.replace_threshold, upto), width="stretch")
        actual = float(truth.loc[upto])
        st.caption(
            f"True RUL at cycle {upto}: {actual:.0f} cycles (capped). The policy orders a "
            f"replacement once the {1 - pred.policy['alpha']:.0%} lower bound falls to "
            f"{now.replace_threshold:.0f} cycles, which leaves {pred.policy['lead_time']} "
            "cycles of lead time. The threshold was tuned on held-out run-to-failure engines "
            f"at a {pred.policy['failure_cost_ratio']:.0f}:1 failure-to-planned cost ratio."
        )
    with st.expander("Model bundle"):
        st.json(pred.info)


def results() -> None:
    summary = RESULTS / "summary.json"
    if summary.exists():
        with st.expander("summary.json"):
            st.json(json.loads(summary.read_text()))
    for name, title in [
        ("benchmark_rmse", "Benchmark: test RMSE (official protocol, mean ± std over 5 seeds)"),
        ("uncertainty", "Uncertainty: coverage and width of 90% intervals"),
        ("policies", "Maintenance policies: cost per cycle relative to an oracle"),
        ("shift", "Distribution shift: FD001 model on new fault modes and conditions"),
        ("retrain", "Drift-triggered retraining: champion vs challenger"),
    ]:
        table = RESULTS / "tables" / f"{name}.md"
        if table.exists():
            st.subheader(title)
            st.markdown(table.read_text())
    figures = sorted((RESULTS / "figures").glob("*.png"))
    for fig in figures:
        st.image(str(fig), caption=fig.stem.replace("_", " "))


st.title("Calibrated remaining-useful-life for turbofan engines")
st.write(
    "A deep ensemble trained on NASA C-MAPSS predicts how many cycles an engine has left. "
    "Split conformal prediction turns that into intervals with a coverage guarantee, and a "
    "cost-aware policy decides when to order a replacement."
)
tab1, tab2 = st.tabs(["Engine explorer", "Results"])
with tab1:
    explorer()
with tab2:
    results()
