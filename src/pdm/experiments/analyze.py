"""Build every table, figure and summary number in ``results/`` from raw run outputs.

Nothing here trains a model, except that the shift study reloads saved models
to score other subsets. Running ``pdm analyze`` twice gives identical files.
"""

from __future__ import annotations

import itertools
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from pdm.config import ExperimentConfig
from pdm.data.cmapss import INFORMATIVE_SENSORS, load_subset
from pdm.data.windows import make_windows
from pdm.decision.policy import (
    HEADLINE_RATIO,
    LEAD_TIME,
    POLICY_ALPHA,
    EngineTrace,
    age_rule,
    build_traces,
    fleet_cost,
    oracle_result,
    run_to_failure_result,
    simulate_engine,
    threshold_rule,
    tune_threshold,
)
from pdm.evaluation.metrics import regression_report
from pdm.experiments.plotting import BAND, NEUTRAL, SERIES, new_figure, save
from pdm.experiments.store import Paths, UQData, load_runs, load_uq, write_table
from pdm.pipeline import prepare_subset
from pdm.shift.drift import detect_drift
from pdm.training.trainer import FittedModel
from pdm.uncertainty.conformal import (
    CONFORMAL_DELTA,
    ConformalCalibrator,
    gaussian_interval,
    interval_metrics,
)
from pdm.uncertainty.ensemble import ensemble_stats

logger = logging.getLogger(__name__)

MODEL_LABELS = {
    "ridge": "Ridge (window stats)",
    "lightgbm": "LightGBM (window stats)",
    "lstm": "LSTM",
    "attn_lstm": "LSTM + attention",
    "cnn": "1D CNN",
    "transformer": "Transformer",
}

# Published RMSE on the official test sets, as reported by each paper. Protocols
# (RUL cap, window, normalization, number of runs) differ, so these are context
# rather than a like-for-like comparison.
LITERATURE_RMSE: dict[str, dict[str, float]] = {
    "CNN, Babu et al. (2016)": {"FD001": 18.45, "FD002": 30.29, "FD003": 19.82, "FD004": 29.16},
    "LSTM, Zheng et al. (2017)": {"FD001": 16.14, "FD002": 24.49, "FD003": 16.18, "FD004": 28.17},
    "DCNN, Li et al. (2018)": {"FD001": 12.61, "FD002": 22.36, "FD003": 12.64, "FD004": 23.31},
}

UQ_METHODS = ("ensemble_gauss", "mc_dropout_gauss", "conformal_abs", "conformal_norm")
UQ_LABELS = {
    "ensemble_gauss": "Deep ensemble (Gaussian)",
    "mc_dropout_gauss": "MC dropout (Gaussian)",
    "conformal_abs": "Conformal, absolute score",
    "conformal_norm": "Conformal, ensemble-normalized",
}

POLICY_LABELS = {
    "age": "Fixed age (time-based)",
    "point": "Point RUL estimate",
    "ens_lower": "Ensemble lower bound",
    "conformal_lower": "Conformal lower bound",
}
FAILURE_COST_RATIOS = (2.0, 5.0, 10.0, 20.0, 50.0)


def _fmt(mean: float, std: float, digits: int = 2) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


# --------------------------------------------------------------------------- benchmark


def benchmark_summary(paths: Paths, cfg: ExperimentConfig) -> pd.DataFrame:
    rows = []
    for run in load_runs(paths, "benchmark"):
        job, m = run["meta"]["job"], run["meta"]["metrics"]
        rows.append(
            {
                "subset": job["subset"],
                "model": job["model"],
                "seed": job["seed"],
                "rmse": m["rmse"],
                "phm08": m["phm08"],
                "rmse_uncapped": run["meta"]["metrics_uncapped_target"]["rmse"],
                "val_rmse": float(np.min(run["val_history"]))
                if len(run["val_history"])
                else np.nan,
                "train_seconds": run["meta"]["train_seconds"],
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    agg = (
        df.groupby(["subset", "model"])
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            phm08_mean=("phm08", "mean"),
            phm08_std=("phm08", "std"),
            rmse_uncapped_mean=("rmse_uncapped", "mean"),
            train_seconds=("train_seconds", "mean"),
            n_seeds=("seed", "count"),
        )
        .reset_index()
    )
    order = {m: i for i, m in enumerate(cfg.models)}
    return agg.sort_values(
        ["subset", "model"], key=lambda s: s.map(order) if s.name == "model" else s
    ).reset_index(drop=True)


def write_benchmark(paths: Paths, cfg: ExperimentConfig, agg: pd.DataFrame) -> dict[str, Any]:
    if agg.empty:
        return {}
    subsets = [s for s in cfg.subsets if s in set(agg["subset"])]
    rmse_rows, score_rows = [], []
    for model in cfg.models:
        sub = agg[agg["model"] == model].set_index("subset")
        if sub.empty:
            continue
        rmse_rows.append(
            {
                "Model": MODEL_LABELS.get(model, model),
                **{
                    s: _fmt(sub.at[s, "rmse_mean"], sub.at[s, "rmse_std"])
                    for s in subsets
                    if s in sub.index
                },
            }
        )
        score_rows.append(
            {
                "Model": MODEL_LABELS.get(model, model),
                **{
                    s: _fmt(sub.at[s, "phm08_mean"], sub.at[s, "phm08_std"], 0)
                    for s in subsets
                    if s in sub.index
                },
            }
        )
    for name, values in LITERATURE_RMSE.items():
        rmse_rows.append(
            {"Model": f"*{name}, reported*", **{s: f"*{values[s]:.2f}*" for s in subsets}}
        )
    n_seeds = int(agg["n_seeds"].max())
    write_table(
        pd.DataFrame(rmse_rows),
        paths.tables / "benchmark_rmse",
        f"RMSE in cycles on the official test sets (last window per engine, true RUL "
        f"capped at {cfg.data.rul_cap:.0f}); mean ± std over {n_seeds} seeds. "
        "Italic rows are published numbers under their own protocols.",
    )
    write_table(
        pd.DataFrame(score_rows),
        paths.tables / "benchmark_phm08",
        f"PHM08 score (lower is better); mean ± std over {n_seeds} seeds.",
    )

    fig, axes = new_figure(10, 3.6, ncols=len(subsets), sharey=True)
    models = [m for m in cfg.models if m in set(agg["model"])]
    y = np.arange(len(models))
    for ax, subset in zip(axes, subsets, strict=False):
        sub = agg[agg["subset"] == subset].set_index("model").loc[models]
        for i, m in enumerate(models):
            color = SERIES[0] if m in ("lstm", "attn_lstm", "cnn", "transformer") else SERIES[1]
            ax.errorbar(
                sub.at[m, "rmse_mean"],
                i,
                xerr=sub.at[m, "rmse_std"],
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=1.5,
                capsize=0,
                markersize=6,
            )
        best = LITERATURE_RMSE["DCNN, Li et al. (2018)"][subset]
        ax.axvline(best, color=NEUTRAL, linewidth=1, linestyle="--")
        ax.set_title(subset)
        ax.set_yticks(y, [MODEL_LABELS[m] for m in models])
        ax.set_xlabel("Test RMSE (cycles)")
        ax.invert_yaxis()
    axes[0].plot([], [], "o", color=SERIES[0], label="Deep sequence model")
    axes[0].plot([], [], "o", color=SERIES[1], label="Classical, window features")
    axes[0].plot([], [], "--", color=NEUTRAL, linewidth=1, label="Li et al. (2018), reported")
    fig.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    save(fig, paths.figures / "benchmark_rmse.png")

    best_rows = agg.loc[agg.groupby("subset")["rmse_mean"].idxmin()]
    return {
        "best_by_subset": {
            r.subset: {
                "model": r.model,
                "rmse": round(r.rmse_mean, 2),
                "rmse_std": round(r.rmse_std, 2),
                "phm08": round(r.phm08_mean, 1),
            }
            for r in best_rows.itertuples()
        }
    }


def write_ablations(paths: Paths, cfg: ExperimentConfig, agg: pd.DataFrame) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    out: dict[str, Any] = {}
    if not agg.empty and {"lstm", "attn_lstm"} <= set(agg["model"]):
        for subset in cfg.subsets:
            a = agg[(agg.subset == subset) & (agg.model == "lstm")]
            b = agg[(agg.subset == subset) & (agg.model == "attn_lstm")]
            if len(a) and len(b):
                rows.append(
                    {
                        "Ablation": "Attention pooling",
                        "Subset": subset,
                        "Without": _fmt(a.rmse_mean.iloc[0], a.rmse_std.iloc[0]),
                        "With": _fmt(b.rmse_mean.iloc[0], b.rmse_std.iloc[0]),
                        "Change (cycles)": round(b.rmse_mean.iloc[0] - a.rmse_mean.iloc[0], 2),
                    }
                )
    # The window and normalization ablations are run on the uncertainty-study model.
    model = cfg.uq_model
    base = agg[agg.model == model].set_index("subset") if not agg.empty else pd.DataFrame()
    ablations = (
        ("window50", "Window 50 instead of 30", True),
        ("no_condition_norm", "Per-regime normalization", False),
    )
    for variant, label, without_is_base in ablations:
        runs = load_runs(paths, "benchmark", variant)
        if not runs or base.empty:
            continue
        v = (
            pd.DataFrame(
                [
                    {"subset": r["meta"]["job"]["subset"], "rmse": r["meta"]["metrics"]["rmse"]}
                    for r in runs
                ]
            )
            .groupby("subset")["rmse"]
            .agg(["mean", "std"])
        )
        for subset in v.index:
            if subset not in base.index:
                continue
            b_m, b_s = base.at[subset, "rmse_mean"], base.at[subset, "rmse_std"]
            v_m, v_s = v.at[subset, "mean"], v.at[subset, "std"]
            if without_is_base:
                without, with_ = (b_m, b_s), (v_m, v_s)
            else:
                without, with_ = (v_m, v_s), (b_m, b_s)
            rows.append(
                {
                    "Ablation": f"{label} ({MODEL_LABELS[model]})",
                    "Subset": subset,
                    "Without": _fmt(*without),
                    "With": _fmt(*with_),
                    "Change (cycles)": round(with_[0] - without[0], 2),
                }
            )
            out[f"{variant}_{subset}"] = round(with_[0] - without[0], 2)
    if rows:
        write_table(
            pd.DataFrame(rows),
            paths.tables / "ablations",
            "Test RMSE (cycles), mean ± std over seeds. Negative change = the component helps.",
        )
    return out


# --------------------------------------------------------------------------- uncertainty


def uq_intervals(d: UQData, alpha: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    h_mu, h_sd = d.hold_stats
    t_mu, t_sd = d.test_stats
    out = {"ensemble_gauss": gaussian_interval(t_mu, t_sd, alpha)}
    if d.test_mc is not None:
        out["mc_dropout_gauss"] = gaussian_interval(d.test_mc.mean(0), d.test_mc.std(0), alpha)
    absolute = ConformalCalibrator.fit(d.hold_y, h_mu, score="absolute")
    out["conformal_abs"] = absolute.interval(t_mu, None, alpha)
    normalized = ConformalCalibrator.fit(d.hold_y, h_mu, h_sd, "normalized", CONFORMAL_DELTA)
    out["conformal_norm"] = normalized.interval(t_mu, t_sd, alpha)
    return out


def write_uncertainty(paths: Paths, cfg: ExperimentConfig) -> dict[str, Any]:
    data = {s: d for s in cfg.subsets if (d := load_uq(paths, s)) is not None}
    if not data:
        return {}
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for subset, d in data.items():
        t_mu, _ = d.test_stats
        acc = regression_report(d.test_y, t_mu)
        for method, (lo, hi) in uq_intervals(d, 0.1).items():
            m = interval_metrics(d.test_y, lo, hi, 0.1)
            rows.append(
                {
                    "Subset": subset,
                    "Method": UQ_LABELS[method],
                    "Coverage (target 90%)": f"{100 * m['coverage']:.1f}%",
                    "Mean width (cycles)": round(m["width"], 1),
                    "Interval score": round(m["interval_score"], 1),
                }
            )
            summary[f"{subset}_{method}"] = {k: round(v, 3) for k, v in m.items()}
        summary[f"{subset}_ensemble_rmse"] = round(acc["rmse"], 2)
    write_table(
        pd.DataFrame(rows),
        paths.tables / "uncertainty",
        f"90% intervals for a {len(next(iter(data.values())).test_members)}-member "
        f"{MODEL_LABELS.get(cfg.uq_model, cfg.uq_model)} ensemble on the official test "
        "sets. Conformal methods are calibrated on held-out run-to-failure engines. "
        "Interval score = width + (2/alpha) x miss distance; lower is better.",
    )

    # Calibration curves.
    levels = np.linspace(0.5, 0.95, 10)
    fig, axes = new_figure(10, 3.2, ncols=len(data), sharey=True)
    for ax, (subset, d) in zip(axes, data.items(), strict=False):
        ax.plot([0.5, 0.95], [0.5, 0.95], color=NEUTRAL, linewidth=1, linestyle="--")
        for i, method in enumerate(UQ_METHODS):
            cov = []
            for lvl in levels:
                ivs = uq_intervals(d, 1 - lvl)
                if method not in ivs:
                    break
                lo, hi = ivs[method]
                cov.append(interval_metrics(d.test_y, lo, hi, 1 - lvl)["coverage"])
            if len(cov) == len(levels):
                ax.plot(
                    levels, cov, color=SERIES[i], marker="o", markersize=3, label=UQ_LABELS[method]
                )
        ax.set_title(subset)
        ax.set_xlabel("Nominal coverage")
    axes[0].set_ylabel("Empirical coverage (test)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    save(fig, paths.figures / "calibration_curves.png")

    # Conditional coverage by true RUL bucket, pooled across subsets.
    edges = [0, 25, 50, 75, 100, 126]
    fig, axes = new_figure(6.5, 3.4)
    ax = axes[0]
    width = 0.38
    for k, method in enumerate(("conformal_abs", "conformal_norm")):
        ys, hs = [], []
        for d in data.values():
            lo, hi = uq_intervals(d, 0.1)[method]
            ys.append(d.test_y)
            hs.append((d.test_y >= lo) & (d.test_y <= hi))
        y, hit = np.concatenate(ys), np.concatenate(hs)
        cov = [hit[(y >= a) & (y < b)].mean() for a, b in itertools.pairwise(edges)]
        x = np.arange(len(cov)) + (k - 0.5) * width
        ax.bar(x, cov, width=width - 0.04, color=SERIES[2 + k], label=UQ_LABELS[method])
    ax.axhline(0.9, color=NEUTRAL, linestyle="--", linewidth=1)
    ax.set_xticks(
        np.arange(len(edges) - 1), [f"{a}-{min(b, 125)}" for a, b in itertools.pairwise(edges)]
    )
    ax.set_xlabel("True RUL at the prediction (cycles)")
    ax.set_ylabel("Coverage of 90% interval")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower left")
    ax.set_title("Coverage by remaining life, all subsets pooled")
    save(fig, paths.figures / "conditional_coverage.png")

    # Example: test engines with intervals, FD001 (or first subset).
    d = data.get("FD001", next(iter(data.values())))
    t_mu, _ = d.test_stats
    lo, hi = uq_intervals(d, 0.1)["conformal_norm"]
    order = np.argsort(d.test_y)
    fig, axes = new_figure(8, 3.6)
    ax = axes[0]
    xs = np.arange(len(order))
    ax.vlines(
        xs,
        lo[order],
        hi[order],
        color=BAND,
        alpha=0.35,
        linewidth=2.2,
        label="90% conformal interval",
    )
    ax.plot(xs, t_mu[order], "o", color=SERIES[0], markersize=3.5, label="Ensemble prediction")
    ax.plot(xs, d.test_y[order], color=SERIES[1], linewidth=1.8, label="True RUL (capped)")
    ax.set_xlabel("Test engines, sorted by true RUL")
    ax.set_ylabel("RUL (cycles)")
    ax.set_title(f"{d.subset}: predictions and calibrated intervals on all test engines")
    ax.legend(loc="upper left")
    save(fig, paths.figures / "test_intervals_fd001.png")

    # Example trajectory on a held-out engine.
    h_mu, h_sd = d.hold_stats
    cal = ConformalCalibrator.fit(d.hold_y, h_mu, h_sd, "normalized", CONFORMAL_DELTA)
    unit = np.unique(d.hold_unit)[0]
    mask = d.hold_unit == unit
    lo_h, hi_h = cal.interval(h_mu[mask], h_sd[mask], 0.1)
    fig, axes = new_figure(7, 3.4)
    ax = axes[0]
    c = d.hold_cycle[mask]
    ax.fill_between(c, lo_h, hi_h, color=BAND, alpha=0.18, linewidth=0, label="90% interval")
    ax.plot(c, h_mu[mask], color=SERIES[0], label="Ensemble prediction")
    ax.plot(c, d.hold_y[mask], color=SERIES[1], label="True RUL (capped)")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("RUL (cycles)")
    ax.set_title(f"{d.subset} engine {unit}: prediction along its life (in-sample calibration)")
    ax.legend(loc="upper right")
    save(fig, paths.figures / "engine_trajectory.png")
    return summary


# --------------------------------------------------------------------------- policies


def policy_results(d: UQData, ratio: float) -> dict[str, dict[str, float]]:
    """Two-fold evaluation: tune thresholds (and calibrate) on one half of the
    held-out engines, evaluate on the other half, then swap."""
    mu, sd = d.hold_stats
    units = np.unique(d.hold_unit)
    folds = [units[0::2], units[1::2]]
    z = float(norm.ppf(1 - POLICY_ALPHA))
    rul_grid = np.arange(0, 121, 2.0)
    age_grid = np.arange(60, 401, 2.0)
    outcomes: dict[str, list[Any]] = {k: [] for k in POLICY_LABELS}
    all_traces: list[EngineTrace] = []
    for k in range(2):
        tune_units, eval_units = folds[k], folds[1 - k]
        tune_mask = np.isin(d.hold_unit, tune_units)
        cal = ConformalCalibrator.fit(
            d.hold_y[tune_mask], mu[tune_mask], sd[tune_mask], "normalized", CONFORMAL_DELTA
        )
        stats = {
            "point": mu,
            "ens_lower": np.maximum(mu - z * sd, 0),
            "conformal_lower": cal.lower(mu, sd, POLICY_ALPHA),
        }
        traces = build_traces(d.hold_unit, d.hold_cycle, d.hold_y_true, stats)
        tune = [t for t in traces if t.unit in set(tune_units.tolist())]
        evals = [t for t in traces if t.unit in set(eval_units.tolist())]
        all_traces += evals
        for name in POLICY_LABELS:
            rule = age_rule if name == "age" else threshold_rule(name)
            grid = age_grid if name == "age" else rul_grid
            tau = tune_threshold(tune, rule, grid, LEAD_TIME, ratio)
            outcomes[name] += [simulate_engine(t, rule(t, tau), LEAD_TIME) for t in evals]
    oracle = oracle_result(all_traces, LEAD_TIME, ratio)
    rtf = run_to_failure_result(all_traces, ratio)
    res: dict[str, dict[str, float]] = {}
    for name, outs in outcomes.items():
        fr = fleet_cost(outs, ratio)
        res[name] = {
            "relative_cost": fr.cost_rate / oracle.cost_rate,
            "failure_rate": fr.failure_rate,
            "wasted_life": fr.mean_wasted_life,
        }
    res["run_to_failure"] = {
        "relative_cost": rtf.cost_rate / oracle.cost_rate,
        "failure_rate": 1.0,
        "wasted_life": 0.0,
    }
    res["oracle"] = {"relative_cost": 1.0, "failure_rate": 0.0, "wasted_life": 1.0}
    return res


def write_policies(paths: Paths, cfg: ExperimentConfig) -> dict[str, Any]:
    data = {s: d for s in cfg.subsets if (d := load_uq(paths, s)) is not None}
    if not data:
        return {}
    by_ratio = {s: {r: policy_results(d, r) for r in FAILURE_COST_RATIOS} for s, d in data.items()}
    rows = []
    labels = {**POLICY_LABELS, "run_to_failure": "Run to failure", "oracle": "Oracle"}
    for subset, res in by_ratio.items():
        for name, v in res[HEADLINE_RATIO].items():
            rows.append(
                {
                    "Subset": subset,
                    "Policy": labels[name],
                    "Cost vs oracle": f"{v['relative_cost']:.2f}x",
                    "Unplanned failures": f"{100 * v['failure_rate']:.0f}%",
                    "Mean unused life (cycles)": round(v["wasted_life"], 1),
                }
            )
    n_engines = {s: len(np.unique(d.hold_unit)) for s, d in data.items()}
    write_table(
        pd.DataFrame(rows),
        paths.tables / "policies",
        "Simulated on held-out run-to-failure engines ("
        + ", ".join(f"{s}: {n}" for s, n in n_engines.items())
        + f"); failure cost = "
        f"{HEADLINE_RATIO:.0f}x planned replacement, {LEAD_TIME}-cycle lead time. Each "
        "policy's threshold is tuned on one half of the engines and evaluated on the "
        "other half (two-fold). Cost is long-run cost per operating cycle relative to "
        "perfect foresight.",
    )
    fig, axes = new_figure(10, 3.3, ncols=len(by_ratio), sharey=True)
    for ax, (subset, res) in zip(axes, by_ratio.items(), strict=False):
        ratios = list(res)
        for i, name in enumerate(POLICY_LABELS):
            ax.plot(
                ratios,
                [res[r][name]["relative_cost"] for r in ratios],
                marker="o",
                markersize=3.5,
                color=SERIES[i],
                label=POLICY_LABELS[name],
            )
        ax.set_xscale("log")
        ax.set_xticks(ratios, [f"{r:g}" for r in ratios])
        ax.minorticks_off()
        ax.set_title(subset)
        ax.set_xlabel("Failure cost / planned cost")
    axes[0].set_ylabel("Cost per cycle vs oracle")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    save(fig, paths.figures / "policy_cost.png")
    return {
        s: {
            f"ratio_{r:g}": {
                k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in res[r].items()
            }
            for r in res
        }
        for s, res in by_ratio.items()
    }


# --------------------------------------------------------------------------- shift


def write_shift(paths: Paths, cfg: ExperimentConfig, data_dir: str | None) -> dict[str, Any]:
    source = "FD001"
    model_dir = Path(cfg.artifact_dir) / "uq" / "default" / source / cfg.uq_model
    model_files = sorted(model_dir.glob("seed*"))
    src_uq = load_uq(paths, source)
    if len(model_files) < 2 or src_uq is None:
        return {}
    models = [FittedModel.load(f) for f in model_files]
    src = prepare_subset(source, cfg, "uq", data_dir)
    h_mu, h_sd = src_uq.hold_stats
    cal = ConformalCalibrator.fit(src_uq.hold_y, h_mu, h_sd, "normalized", CONFORMAL_DELTA)
    raw_src = load_subset(source, data_dir)
    fit_rows = raw_src.train[raw_src.train.unit.isin(np.unique(src.fit.unit))]
    ref_frame = src.normalizer.transform(fit_rows)
    rows, out = [], {}
    for target, what in (
        ("FD001", "none (held-out engines)"),
        ("FD003", "new fault mode"),
        ("FD002", "new operating conditions"),
    ):
        tgt = prepare_subset(target, cfg, "uq", data_dir, normalizer=src.normalizer)
        members = np.stack([m.predict(tgt.test.x) for m in models])
        mu, sd = ensemble_stats(members)
        lo, hi = cal.interval(mu, sd, 0.1)
        acc = regression_report(tgt.test.y, mu)
        cov = interval_metrics(tgt.test.y, lo, hi, 0.1)
        # Drift is measured on complete run-to-failure trajectories: the source's own
        # held-out engines (the no-shift control) or the target's training engines.
        # Truncated test engines are younger on average and would look "drifted" to
        # the domain classifier even without any shift.
        raw_t = load_subset(target, data_dir)
        if target == source:
            hold_units = np.unique(src_uq.hold_unit)
            cur_rows = raw_t.train[raw_t.train.unit.isin(hold_units)]
        else:
            cur_rows = raw_t.train
        cur_frame = src.normalizer.transform(cur_rows)
        cur_windows = make_windows(
            cur_frame, INFORMATIVE_SENSORS, cfg.data.window, cfg.data.rul_cap
        )
        drift = detect_drift(ref_frame, cur_frame, src.fit, cur_windows, INFORMATIVE_SENSORS)
        in_domain = load_uq(paths, target)
        in_rmse = (
            regression_report(in_domain.test_y, in_domain.test_stats[0])["rmse"]
            if in_domain is not None
            else np.nan
        )
        rows.append(
            {
                "Train on FD001, test on": target,
                "Shift": what,
                "RMSE": round(acc["rmse"], 2),
                "RMSE if trained on target": round(in_rmse, 2),
                "90% coverage": f"{100 * cov['coverage']:.0f}%",
                "Mean ensemble std": round(float(sd.mean()), 2),
                "Drifted sensors (KS)": drift.n_drifted_sensors,
                "Domain AUC": round(drift.domain_auc, 2),
                "AUC p-value": round(drift.domain_pvalue, 2),
                "Drift flagged": "yes" if drift.drift_detected else "no",
            }
        )
        out[target] = {
            "rmse": round(acc["rmse"], 2),
            "rmse_in_domain": round(float(in_rmse), 2),
            "coverage90": round(cov["coverage"], 3),
            "mean_sigma": round(float(sd.mean()), 2),
            **drift.as_dict(),
        }
    write_table(
        pd.DataFrame(rows),
        paths.tables / "shift",
        f"{len(models)}-member {MODEL_LABELS.get(cfg.uq_model, cfg.uq_model)} ensemble "
        "trained and calibrated on FD001 only, applied to other subsets' official test "
        "sets with FD001 preprocessing. Drift detectors compare FD001 fit engines with "
        "complete run-to-failure engines of the target (FD001: its held-out engines, "
        "the no-shift control): KS test on each engine's first 30 cycles (Bonferroni, "
        "effect > 0.1, on per-engine means) and the engine-grouped cross-validated AUC "
        "of a classifier separating the two fleets' windows, with an engine-level "
        "permutation p-value (99 permutations; flag at p <= 0.01).",
    )
    return out


# --------------------------------------------------------------------------- entry point


def analyze_all(cfg: ExperimentConfig, data_dir: str | None = None) -> dict[str, Any]:
    paths = Paths(Path(cfg.output_dir))
    agg = benchmark_summary(paths, cfg)
    summary: dict[str, Any] = {
        "config": {
            "window": cfg.data.window,
            "rul_cap": cfg.data.rul_cap,
            "seeds": list(cfg.seeds),
            "uq_model": cfg.uq_model,
        },
        "benchmark": write_benchmark(paths, cfg, agg),
        "ablations": write_ablations(paths, cfg, agg),
    }
    logger.info("benchmark tables written")
    summary["uncertainty"] = write_uncertainty(paths, cfg)
    logger.info("uncertainty tables written")
    summary["policies"] = write_policies(paths, cfg)
    logger.info("policy tables written")
    summary["shift"] = write_shift(paths, cfg, data_dir)
    logger.info("shift tables written")
    (paths.root / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary
