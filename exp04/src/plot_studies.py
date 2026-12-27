"""绘制实验 04 的输入、对照和最优性验证图。"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


BLUE = "#256496"
TEAL = "#18766D"
ORANGE = "#B44E2D"
GREY = "#606F80"
COLORS = (BLUE, ORANGE, TEAL)
LOG_FLOOR = 1e-16


def matrix_panel(fig, ax, matrix, title, xlabel, ylabel, decimals):
    limit = np.max(np.abs(matrix))
    panel = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.grid(False)
    ticks = np.arange(len(matrix))
    ax.set(xticks=ticks, yticks=ticks, xticklabels=ticks + 1, yticklabels=ticks + 1,
           title=title, xlabel=xlabel, ylabel=ylabel)
    for (row, column), value in np.ndenumerate(matrix):
        color = "white" if abs(value) > 0.58 * limit else "#243345"
        ax.text(column, row, f"{value:.{decimals}f}", ha="center", va="center", fontsize=6.5, color=color)
    fig.colorbar(panel, ax=ax, shrink=0.84, pad=0.025)


def model_inputs(draws, covariance, returns, eigenvalues, gamma):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0), layout="constrained")
    draws_ax, cov_ax, returns_ax, spectrum_ax = axes.flat
    matrix_panel(fig, draws_ax, draws, "Standard normal draws", "Asset", "Draw", 1)
    matrix_panel(fig, cov_ax, covariance, "Covariance matrix", "Asset", "Asset", 3)
    number = np.arange(1, len(returns) + 1)
    bars = returns_ax.bar(number, returns, color=BLUE)
    returns_ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    returns_ax.set(xticks=number, xlabel="Asset", ylabel="Synthetic mean return",
                   title="Mean return inputs", ylim=(0, returns.max() * 1.20))
    spectrum_ax.plot(number, eigenvalues, "o-", color=BLUE, label="Covariance")
    spectrum_ax.plot(number, gamma * eigenvalues, "s-", color=ORANGE, label="Baseline Hessian")
    spectrum_ax.axhline(0.01, color=GREY, ls=":", label="Covariance lower bound")
    spectrum_ax.set(xticks=number, xlabel="Eigenvalue rank", ylabel="Eigenvalue",
                    title="Covariance and Hessian spectra")
    spectrum_ax.legend(frameon=False, fontsize=8)
    return fig


def projection_comparison(projection):
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.0), layout="constrained")
    components, distances = axes
    rows = projection["rows"]
    position = np.arange(3)
    inputs = projection["input"]
    labels = ["Input", rows[0]["method"], rows[1]["method"]]
    points = [inputs, *[[row[f"weight_{i}"] for i in (1, 2, 3)] for row in rows]]
    for offset, label, vector, color in zip((-0.24, 0.0, 0.24), labels, points, (GREY, TEAL, ORANGE)):
        bars = components.bar(position + offset, vector, width=0.22, color=color, label=label)
        components.bar_label(bars, labels=[f"{v:.3g}" for v in vector], padding=3, fontsize=8)
    components.axhline(0, color=GREY, lw=1)
    components.set(xticks=position, xticklabels=["1", "2", "3"], xlabel="Coordinate",
                   ylabel="Component", title="Input and feasible vectors", ylim=(-0.56, 1.52))
    components.legend(frameon=False, loc="upper left", fontsize=8)
    squared_distances = [row["squared_distance"] for row in rows]
    bars = distances.bar([0, 1], squared_distances, color=[TEAL, ORANGE], width=0.56)
    distances.bar_label(bars, fmt="%.6f", padding=4)
    distances.set(xticks=[0, 1], xticklabels=["Euclidean\nprojection", "Clip and\nnormalize"],
                  ylabel="Squared distance to input", title="Distance comparison", ylim=(0, 0.42))
    return fig


def weights_and_kkt(rows, multiplier):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
    weights, kkt = axes
    number = np.array([row["asset"] for row in rows])
    pg = np.array([row["pg_weight"] for row in rows])
    reference = [row["reference_weight"] for row in rows]
    slacks = np.array([row["dual_slack"] for row in rows])
    zero = pg <= 1e-8
    weights.bar(number - 0.16, pg, width=0.30, color=BLUE, label="Projected gradient")
    weights.bar(number + 0.16, reference, width=0.30, color=ORANGE, label="SLSQP")
    weights.axhline(1 / len(rows), color=GREY, ls=":", label="Equal-weight start")
    weights.scatter(number[zero], np.zeros(np.count_nonzero(zero)), marker="x", color=GREY, zorder=4)
    weights.set(xticks=number, xlabel="Asset", ylabel="Weight", title="Baseline and independent reference")
    weights.set_ylim(bottom=-0.025 * pg.max())
    weights.legend(frameon=False, fontsize=8)
    kkt.bar(number, slacks, color=[ORANGE if item else TEAL for item in zero])
    kkt.scatter(number[~zero], slacks[~zero], color=TEAL, zorder=5, label="Positive weight")
    kkt.scatter(number[zero], slacks[zero], color=ORANGE, zorder=5, label="Zero weight")
    kkt.axhline(0, color=GREY, lw=1)
    kkt.set(xticks=number, xlabel="Asset", ylabel="Gradient plus budget multiplier",
            title=f"KKT multipliers (budget multiplier {multiplier:.6g})")
    kkt.set_ylim(bottom=-0.025 * slacks.max())
    kkt.legend(frameon=False, fontsize=8)
    return fig


def baseline_checks(rows):
    fig, ax = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    rows = rows[::-1]
    y = np.arange(len(rows))
    ratios = [row["value"] / row["limit"] for row in rows]
    positions = np.maximum(ratios, 1e-10)
    ax.scatter(positions, y, color=TEAL, zorder=3)
    ax.axvline(1, color=ORANGE, ls="--")
    for pos, level, row in zip(positions, y, rows):
        value = f"{row['value']:.2e}" if row["value"] else "0"
        offset = -9 if pos > 1e-3 else 8
        alignment = "right" if pos > 1e-3 else "left"
        ax.annotate(value, (pos, level), xytext=(offset, 0), textcoords="offset points",
                    va="center", ha=alignment, fontsize=9)
    ax.set_xscale("log")
    ax.set(xlim=(3e-11, 3), yticks=y, yticklabels=[row["metric"] for row in rows],
           xlabel="Measured value divided by limit (zeros shown at the left)", title="Baseline numerical checks")
    ax.set_ylim(-0.25, len(rows) - 0.44)
    ax.annotate("Handout limit", (1, len(rows) - 0.73), xytext=(-7, 0),
                textcoords="offset points", ha="right", va="center", color=ORANGE, fontsize=8)
    return fig


def risk_comparison(cases):
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.8), layout="constrained")
    heatmap, *metrics = axes.flat
    gammas = [case["gamma"] for case in cases]
    weights = np.array([case["weights"] for case in cases])
    image = heatmap.imshow(weights, cmap="Blues", aspect="auto", vmin=0, vmax=weights.max())
    heatmap.grid(False)
    for (row, column), value in np.ndenumerate(weights):
        heatmap.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if value > 0.65 * weights.max() else "#243345")
    asset = np.arange(weights.shape[1])
    heatmap.set(xticks=asset, xticklabels=asset + 1, yticks=np.arange(len(gammas)),
                yticklabels=[f"{value:g}" for value in gammas], title="Weights by asset", xlabel="Asset", ylabel="Gamma")
    fig.colorbar(image, ax=heatmap, shrink=0.8, pad=0.025)
    series = (
        ("synthetic_return", "Synthetic return", "Mean return", ".4f"),
        ("variance", "Synthetic risk", "Variance", ".4f"),
        ("positive_weights", "Support size", "Positive weights", "d"),
        ("iterations", "Solver work", "Iterations", "d"),
        ("step_size", "Selected step sizes", "Alpha = 1/L", ".4g"),
    )
    for ax, (key, title, ylabel, fmt) in zip(metrics, series):
        values = [case[key] for case in cases]
        ax.plot(gammas, values, "o-", color=BLUE)
        for gamma, value in zip(gammas, values):
            x_offset = -4 if gamma == gammas[-1] else 4
            align = "right" if gamma == gammas[-1] else "left"
            ax.annotate(format(value, fmt), (gamma, value), xytext=(x_offset, 5),
                        textcoords="offset points", fontsize=7, ha=align)
        ax.set(xticks=gammas, xticklabels=[f"{gamma:g}" for gamma in gammas],
               xlabel="Gamma", ylabel=ylabel, title=title)
        ax.margins(x=0.13, y=0.25)
        if key == "step_size":
            ax.set_ylim(bottom=0)
    return fig


def risk_convergence(cases, histories, tolerance):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), layout="constrained")
    gaps, residuals = axes
    for case, history, color in zip(cases, histories, COLORS):
        label = f"Gamma {case['gamma']:g}"
        gap = np.maximum(history[:, 1] - history[-1, 1], LOG_FLOOR)
        gaps.semilogy(history[:, 0], gap, color=color, label=label)
        residuals.semilogy(history[:, 0], np.maximum(history[:, 2], LOG_FLOOR), color=color, label=label)
    gaps.set(xlabel="Iteration", ylabel="Gap to own final value (display floor 1e-16)",
             title="Within-run objective decrease")
    residuals.axhline(tolerance, color=GREY, ls=":", label="Stopping tolerance")
    residuals.set(xlabel="Iteration", ylabel="Projected gradient norm", title="Convergence by risk parameter")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    return fig


def step_comparison(cases, histories, reference, tolerance):
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.5), layout="constrained")
    objective, residuals, lengths, iterations, terminal, agreement = axes.flat
    labels = [f"{case['step_factor']:g}/L" for case in cases]
    for label, history, color in zip(labels, histories, (ORANGE, BLUE)):
        objective.plot(history[:, 0], history[:, 1], color=color, label=label)
        residuals.semilogy(history[:, 0], np.maximum(history[:, 2], LOG_FLOOR), color=color, label=label)
    objective.axhline(reference, color=GREY, ls=":", label="SLSQP")
    objective.set(xlabel="Iteration", ylabel="Objective value", title="Objective traces")
    residuals.axhline(tolerance, color=GREY, ls=":", label="Stopping tolerance")
    residuals.set(xlabel="Iteration", ylabel="Projected gradient norm", title="Projected-gradient traces")
    for ax in (objective, residuals):
        ax.legend(frameon=False, fontsize=8)
    for ax, key, title, ylabel, fmt in (
        (lengths, "step_size", "Actual step", "Alpha", "%.5g"),
        (iterations, "iterations", "Iterations to stop", "Iterations", "%.0f"),
    ):
        bars = ax.bar(labels, [case[key] for case in cases], color=[ORANGE, BLUE], width=0.55)
        ax.bar_label(bars, fmt=fmt, padding=3)
        ax.margins(y=0.2)
        ax.set(title=title, ylabel=ylabel)
    norms = np.array([case["mapping_norm"] for case in cases])
    bars = terminal.bar(labels, norms / tolerance, color=[ORANGE, BLUE], width=0.55)
    terminal.bar_label(bars, labels=[f"{value:.2e}" for value in norms], padding=3, fontsize=8)
    terminal.axhline(1, color=GREY, ls=":")
    terminal.set(title="Terminal mapping norm", ylabel="Norm / stopping tolerance", ylim=(0, 1.24))

    gaps = [abs(case["objective"] - reference) for case in cases]
    shown = np.maximum(gaps, LOG_FLOOR)
    agreement.scatter(labels, shown, c=[ORANGE, BLUE], s=47, zorder=3)
    for label, value, point in zip(labels, gaps, shown):
        agreement.annotate(f"{value:.2e}", (label, point), xytext=(0, 8),
                           textcoords="offset points", ha="center", fontsize=8)
    agreement.set_yscale("log")
    agreement.axhline(1e-8, color=GREY, ls=":", label="Handout limit")
    agreement.set(title="Terminal objective agreement", ylabel="Absolute gap to SLSQP",
                  ylim=(LOG_FLOOR / 4, 4e-8), xlim=(-0.30, 1.30))
    agreement.legend(frameon=False, loc="center", fontsize=8)
    return fig


def step_weight_trajectories(cases, paths, weight_history):
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.1), layout="constrained")
    asset_colors = plt.get_cmap("tab10").colors
    top = max(path.max() for path in paths) * 1.10
    for ax, case, path in zip(axes[0], cases, paths, strict=True):
        for asset, weight in enumerate(path.T, 1):
            ax.plot(weight, color=asset_colors[asset - 1], label=f"Asset {asset}")
        ax.set(xlabel="Iteration", ylabel="Weight", ylim=(0, top),
               title=f"{case['step_factor']:g}/L: all weights through iteration {case['iterations']}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False, fontsize=8)

    counts_ax, zero_ax = axes[1]
    cutoff = weight_history["positive_weight_cutoff"]
    records = weight_history["cases"]
    focus_end = max(record["support_changes"][-1]["iteration"] for record in records) + 3
    zero_assets = np.flatnonzero(np.all(np.array([path[-1] for path in paths]) <= cutoff, axis=0))
    for case, path, record, color, line in zip(cases, paths, records, (ORANGE, BLUE), ("--", "-"), strict=True):
        label = f"{case['step_factor']:g}/L"
        window = path[:focus_end + 1]
        counts = np.count_nonzero(window > cutoff, axis=1)
        counts_ax.step(np.arange(len(window)), counts, where="post", color=color, ls=line, label=label)
        for event in record["support_changes"][1:]:
            step = event["iteration"]
            counts_ax.scatter(step, counts[step], color=color, s=25, zorder=4)
        for asset in zero_assets:
            zero_ax.plot(window[:, asset], color=asset_colors[asset], ls=line,
                         label=f"Asset {asset + 1}, {label}")

    counts_ax.set(xlabel="Early iteration", ylabel="Number of positive weights",
                  title=f"Positive weights above {cutoff:g}", xlim=(0, focus_end))
    counts_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    counts_ax.legend(frameon=False, fontsize=8)
    zero_ax.set(xlabel="Early iteration", ylabel="Weight", title="Assets with zero final weight",
                xlim=(0, focus_end), ylim=(-0.006, 0.14))
    zero_ax.legend(frameon=False, fontsize=8, ncol=2)
    return fig


def save_figures(output, draws, covariance, returns, summary, risk_histories, step_histories, weight_paths):
    output.mkdir(parents=True, exist_ok=True)
    model, parameters = summary["model"], summary["parameters"]
    tol = parameters["mapping_tolerance"]
    risks, steps = summary["risk_cases"], summary["step_cases"]
    panels = (
        ("model_inputs.png", model_inputs,
         (draws, covariance, returns, np.asarray(model["covariance_eigenvalues"]), parameters["default_gamma"])),
        ("projection_comparison.png", projection_comparison, (summary["projection"],)),
        ("weights_and_kkt.png", weights_and_kkt, (summary["kkt_by_asset"], summary["kkt_multiplier"])),
        ("baseline_checks.png", baseline_checks, (summary["baseline_checks"],)),
        ("risk_comparison.png", risk_comparison, (risks,)),
        ("risk_convergence.png", risk_convergence, (risks, risk_histories, tol)),
        ("step_comparison.png", step_comparison, (steps, step_histories, summary["baseline"]["reference_objective"], tol)),
        ("step_weight_trajectories.png", step_weight_trajectories,
         (steps, weight_paths, summary["step_weight_history"])),
    )
    style = {
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "grid.color": "#E3E9F0", "grid.linewidth": 0.7,
        "axes.titlepad": 8.0, "font.size": 9.5, "figure.facecolor": "white",
    }
    with plt.rc_context(style):
        for filename, draw, args in panels:
            fig = draw(*args)
            fig.savefig(output / filename, dpi=180)
            plt.close(fig)
    return [filename for filename, _, _ in panels]
