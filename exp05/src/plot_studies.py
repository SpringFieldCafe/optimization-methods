"""绘制实验 05 的导数检查、收敛与参数对照图。"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import seaborn as sns
from scipy.special import expit


BLUE, _, TEAL, ORANGE = sns.color_palette("colorblind", 4)
GREY = "#637386"
INK = "#1d2f43"
LOG_FLOOR = 1e-16
SERIES = {
    "newton": ("Damped Newton", TEAL, "o"),
    "gradient": ("Gradient descent", BLUE, None),
    "newton_far_start": ("Damped Newton, start at 5", ORANGE, "s"),
}
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "semibold",
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "text.color": INK,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": "#d7e0e8",
    "grid.alpha": 0.72,
    "grid.linewidth": 0.65,
    "lines.linewidth": 1.9,
    "legend.frameon": False,
}


def heading(fig, title):
    fig.suptitle(title, x=0.04, ha="left", fontsize=15, fontweight="bold")


def synthetic_features(features, labels):
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.1), layout="constrained")
    for index, (ax, feature) in enumerate(zip(axes.flat, features.T), start=1):
        bins = np.linspace(feature.min(), feature.max(), 20)
        for label, color in ((0, BLUE), (1, ORANGE)):
            values = feature[labels == label]
            sns.histplot(x=values, bins=bins, color=color, element="step", alpha=0.28, linewidth=1.35,
                         ax=ax, label=f"Class {label} (n={len(values)})")
        ax.set(title=f"x{index} · sample SD {np.std(feature, ddof=1):.2f}", xlabel="Feature value")
        if (index - 1) % 3 == 0:
            ax.set_ylabel("Training samples")
    axes[0, 0].legend(fontsize=8)
    heading(fig, "Synthetic training features by class")
    return fig


def derivative_and_curvature(rows, difference_steps, spectra):
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5), layout="constrained")
    errors, sensitivity, spectrum = axes
    indices = np.arange(len(rows))
    errors.semilogy(indices, np.maximum([r["gradient_absolute_error"] for r in rows], LOG_FLOOR),
                   "o-", color=BLUE, label="Gradient component")
    errors.semilogy(indices, np.maximum([r["hessian_column_max_error"] for r in rows], LOG_FLOOR),
                   "s-", color=ORANGE, label="Hessian column max")
    errors.set(xticks=indices, xticklabels=[r["parameter"] for r in rows],
               ylabel="Absolute error", title=r"Central differences at $\epsilon=10^{-6}$")
    errors.legend(fontsize=8)

    step_sizes = [r["step"] for r in difference_steps]
    for key, label, color, marker in (
        ("gradient_max_error", "Gradient max", BLUE, "o"),
        ("hessian_max_error", "Hessian max", ORANGE, "s"),
    ):
        sensitivity.loglog(step_sizes, [r[key] for r in difference_steps], color=color, marker=marker,
                           ms=4, label=label)
    sensitivity.set(xlabel="Difference step ε", ylabel="Maximum absolute error", title="Step-size sensitivity")
    sensitivity.legend(fontsize=8)

    ranks = [r["rank"] for r in spectra]
    for key, label, color, marker in (
        ("zero", "Zero start", BLUE, "o"),
        ("far", "Start at 5", ORANGE, "s"),
        ("solution", "Newton solution", TEAL, "D"),
    ):
        spectrum.semilogy(ranks, [r[key] for r in spectra], color=color, marker=marker, ms=4, label=label)
    spectrum.axhline(spectra[0]["lower_bound"], color=GREY, ls=":", label="λ lower bound")
    spectrum.axhline(spectra[0]["upper_bound"], color=GREY, ls="--", label="Global L")
    spectrum.set(xticks=ranks, xlabel="Eigenvalue rank", ylabel="Eigenvalue", title="Hessian spectra")
    spectrum.legend(fontsize=8)
    heading(fig, "Derivative accuracy and curvature bounds")
    return fig


def stable_functions(tails):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), layout="constrained")
    softplus, sigmoid = axes
    scores = np.linspace(-1000.0, 1000.0, 2001)
    softplus.plot(scores, np.logaddexp(0.0, scores), color=TEAL, label="Stable softplus")
    limit = np.log(np.finfo(float).max)
    softplus.axvspan(limit, scores[-1], color=ORANGE, alpha=0.14, label="Direct exp(s) overflows")
    softplus.scatter([row["score"] for row in tails], [row["softplus"] for row in tails],
                     color=TEAL, zorder=3, clip_on=False)
    softplus.set(xlabel="Score s", ylabel="log(1 + exp(s))", title="Softplus at extreme scores")
    softplus.legend(fontsize=8, loc="upper left")

    central = np.linspace(-12.0, 12.0, 400)
    sigmoid.plot(central, expit(central), color=BLUE)
    sigmoid.axhline(0.5, color=GREY, ls=":")
    sigmoid.set(xlabel="Score s", ylabel="Probability", title="Sigmoid near the decision threshold", ylim=(-0.04, 1.04))
    tail_values = "\n".join(f"expit({r['score']:+.0f}) = {r['sigmoid']:.0f}" for r in tails)
    sigmoid.text(0.05, 0.94, tail_values, transform=sigmoid.transAxes, va="top", fontsize=9,
                 bbox={"facecolor": "white", "edgecolor": "#d7e0e8", "boxstyle": "round,pad=0.35"})
    heading(fig, "Stable loss and probability evaluation")
    return fig


def convergence(traces, lam, tolerance):
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.3), layout="constrained")
    loss_ax, gradient_ax = axes
    cases = ("newton", "gradient")
    best = min(traces[key][0]["objective"][-1] for key in cases)
    for key in cases:
        history, _ = traces[key]
        name, color, marker = SERIES[key]
        steps = history["iteration"]
        label = f"{name} · {steps[-1]} steps"
        loss_ax.semilogy(steps, np.maximum(history["objective"] - best, LOG_FLOOR),
                        color=color, marker=marker, ms=4, label=label)
        gradient_ax.semilogy(steps, np.maximum(history["gradient_norm"], LOG_FLOOR),
                             color=color, marker=marker, ms=4, label=label)
    for ax in axes:
        ax.set_xscale("symlog", linthresh=2)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlim(left=0)
        ax.set_xlabel("Accepted updates")
    loss_ax.set(ylabel=r"Loss gap (display floor $10^{-16}$)", title="Objective gap")
    stopping_line = gradient_ax.axhline(tolerance, color=GREY, ls="--", lw=1.0, label="Gradient tolerance")
    gradient_ax.set(ylabel="Gradient 2-norm", title="First-order convergence")
    handles, labels = loss_ax.get_legend_handles_labels()
    fig.legend([*handles, stopping_line], [*labels, stopping_line.get_label()],
               loc="outside lower center", ncols=3, fontsize=9)
    heading(fig, f"Baseline convergence at λ = {lam:g}")
    return fig


def coefficient_trajectories(traces, names):
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.5), layout="constrained")
    colors = sns.color_palette("deep", n_colors=len(names))
    for ax, (key, (history, parameters)) in zip(axes, traces.items()):
        steps = history["iteration"]
        for index, name in enumerate(names):
            ax.plot(steps, parameters[:, index], color=colors[index], label=name,
                    ls="--" if index == 0 else "-")
        ax.axhline(0.0, color=GREY, lw=0.8, alpha=0.55)
        ax.set(title=SERIES[key][0], xlabel="Accepted updates")
        if key == "gradient":
            ax.set_xscale("symlog", linthresh=2)
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_xlim(left=0)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("Coefficient")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(names), fontsize=8)
    heading(fig, "Coefficient trajectories from each initial point")
    return fig


def newton_damping(traces, tolerance):
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.1), layout="constrained")
    loss_ax, gradient_ax, steps_ax, backtrack_ax = axes.flat
    for offset, (key, label) in zip((-0.18, 0.18), (("newton", "Start at 0"), ("newton_far_start", "Start at 5"))):
        history, _ = traces[key]
        _, color, marker = SERIES[key]
        iterations = history["iteration"]
        loss_ax.plot(iterations, history["objective"], color=color, marker=marker, ms=4, label=label)
        gradient_ax.semilogy(iterations, np.maximum(history["gradient_norm"], LOG_FLOOR),
                             color=color, marker=marker, ms=4)
        steps_ax.plot(iterations[:-1], history["accepted_step"][:-1], color=color, marker=marker, ms=4)
        counts = history["backtracks"][:-1]
        backtrack_ax.bar(iterations[:-1] + offset, counts, width=0.34, color=color,
                         label=f"{label} · {counts.sum()} total")
    for ax in axes.flat:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Iteration")
    loss_ax.set(ylabel="Regularized loss", title="Objective from each start")
    loss_ax.legend(fontsize=8)
    gradient_ax.axhline(tolerance, color=GREY, ls="--", lw=1.0)
    gradient_ax.set(ylabel="Gradient 2-norm", title="Gradient from each start")
    steps_ax.set(ylabel="Accepted α", title="Armijo step size", ylim=(0, 1.1))
    backtrack_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    backtrack_ax.set(ylabel="Step halvings", title="Backtracks per accepted update")
    backtrack_ax.legend(fontsize=8)
    heading(fig, "How the initial point changes Newton damping")
    return fig


def regularization_summary(rows):
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.7), layout="constrained")
    position = np.arange(len(rows))
    lambdas = [f"{r['lambda']:g}" for r in rows]
    for ax, (field, title, ylabel, color, fmt) in zip(axes.flat, (
        ("parameter_norm", "Coefficient shrinkage", "Parameter 2-norm", TEAL, ".3f"),
        ("training_accuracy", "Training classification", "Accuracy (%)", BLUE, ".2f"),
        ("iterations", "Solver work", "Newton updates", ORANGE, ".0f"),
        ("gradient_norm", "Terminal stationarity", "Gradient 2-norm", TEAL, ".2e"),
    )):
        values = np.array([r[field] for r in rows])
        if field == "training_accuracy":
            values *= 100
        if field == "iterations":
            bars = ax.bar(position, values, color=color, width=0.50)
            ax.bar_label(bars, fmt="%.0f", padding=3)
            ax.set_ylim(0, max(values) * 1.25)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        else:
            ax.plot(position, values, "o-", color=color)
            ax.margins(x=0.20, y=0.25)
            if field == "gradient_norm":
                ax.set_yscale("log")
            for x, y in zip(position, values):
                ax.annotate(f"{y:{fmt}}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
        ax.set(xticks=position, xticklabels=lambdas, xlabel="Regularization λ", ylabel=ylabel, title=title)
    heading(fig, "Effects of regularization on the same training samples")
    return fig


def regularization_paths(coefficients, histories, names, tolerance):
    fig, axes = plt.subplots(1, 2, figsize=(11.1, 4.5), layout="constrained")
    coefficient_ax, gradient_ax = axes
    lambdas = [row["lambda"] for row in coefficients]
    colors = sns.color_palette("deep", n_colors=len(names))
    for index, name in enumerate(names):
        coefficient_ax.semilogx(lambdas, [row[name] for row in coefficients], color=colors[index], marker="o",
                                ms=4, label=name, ls="--" if index == 0 else "-")
    coefficient_ax.axhline(0.0, color=GREY, lw=0.8, alpha=0.55)
    coefficient_ax.set(xticks=lambdas, xticklabels=[f"{value:g}" for value in lambdas],
                       xlabel="Regularization λ", ylabel="Coefficient", title="Fitted coefficients")
    coefficient_ax.legend(fontsize=8, ncols=2)
    for (value, history), color in zip(histories.items(), (ORANGE, TEAL, BLUE)):
        gradient_ax.semilogy(history[:, 0], np.maximum(history[:, 2], LOG_FLOOR), "o-",
                             color=color, ms=4, label=f"λ = {value:g}")
    gradient_ax.axhline(tolerance, color=GREY, ls="--", lw=1, label="Gradient tolerance")
    gradient_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    gradient_ax.set(xlabel="Accepted updates", ylabel="Gradient 2-norm", title="Newton convergence by λ")
    gradient_ax.legend(fontsize=8)
    heading(fig, "Regularization and fitted model trajectories")
    return fig


def training_predictions(rows, confusion):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained")
    predictions, matrix = axes
    bins = np.linspace(0.0, 1.0, 21)
    for label, color in ((0, BLUE), (1, ORANGE)):
        probabilities = [r["probability"] for r in rows if r["label"] == label]
        sns.histplot(x=probabilities, bins=bins, color=color, element="step", alpha=0.28, linewidth=1.5,
                     ax=predictions, label=f"True class {label}")
    predictions.axvline(0.5, color=GREY, ls="--", label="Threshold 0.5")
    predictions.set(xlabel="Estimated P(label = 1)", ylabel="Training samples", title="Score distribution by observed label")
    predictions.legend(fontsize=8)
    sns.heatmap(confusion, cmap=sns.light_palette(BLUE, as_cmap=True), vmin=0, vmax=confusion.max(),
                annot=True, fmt="d", annot_kws={"fontsize": 16, "fontweight": "bold"}, cbar=False,
                square=True, linewidths=0.8, linecolor="white", xticklabels=[0, 1], yticklabels=[0, 1], ax=matrix)
    accuracy = np.trace(confusion) / confusion.sum()
    matrix.set(xlabel="Predicted label", ylabel="Observed label",
               title=f"Training confusion matrix · {accuracy:.1%} accuracy")
    matrix.tick_params(axis="y", labelrotation=0)
    heading(fig, "Training predictions at the baseline regularization")
    return fig


def save_figures(directory, *, data, names, traces, derivatives, stable, regularization, training, lam, tolerance):
    comparisons, coefficients, histories = regularization
    jobs = {
        "synthetic_features.png": (synthetic_features, data),
        "derivative_and_curvature.png": (derivative_and_curvature, derivatives),
        "stable_functions.png": (stable_functions, (stable,)),
        "convergence.png": (convergence, (traces, lam, tolerance)),
        "coefficient_trajectories.png": (coefficient_trajectories, (traces, names)),
        "newton_damping.png": (newton_damping, (traces, tolerance)),
        "regularization_summary.png": (regularization_summary, (comparisons,)),
        "regularization_paths.png": (regularization_paths, (coefficients, histories, names, tolerance)),
        "training_predictions.png": (training_predictions, training),
    }
    directory.mkdir(parents=True, exist_ok=True)
    with sns.axes_style("whitegrid"), plt.rc_context(STYLE):
        for name, (plot, args) in jobs.items():
            fig = plot(*args)
            fig.savefig(directory / name, dpi=180, facecolor="white")
            plt.close(fig)
    return list(jobs)
