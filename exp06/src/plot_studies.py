"""将实验六的基准曲线和参数对照保存为可嵌入报告的图。"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import seaborn as sns

BLUE = "#0F4D92"
RED = "#B64342"
GRAY = "#666666"
FLOOR = 1e-16


def save(fig, path):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D6DCE3", linewidth=0.65, alpha=0.65)
    sns.despine(fig=fig)
    fig.tight_layout(pad=1.25)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def baseline(path, histories, truth, fitted, metrics):
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.55))
    reference = metrics["qp_reference_objective"]
    for method, color, style in (("ista", RED, "--"), ("fista", BLUE, "-")):
        k, obj, mapping = np.asarray(histories[method]).T
        options = dict(color=color, linestyle=style, linewidth=1.8, label=method.upper())
        sns.lineplot(x=k, y=np.maximum(np.abs(obj - reference), FLOOR), ax=axes[0], **options)
        sns.lineplot(x=k, y=np.maximum(mapping, FLOOR), ax=axes[1], **options)
    axes[0].set(
        yscale="log", title="(a) Convergence", xlabel="Iteration", ylabel=r"$|F(w_k)-F_{\mathrm{QP}}|$"
    )
    axes[0].legend(loc="upper right")
    axes[1].set(yscale="log", title="(b) Stationarity", xlabel="Iteration", ylabel=r"$\|G_\alpha(w_k)\|_2$")
    axes[1].axhline(metrics["mapping_tolerance"], color=GRAY, linestyle=":", linewidth=1.3)
    axes[1].get_legend().remove()
    x = np.arange(1, len(truth) + 1)
    sns.scatterplot(
        x=x,
        y=truth,
        marker="o",
        s=54,
        facecolor="none",
        edgecolor=GRAY,
        linewidth=1.2,
        label="Truth",
        ax=axes[2],
    )
    sns.scatterplot(x=x, y=fitted, marker="D", s=23, color=BLUE, linewidth=0, label="FISTA", ax=axes[2])
    axes[2].set(
        title="(c) Coefficients", xlabel="Feature (1-based)", ylabel="Coefficient", xticks=[1, 10, 20, 30, 40]
    )
    axes[2].legend(loc="upper right")
    save(fig, path)


def threshold_curve(path, example):
    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    tau = example["threshold"]
    x = np.array([-2.3, -tau, tau, 2.3])
    y = np.array([-2.3 + tau, 0.0, 0.0, 2.3 - tau])
    ax.axvspan(-tau, tau, color=BLUE, alpha=0.09)
    ax.plot([-2.3, 2.3], [-2.3, 2.3], color=GRAY, linestyle=":", linewidth=1.2)
    sns.lineplot(x=x, y=y, ax=ax, color=BLUE, label="Soft-threshold")
    sns.scatterplot(
        x=example["input"], y=example["output"], ax=ax, color=RED, s=56, label="Five checked inputs", zorder=4
    )
    ax.set(xlabel=r"Input $v$", ylabel=r"$S_{0.5}(v)$", xlim=(-2.35, 2.35))
    ax.legend(loc="upper left")
    save(fig, path)


def fista_changes(path, history, increase_threshold):
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    k, obj, _ = np.asarray(history).T
    change = np.diff(obj)
    rises = change > increase_threshold
    sns.lineplot(x=k[1:], y=change, color=BLUE, linewidth=1.5, ax=ax)
    if rises.any():
        sns.scatterplot(
            x=k[1:][rises],
            y=change[rises],
            color=RED,
            s=24,
            label=rf"$\Delta F>10^{{-13}}$ ({rises.sum()} steps)",
            ax=ax,
            zorder=4,
        )
    ax.axhline(0, color=GRAY, linewidth=0.7)
    ax.set(xlabel="Iteration", ylabel=r"$F(w_k)-F(w_{k-1})$")
    ax.set_yscale("symlog", linthresh=increase_threshold)
    ax.set_yticks([-1e-1, -1e-5, -1e-9, 0, 1e-9, 1e-6, 1e-3])
    save(fig, path)


def regularization_tradeoff(path, cases):
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 3.3))
    lambdas = [row["lambda"] for row in cases]
    panels = (
        ("nonzero_coefficients", "Nonzero coefficients", "(a) Sparsity"),
        ("training_rmse", "Training RMSE", "(b) Fit"),
        ("coefficient_error_l2", r"$\|w-w_{\mathrm{true}}\|_2$", "(c) Recovery"),
    )
    for ax, (key, label, title) in zip(axes, panels):
        sns.lineplot(
            x=lambdas,
            y=[row[key] for row in cases],
            marker="o",
            markersize=7,
            linewidth=1.8,
            color=BLUE,
            ax=ax,
        )
        ax.set(xlabel=r"Regularization $\lambda$", ylabel=label, title=title, xticks=lambdas)
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig, path)


def tolerance_stops(path, history, cases):
    fig, ax = plt.subplots(figsize=(7.4, 3.35))
    k, _, mapping = np.asarray(history).T
    sns.lineplot(x=k, y=np.maximum(mapping, FLOOR), color=BLUE, linewidth=1.8, ax=ax)
    for row, color in zip(cases, (RED, BLUE)):
        exponent = int(np.log10(row["tolerance"]))
        ax.axhline(row["tolerance"], color=color, linewidth=0.9, linestyle=":")
        sns.scatterplot(
            x=[row["iterations"]],
            y=[max(row["mapping_norm"], FLOOR)],
            ax=ax,
            color=color,
            s=62,
            zorder=4,
            label=rf"$10^{{{exponent}}}$ stop (k={row['iterations']})",
        )
    ax.set(yscale="log", xlabel="FISTA iteration", ylabel=r"$\|G_\alpha(w_k)\|_2$")
    ax.legend(loc="upper right")
    save(fig, path)


def zero_threshold(path, gradient_abs, metrics):
    fig, ax = plt.subplots(figsize=(8.2, 3.45))
    features = np.arange(1, len(gradient_abs) + 1)
    sns.barplot(x=features, y=gradient_abs, native_scale=True, color=BLUE, errorbar=None, width=0.83, ax=ax)
    threshold = metrics["lambda_threshold"]
    used = metrics["lambda_used"]
    ax.axhline(threshold, color=RED, linestyle="--", linewidth=1.4, label=rf"$\lambda_0$ = {threshold:.4f}")
    ax.axhline(used, color=GRAY, linestyle=":", linewidth=1.4, label=rf"$2\lambda_0$ = {used:.4f}")
    ax.set(
        xlabel="Feature (1-based)",
        ylabel=r"$|[A^\mathsf{T}b/m]_i|$",
        ylim=(0, 1.17 * used),
        xticks=[1, 5, 10, 15, 20, 25, 30, 35, 40],
    )
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.66))
    save(fig, path)


def save_figures(output_dir, histories, truth, fitted, gradient_abs, metrics):
    figures = output_dir / "figures"
    figures.mkdir(exist_ok=True)
    style = {
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.frameon": False,
    }
    with sns.axes_style("ticks"), sns.plotting_context("notebook"), plt.rc_context(style):
        baseline(output_dir / "figure.png", histories, truth, fitted, metrics)
        threshold_curve(figures / "soft_threshold.png", metrics["soft_threshold_example"])
        fista_changes(figures / "fista_changes.png", histories["fista"], metrics["increase_threshold"])
        regularization_tradeoff(figures / "regularization.png", metrics["regularization_comparisons"])
        tolerance_stops(figures / "tolerance.png", histories["fista"], metrics["tolerance_comparisons"])
        zero_threshold(figures / "zero_threshold.png", gradient_abs, metrics["zero_threshold"])
