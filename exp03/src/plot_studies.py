"""为实验 03 的默认解、容量变化与最优边生成图像。"""

from __future__ import annotations

import lab03_linear_programming as lab
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#1d5d90"
TEAL = "#007b71"
ORANGE = "#b84e26"
GREY = "#526479"
LIGHT_BLUE = "#dcecf7"


def feasible_axes(ax, vertices):
    xx = np.linspace(0.0, 3.6, 201)
    ax.fill(*vertices.T, facecolor=LIGHT_BLUE, label="Feasible region", zorder=0)
    for row, capacity, color in zip(lab.RESOURCE_USE, lab.CAPACITY, (BLUE, TEAL)):
        coefficient = "" if row[0] == 1 else f"{row[0]:g}"
        label = rf"${coefficient}x_1+x_2={capacity:g}$"
        ax.plot(xx, (capacity - row[0] * xx) / row[1], color=color, lw=1.6, label=label)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.scatter(*vertices.T, color=GREY, s=20, zorder=4)
    ax.set(xlim=(-0.16, 3.6), ylim=(-0.16, 5.28), xlabel="$x_1$", ylabel="$x_2$")
    ax.set_aspect("equal", adjustable="box")


def feasible_region(vertices, baseline):
    fig, ax = plt.subplots(figsize=(7.3, 5.4), layout="constrained")
    feasible_axes(ax, vertices)
    x = baseline["optimal_production"]
    value = baseline["optimal_profit"]
    xx = np.linspace(0.0, 3.6, 201)
    ax.plot(xx, (value - lab.PROFIT[0] * xx) / lab.PROFIT[1], "--", color=ORANGE,
            lw=1.5, label=rf"$3x_1+2x_2={value:g}$")
    ax.scatter(*x, s=170, marker="*", color=ORANGE, edgecolors="white", linewidth=0.6, zorder=5)
    offsets = ((7, 9), (-58, 8), (9, 7), (36, 21))
    for point, offset in zip(vertices, offsets):
        first, second = point
        text = f"({first:g}, {second:g})\nProfit {lab.PROFIT @ point:g}"
        ax.annotate(text, point, xytext=offset, textcoords="offset points", color="#253447", fontsize=9)
    ax.set_title("Feasible region and vertex profits", loc="left", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    return fig


def optimality_checks(baseline):
    fig, (resources_ax, checks_ax) = plt.subplots(
        1, 2, figsize=(10.4, 3.65), gridspec_kw={"width_ratios": (1, 1.25)}, layout="constrained"
    )
    slack = np.asarray(baseline["resource_slacks"])
    used = lab.CAPACITY - slack
    index = np.arange(2)
    resources_ax.barh(index, used, color=BLUE, height=0.46, label="Used")
    resources_ax.barh(index, slack, left=used, color=LIGHT_BLUE, height=0.46, label="Slack")
    for i, (use, cap) in enumerate(zip(used, lab.CAPACITY)):
        resources_ax.text(use / 2, i, f"{use:g} of {cap:g}", ha="center", va="center", color="white")
    resources_ax.set(yticks=index, yticklabels=["Resource 1", "Resource 2"], xlabel="Capacity units",
                     title="Both capacity constraints bind", xlim=(0, lab.CAPACITY.max() * 1.06), ylim=(-0.55, 1.55))
    resources_ax.invert_yaxis()

    fields = (
        ("primal_violation", "Primal feasibility"),
        ("dual_violation", "Dual feasibility"),
        ("stationarity_residual", "Stationarity"),
        ("complementarity_residual", "Complementarity"),
        ("duality_gap", "Duality gap"),
    )
    values = np.array([baseline[key] for key, _ in fields])
    normalized = values / lab.TOL
    y = np.arange(len(fields))
    checks_ax.axvline(1, ls="--", color=ORANGE, lw=1.4, label="Tolerance")
    checks_ax.scatter(normalized, y, color=TEAL, s=33, zorder=4)
    for position, level, value in zip(normalized, y, values):
        checks_ax.annotate(f"{value:g}", (position, level), xytext=(7, 0),
                           textcoords="offset points", va="center", color=TEAL)
    checks_ax.set(yticks=y, yticklabels=[label for _, label in fields], xlim=(-0.04, 1.08),
                  ylim=(-0.5, len(fields) - 0.5), xlabel=rf"Residual divided by {lab.TOL:.0e}",
                  title=f"Primal profit {baseline['optimal_profit']:g} equals dual bound {baseline['dual_upper_bound']:g}")
    checks_ax.invert_yaxis()
    return fig


def small_perturbations(rows):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.2, 3.95), layout="constrained")
    for resource, ax in enumerate(axes, start=1):
        subset = [row for row in rows if row["resource"] == resource]
        delta = [row["delta_capacity"] for row in subset]
        ax.loglog(delta, [row["predicted_profit_change"] for row in subset], "--",
                  color=GREY, lw=1.5, label="Shadow-price prediction")
        ax.scatter(delta, [row["actual_profit_change"] for row in subset],
                   s=49, facecolor="white", edgecolor=TEAL, linewidth=1.6, label="HiGHS", zorder=4)
        worst = max(row["absolute_prediction_error"] for row in subset)
        ax.set(title=f"Resource {resource}   |   Max error {worst:.2e}", xlabel=r"Capacity increment $\delta$")
        ax.set_xticks(delta, [f"{value:g}" for value in delta])
    axes[0].set_ylabel("Profit increase")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    return fig


def capacity_panels(models, ylabel):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.0, 4.0), layout="constrained")
    for model, ax in zip(models, axes):
        ax.axvline(model["breakpoint_delta"], ls=":", color=GREY, lw=1.2)
        ax.set(xlim=(-0.06, 4.12), xticks=np.arange(5), xlabel=r"Capacity increment $\delta$",
               title=f"Resource {model['resource']}   |   Breakpoint at {model['breakpoint_delta']:g}")
    axes[0].set_ylabel(ylabel)
    return fig, axes


def profit_breakpoints(sweep, models):
    fig, axes = capacity_panels(models, "Profit increase")
    for model, ax in zip(models, axes):
        rows = [row for row in sweep if row["resource"] == model["resource"]]
        deltas = [row["delta_capacity"] for row in rows]
        ax.plot(deltas, [row["predicted_profit_change"] for row in rows], "--",
                lw=1.5, color=ORANGE, label="Initial shadow-price prediction")
        ax.plot(deltas, [row["analytic_profit_change"] for row in rows],
                lw=2.2, color=BLUE, label="Piecewise profit")
        cases = [row for row in rows if row["requested_case"]]
        ax.scatter([row["delta_capacity"] for row in cases], [row["actual_profit_change"] for row in cases],
                   s=31, facecolor="white", edgecolor=BLUE, linewidth=1.2, zorder=4, label="HiGHS requested cases")
        case_two = next(row for row in cases if row["delta_capacity"] == 2.0)
        gain = case_two["actual_profit_change"]
        ax.annotate(f"$\\delta=2$  Gain {gain:g}", (2, gain), xytext=(7, -23),
                    textcoords="offset points", color=BLUE,
                    arrowprops={"arrowstyle": "-", "color": BLUE, "lw": 0.8})
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    return fig


def production_paths(sweep, models):
    fig, axes = capacity_panels(models, "Optimal production")
    for model, ax in zip(models, axes):
        rows = [row for row in sweep if row["resource"] == model["resource"]]
        deltas = [row["delta_capacity"] for row in rows]
        for i, color in enumerate((BLUE, ORANGE), start=1):
            ax.plot(deltas, [row[f"new_x{i}"] for row in rows], color=color, lw=2.0, label=f"$x_{i}$")
        breakpoint = model["breakpoint_delta"]
        bound = model["first_active_lower_bound"][-1]
        ax.scatter([breakpoint], [0], color=GREY, s=30, zorder=4)
        ax.annotate(f"$x_{bound}=0$", (breakpoint, 0), xytext=(10, 12),
                    textcoords="offset points", color=GREY,
                    arrowprops={"arrowstyle": "-", "color": GREY, "lw": 0.8})
        ax.set_ylim(-0.19, 5.34)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    return fig


def shadow_price_paths(sweep, models):
    fig, axes = capacity_panels(models, "Profit per unit of resource")
    for model, ax in zip(models, axes):
        cases = [row for row in sweep if row["resource"] == model["resource"] and row["requested_case"]]
        breakpoint = model["breakpoint_delta"]
        for index, (color, marker) in enumerate(((BLUE, "o"), (ORANGE, "s"))):
            before = model["shadow_prices_before"][index]
            after = model["shadow_prices_after"][index]
            style = "--" if index == 1 else "-"
            ax.plot([0.0, breakpoint], [before, before], color=color, ls=style, lw=2.0,
                    label=f"Resource {index + 1} price")
            ax.plot([breakpoint, cases[-1]["delta_capacity"]], [after, after], color=color, ls=style, lw=2.0)
            ax.scatter([row["delta_capacity"] for row in cases],
                       [row[f"shadow_price_{index + 1}"] for row in cases], marker=marker,
                       s=27 if index == 0 else 16, facecolor="white", edgecolor=color, zorder=4)
        ax.set_ylim(-0.17, 3.3)
        ax.set_yticks(np.arange(4))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("One-sided prices and HiGHS values at the requested capacities", fontweight="bold")
    return fig


def optimal_edge(vertices, alternate):
    fig, (region_ax, profits_ax) = plt.subplots(
        1, 2, figsize=(10.2, 4.8), gridspec_kw={"width_ratios": (1, 1.28)}, layout="constrained"
    )
    feasible_axes(region_ax, vertices)
    edge = np.asarray(alternate["edge_endpoints"])
    chosen = alternate["selected_production"]
    region_ax.plot(*edge.T, color=ORANGE, lw=4.4, solid_capstyle="round", zorder=3)
    region_ax.scatter(*edge.T, color=ORANGE, s=34, zorder=5)
    region_ax.scatter(*chosen, s=140, marker="*", color=ORANGE, edgecolors="white", linewidth=0.6, zorder=6)
    region_ax.annotate(f"HiGHS selected\n({chosen[0]:g}, {chosen[1]:g})", chosen, xytext=(1.55, 4.25),
                       arrowprops={"arrowstyle": "->", "color": GREY, "lw": 0.9}, color="#253447")
    region_ax.set_title("Optimal edge for $p=(2,2)$", fontweight="bold")
    positions = np.arange(len(vertices))
    vectors = (lab.PROFIT, np.asarray(alternate["profit_vector"]))
    for shift, vector, color in zip((-0.19, 0.19), vectors, (BLUE, ORANGE)):
        bars = profits_ax.bar(positions + shift, vertices @ vector, width=0.35, color=color,
                              label=f"$p=({vector[0]:g},{vector[1]:g})$")
        profits_ax.bar_label(bars, fmt="%g", padding=3, fontsize=9)
    profits_ax.set_xticks(positions, [f"({point[0]:g}, {point[1]:g})" for point in vertices])
    profits_ax.set(xlabel="Feasible vertex", ylabel="Profit", title="Profit at the four vertices", ylim=(0, 11.2))
    profits_ax.legend(loc="upper left", frameon=False, ncols=2)
    return fig


def save_figures(output, vertices, baseline, small, sweep, models, alternate):
    output.mkdir(parents=True, exist_ok=True)
    panels = (
        ("feasible_region.png", feasible_region, (vertices, baseline)),
        ("optimality_checks.png", optimality_checks, (baseline,)),
        ("small_perturbations.png", small_perturbations, (small,)),
        ("capacity_breakpoints.png", profit_breakpoints, (sweep, models)),
        ("production_paths.png", production_paths, (sweep, models)),
        ("shadow_prices.png", shadow_price_paths, (sweep, models)),
        ("optimal_edge.png", optimal_edge, (vertices, alternate)),
    )
    style = {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#e0e6ee",
        "grid.linewidth": 0.7,
        "axes.titlepad": 9.0,
        "font.size": 10.0,
        "figure.facecolor": "white",
    }
    with plt.rc_context(style):
        for filename, draw, args in panels:
            fig = draw(*args)
            fig.savefig(output / filename, dpi=180)
            plt.close(fig)
    return [filename for filename, _, _ in panels]
