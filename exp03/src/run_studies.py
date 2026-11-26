"""运行实验 03 的默认实验、容量扰动与利润结构对照。"""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
from platform import python_version

import matplotlib
import numpy as np
import scipy

import lab03_linear_programming as lab
from plot_studies import save_figures

EXTRA_DELTAS = (1.0, 1.5, 3.0, 4.0)
SWEEP_STEP = 0.05
ALTERNATE_PROFIT = np.array([2.0, 2.0])
RESIDUALS = (
    "primal_violation",
    "dual_violation",
    "stationarity_residual",
    "complementarity_residual",
    "duality_gap",
)


def feasible_vertices():
    boundaries = np.vstack((lab.RESOURCE_USE, -np.eye(2)))
    limits = np.r_[lab.CAPACITY, 0.0, 0.0]
    vertices = []
    for pair in combinations(range(len(limits)), 2):
        indices = list(pair)
        point = np.linalg.solve(boundaries[indices], limits[indices])
        if np.all(boundaries @ point <= limits + lab.TOL):
            vertices.append(point)
    points = np.array(vertices) + 0.0
    centered = points - points.mean(axis=0)
    return points[np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))]


def residuals(capacity, profit, x, prices, lower):
    slack = capacity - lab.RESOURCE_USE @ x
    dual_slack = lab.RESOURCE_USE.T @ prices - profit
    return {
        "primal_violation": float(max(0.0, -slack.min(), -x.min())),
        "dual_violation": float(max(0.0, -prices.min(), -lower.min(), -dual_slack.min())),
        "stationarity_residual": float(np.max(np.abs(dual_slack - lower))),
        "complementarity_residual": float(max(np.max(np.abs(prices * slack)), np.max(np.abs(lower * x)))),
        "duality_gap": float(abs(capacity @ prices - profit @ x)),
    }


def capacity_study(initial, default_prices):
    requested = set(lab.PERTURBATIONS) | set(EXTRA_DELTAS)
    regular_grid = np.round(np.arange(0.0, max(requested) + SWEEP_STEP / 2, SWEEP_STEP), 10)
    deltas = sorted(requested.union(regular_grid.tolist()))
    directions = np.linalg.solve(lab.RESOURCE_USE, np.eye(2))
    profit_slopes = lab.PROFIT @ directions
    initial_profit = float(lab.PROFIT @ initial)
    models = []
    rows = []
    for resource, direction in enumerate(directions.T):
        zero_variable = int(np.argmin(direction))
        breakpoint = float(-initial[zero_variable] / direction[zero_variable])
        breakpoint_x = initial + breakpoint * direction
        final_prices = np.zeros_like(profit_slopes)
        final_prices[1 - resource] = (
            lab.PROFIT[1 - zero_variable]
            / lab.RESOURCE_USE[1 - resource, 1 - zero_variable]
        )
        models.append({
            "resource": resource + 1,
            "initial_production": initial.tolist(),
            "production_direction": direction.tolist(),
            "breakpoint_delta": breakpoint,
            "breakpoint_production": breakpoint_x.tolist(),
            "first_active_lower_bound": f"x{zero_variable + 1}",
            "released_resource_constraint": resource + 1,
            "profit_slope_before": float(profit_slopes[resource]),
            "profit_slope_after": 0.0,
            "shadow_prices_before": profit_slopes.tolist(),
            "shadow_prices_after": final_prices.tolist(),
        })
        for delta in deltas:
            capacity = lab.CAPACITY.copy()
            capacity[resource] += delta
            result = lab.solve(capacity)
            x = result.x
            prices = lab.profit_shadow_prices(result.ineqlin.marginals)
            lower = np.asarray(result.lower.marginals)
            slack = capacity - lab.RESOURCE_USE @ x
            limited_delta = min(delta, breakpoint)
            analytic_x = initial + limited_delta * direction
            analytic_change = float(limited_delta * profit_slopes[resource])
            actual_change = float(lab.PROFIT @ x - initial_profit)
            predicted = lab.predicted_profit_change(default_prices, resource, delta)
            if delta == breakpoint:
                weight = prices[resource] / profit_slopes[resource]
                expected_price = final_prices + weight * (profit_slopes - final_prices)
                price_error = max(0.0, -weight, weight - 1.0, np.max(np.abs(prices - expected_price)))
            else:
                expected_price = profit_slopes if delta < breakpoint else final_prices
                price_error = np.max(np.abs(prices - expected_price))
            rows.append({
                "resource": resource + 1,
                "delta_capacity": delta,
                "requested_case": delta in requested,
                "new_x1": float(x[0]),
                "new_x2": float(x[1]),
                "actual_profit_change": actual_change,
                "predicted_profit_change": predicted,
                "absolute_prediction_error": abs(actual_change - predicted),
                "analytic_x1": float(analytic_x[0]),
                "analytic_x2": float(analytic_x[1]),
                "analytic_profit_change": analytic_change,
                "analytic_production_error": float(np.max(np.abs(x - analytic_x))),
                "analytic_profit_error": abs(actual_change - analytic_change),
                "resource_1_slack": float(slack[0]),
                "resource_2_slack": float(slack[1]),
                "shadow_price_1": float(prices[0]),
                "shadow_price_2": float(prices[1]),
                "lower_multiplier_1": float(lower[0]),
                "lower_multiplier_2": float(lower[1]),
                "x1_bound_active": bool(abs(x[0]) <= lab.TOL),
                "x2_bound_active": bool(abs(x[1]) <= lab.TOL),
                "shadow_price_error": float(price_error),
                **residuals(capacity, lab.PROFIT, x, prices, lower),
            })
    return models, rows


def alternate_study(vertices):
    result = lab.linprog(
        -ALTERNATE_PROFIT,
        A_ub=lab.RESOURCE_USE,
        b_ub=lab.CAPACITY,
        bounds=(0.0, None),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"修改利润后的线性规划求解失败，{result.message}")
    vertex_values = vertices @ ALTERNATE_PROFIT
    vertex_max = float(vertex_values.max())
    edge = vertices[np.isclose(vertex_values, vertex_max, atol=lab.TOL, rtol=0.0)]
    edge = edge[np.argsort(edge[:, 0])]
    if len(edge) != 2:
        raise RuntimeError("修改利润后应有两个相邻的最优顶点")
    prices = lab.profit_shadow_prices(result.ineqlin.marginals)
    lower = np.asarray(result.lower.marginals)
    certificate = np.array([2.0, 0.0])
    return {
        "profit_vector": ALTERNATE_PROFIT.tolist(),
        "selected_production": result.x.tolist(),
        "optimal_profit": float(ALTERNATE_PROFIT @ result.x),
        "vertex_maximum": vertex_max,
        "edge_endpoints": edge.tolist(),
        "resource_slacks": (lab.CAPACITY - lab.RESOURCE_USE @ result.x).tolist(),
        "solver_shadow_prices": prices.tolist(),
        "lower_bound_multipliers": lower.tolist(),
        "certified_dual_solution": certificate.tolist(),
        "certified_dual_upper_bound": float(lab.CAPACITY @ certificate),
        "certified_dual_slacks": (lab.RESOURCE_USE.T @ certificate - ALTERNATE_PROFIT).tolist(),
        **residuals(lab.CAPACITY, ALTERNATE_PROFIT, result.x, prices, lower),
    }


def check(name, error):
    error = float(error)
    if not error <= lab.TOL:
        raise RuntimeError(f"{name} 检查值 {error:.4g} 超出容差 {lab.TOL:g}")
    return {"check": name, "value": error, "tolerance": lab.TOL, "passed": True}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output_dir=None):
    root = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parents[1] / "results"
    base_output = root / "lab03"
    baseline = lab.run(base_output)
    vertices = feasible_vertices()
    default_values = vertices @ lab.PROFIT
    initial = np.linalg.solve(lab.RESOURCE_USE, lab.CAPACITY)
    models, sweep = capacity_study(initial, np.asarray(baseline["shadow_prices"]))
    cases = [row for row in sweep if row["requested_case"]]
    small = [row for row in cases if row["delta_capacity"] <= 0.5]
    small_error = max(row["absolute_prediction_error"] for row in small)
    alternate = alternate_study(vertices)

    with (base_output / "data.csv").open(encoding="utf-8", newline="") as file:
        default_vertices = [[float(row[name]) for name in ("x1", "x2", "profit")] for row in csv.DictReader(file)]
    checks = [
        check("hand_calculated_vertices_and_profits", np.max(np.abs(np.c_[vertices, default_values] - default_vertices))),
        check("default_optimal_production", np.max(np.abs(np.asarray(baseline["optimal_production"]) - initial))),
        check("default_optimal_profit", abs(baseline["optimal_profit"] - default_values.max())),
        check("small_perturbation_prediction", small_error),
        check("capacity_sweep_production", max(row["analytic_production_error"] for row in sweep)),
        check("capacity_sweep_profit", max(row["analytic_profit_error"] for row in sweep)),
        check("capacity_sweep_prices", max(row["shadow_price_error"] for row in sweep)),
        check("alternate_vertex_maximum", abs(alternate["optimal_profit"] - alternate["vertex_maximum"])),
        check("alternate_dual_feasibility", max(0.0, -min(alternate["certified_dual_slacks"]))),
        check("alternate_dual_certificate", abs(alternate["optimal_profit"] - alternate["certified_dual_upper_bound"])),
    ]
    for field in RESIDUALS:
        checks.extend([
            check(f"default_{field}", baseline[field]),
            check(f"capacity_sweep_{field}", max(row[field] for row in sweep)),
            check(f"alternate_{field}", alternate[field]),
        ])

    vertex_rows = [
        {
            "vertex": index + 1,
            "x1": float(point[0]),
            "x2": float(point[1]),
            "default_profit": float(default_values[index]),
            "alternate_profit": float(ALTERNATE_PROFIT @ point),
        }
        for index, point in enumerate(vertices)
    ]
    output = root / "studies"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "vertex_profits.csv", vertex_rows)
    write_csv(output / "small_perturbations.csv", small)
    write_csv(output / "capacity_cases.csv", cases)
    write_csv(output / "capacity_sweep.csv", sweep)
    write_csv(output / "self_checks.csv", checks)
    figures = save_figures(output / "figures", vertices, baseline, small, sweep, models, alternate)
    summary = {
        "experiment": "lab03",
        "versions": {
            "python": python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "parameters": {
            "profit_vector": lab.PROFIT.tolist(),
            "resource_use": lab.RESOURCE_USE.tolist(),
            "default_capacity": lab.CAPACITY.tolist(),
            "default_deltas": list(lab.PERTURBATIONS),
            "extra_deltas": list(EXTRA_DELTAS),
            "sweep_step": SWEEP_STEP,
            "tolerance": lab.TOL,
        },
        "baseline": baseline,
        "vertex_profits": vertex_rows,
        "small_perturbation_max_error": small_error,
        "capacity_cases_count": len(cases),
        "capacity_sweep_count": len(sweep),
        "capacity_breakpoints": models,
        "capacity_delta_2": [row for row in cases if row["delta_capacity"] == 2.0],
        "alternate_objective": alternate,
        "self_checks": checks,
        "figures": figures,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    summary = run(args.output_dir)
    print(
        f"实验 03 完成。最优利润 {summary['baseline']['optimal_profit']:g}，"
        f"{len(summary['self_checks'])} 项数值检查通过，"
        f"保存 {len(summary['figures']) + 1} 张图。"
    )
