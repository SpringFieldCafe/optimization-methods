"""实验03学生填空版：资源配置、对偶与影子价格。

请独立补全 TODO 03-1 至 TODO 03-3，再运行求解与容量扰动对照。

求最大利润时把利润向量取负传给 linprog；对偶变量采用最大化利润模型的非负价格。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

PROFIT = np.array([3.0, 2.0])
RESOURCE_USE = np.array([[1.0, 1.0], [2.0, 1.0]])
CAPACITY = np.array([4.0, 5.0])
PERTURBATIONS = (0.001, 0.1, 0.5, 2.0)
TOL = 1e-7


def solve_lp(capacity):
    """TODO 03-1：用 HiGHS 求给定容量下的资源配置问题。

    输入：capacity 为 shape=(2,) 的资源上界数组；PROFIT shape=(2,)，RESOURCE_USE shape=(2, 2) 已给定。
    返回：scipy.optimize.OptimizeResult 对象，保留 success、x、ineqlin、lower 等字段。
    数学提示：linprog 求最小值；将最大利润目标取负，约束为 RESOURCE_USE@x <= capacity，x >= 0。
    调用提示：使用 A_ub、b_ub、非负且无有限上界的 bounds，并指定 method="highs"。
    成功状态检查由外层 solve 提供，不要在此写入默认最优产量。
    """
    return linprog(
        -PROFIT,
        A_ub=RESOURCE_USE,
        b_ub=capacity,
        bounds=(0.0, None),
        method="highs",
    )


def profit_shadow_prices(minimum_marginals):
    """TODO 03-2：把最小化负利润模型的边际值转为利润影子价格。

    输入：minimum_marginals 为 shape=(2,) 的数组，来自 result.ineqlin.marginals。
    返回：shape=(2,) 的 NumPy 浮点数组，每个元素对应一项资源的利润边际价格。
    数学提示：最小化目标是负利润；利润对容量的导数与该目标对容量的导数符号相反。
    请从传入边际值计算，不能直接返回默认的 [1, 1]。
    """
    return -np.asarray(minimum_marginals, dtype=float)


def predicted_profit_change(prices, resource, delta):
    """TODO 03-3：用原最优点的影子价格预测单项资源扰动的利润增量。

    输入：prices 为 shape=(2,)；resource 为 0 或 1 的整数索引；delta 为容量增加的标量。
    返回：Python float，是局部线性预测的利润增量。
    数学提示：单项容量变化时，Delta V 约等于对应资源价格乘容量增量。
    此函数返回预测，实际变化由重新求解得到，勿把实际值当作预测值。
    """
    return float(prices[resource] * delta)


def solve(capacity):
    result = solve_lp(capacity)
    if not result.success:
        raise RuntimeError(f"线性规划求解失败：{result.message}")
    return result


def run(output_dir=None) -> dict:
    out = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent.parent / "results" / "lab03"
    out.mkdir(parents=True, exist_ok=True)
    result = solve(CAPACITY)
    x = result.x
    profit = float(PROFIT @ x)
    slack = CAPACITY - RESOURCE_USE @ x
    # linprog 返回最小化目标对 b 的边际导数。利润是目标的相反数，因此价格要取负。
    prices = profit_shadow_prices(result.ineqlin.marginals)
    lower_multipliers = np.asarray(result.lower.marginals)
    primal_violation = float(max(0.0, np.max(RESOURCE_USE @ x - CAPACITY), np.max(-x)))
    dual_violation = float(max(0.0, np.max(-prices), np.max(-lower_multipliers)))
    stationarity = float(np.linalg.norm(-PROFIT + RESOURCE_USE.T @ prices - lower_multipliers, ord=np.inf))
    complementarity = float(max(np.max(np.abs(prices * slack)), np.max(np.abs(lower_multipliers * x))))
    dual_bound = float(CAPACITY @ prices)
    duality_gap = float(abs(dual_bound - profit))
    if np.max(np.abs(x - np.array([1.0, 3.0]))) > TOL or abs(profit - 9.0) > TOL:
        raise RuntimeError("数值解与二维解析答案不一致。")
    if max(primal_violation, dual_violation, stationarity, complementarity, duality_gap) > TOL:
        raise RuntimeError("线性规划的可行性或 KKT 检查失败。")
    sensitivity = []
    for resource in range(2):
        for delta in PERTURBATIONS:
            perturbed_b = CAPACITY.copy()
            perturbed_b[resource] += delta
            perturbed = solve(perturbed_b)
            actual = float(PROFIT @ perturbed.x - profit)
            predicted = predicted_profit_change(prices, resource, delta)
            sensitivity.append([resource + 1, delta, *perturbed.x, actual, predicted, abs(actual - predicted)])
    local_error = float(max(row[-1] for row in sensitivity if row[1] <= 0.5))
    if local_error > TOL:
        raise RuntimeError("保持最优基的小扰动未符合影子价格预测。")
    vertices = np.array([[0.0, 0.0], [2.5, 0.0], [1.0, 3.0], [0.0, 4.0]])
    with (out / "data.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["vertex", "x1", "x2", "profit"])
        for i, v in enumerate(vertices):
            writer.writerow([i, *v, PROFIT @ v])
    with (out / "sensitivity.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["resource", "delta_capacity", "new_x1", "new_x2", "actual_profit_change", "predicted_change", "absolute_error"])
        writer.writerows(sensitivity)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)
    xx = np.linspace(0, 4.2, 200)
    axes[0].fill(vertices[:, 0], vertices[:, 1], color="tab:blue", alpha=0.15, label="feasible set")
    axes[0].plot(xx, 4 - xx, label="x1 + x2 = 4")
    axes[0].plot(xx, 5 - 2 * xx, label="2x1 + x2 = 5")
    axes[0].plot(xx, (profit - 3 * xx) / 2, "k--", label="profit = 9")
    axes[0].scatter([x[0]], [x[1]], c="red", s=45, zorder=5)
    axes[0].annotate("optimum (1, 3)", x, xytext=(1.5, 3.5), arrowprops={"arrowstyle": "->"})
    axes[0].set(xlabel="Product 1", ylabel="Product 2", xlim=(0, 4.2), ylim=(0, 5.2), title="Resource allocation and optimal vertex")
    axes[0].legend(fontsize=7)
    for resource in range(2):
        subset = np.array([r for r in sensitivity if r[0] == resource + 1])
        axes[1].plot(subset[:, 1], subset[:, 4], "o", label=f"Resource {resource + 1}: actual")
        axes[1].plot(subset[:, 1], subset[:, 5], "--", label=f"Resource {resource + 1}: shadow prediction")
    axes[1].set(xlabel="Extra capacity", ylabel="Increase in optimal profit", title="Shadow prices are local sensitivities")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(out / "figure.png", dpi=170)
    plt.close(fig)
    metrics = {
        "experiment": "lab03", "optimal_production": x.tolist(), "optimal_profit": profit,
        "resource_slacks": slack.tolist(), "shadow_prices": prices.tolist(),
        "lower_bound_multipliers": lower_multipliers.tolist(), "dual_upper_bound": dual_bound,
        "primal_violation": primal_violation, "dual_violation": dual_violation,
        "stationarity_residual": stationarity, "complementarity_residual": complementarity,
        "duality_gap": duality_gap, "max_local_shadow_prediction_error": local_error,
        "resource1_delta2_actual_profit_change": float(sensitivity[3][4]),
        "resource1_delta2_predicted_profit_change": float(sensitivity[3][5]),
        "tolerance": TOL, "solver": "scipy.optimize.linprog(method='highs')",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        result = run(args.output_dir)
    except NotImplementedError as exc:
        parser.exit(2, f"实验尚未完成：{exc}\n请补全对应函数后重新运行。\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
