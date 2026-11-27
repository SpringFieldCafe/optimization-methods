"""学生基础代码：每人独立完成 3 个核心函数，其余框架已提供。

实验 04：单纯形约束二次规划与投影梯度法。

运行示例：python code/lab04_projected_gradient.py
仅使用离线合成的教学数据；参数不代表真实市场或投资建议。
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
from scipy.optimize import minimize

SEED = 202604
N_ASSETS = 8
RISK_AVERSION = 3.0
RISK_COMPARISONS = (0.5, 3.0, 12.0)
TOL = 1e-9
MAX_ITER = 20000


def make_data():
    """B^T B 是半正定矩阵；加正对角项后协方差严格正定。"""
    rng = np.random.default_rng(SEED)
    b = rng.normal(size=(N_ASSETS, N_ASSETS))
    covariance = 0.04 * (b.T @ b / N_ASSETS + 0.25 * np.eye(N_ASSETS))
    expected_return = rng.uniform(0.03, 0.15, size=N_ASSETS)
    return covariance, expected_return


def project_simplex(v):
    """TODO 04-1：实现欧氏单纯形投影。

    输入：v，有限的一维 np.ndarray，shape (n,)。
    返回：np.ndarray，shape (n,)，满足非负且元素和为 1。
    数学提示：先降序排序，利用前缀和确定正坐标的个数与公共阈值；
    最后把 v 减去该阈值，并将负结果置零。不要采用截断后归一化。
    可手算检查 v=(0.2,-0.4,1.3)，同时检查重复投影不变性。
    """
    values = np.asarray(v, dtype=float)
    # 平移不改变投影。最大分量为 0 时，低于 -1 的分量在投影中为 0。
    with np.errstate(over="ignore"):
        shifted = np.maximum(values - values.max(), -1.0)
    sorted_values = np.sort(shifted)[::-1]
    counts = np.arange(1, sorted_values.size + 1)
    thresholds = (np.cumsum(sorted_values) - 1.0) / counts
    rho = np.flatnonzero(sorted_values > thresholds)[-1]
    return np.maximum(shifted - thresholds[rho], 0.0)


def objective(w, covariance, expected_return, gamma):
    return float(0.5 * gamma * w @ covariance @ w - expected_return @ w)


def objective_gradient(w, covariance, expected_return, gamma):
    """TODO 04-2：计算凸二次目标的梯度。

    输入：w 与 expected_return，shape (n,)；covariance，shape (n,n)；
    gamma 为正实数，covariance 为对称矩阵。
    返回：np.ndarray，shape (n,)。
    数学提示：对 gamma*w.T@covariance@w/2 - expected_return.T@w
    分别对二次项与线性项求导，并使用矩阵乘法合并各坐标。
    """
    return gamma * (covariance @ w) - expected_return

def projected_update(w, gradient, alpha):
    """TODO 04-3：完成一次投影梯度更新。

    输入：w、gradient 均为 shape (n,) 的 np.ndarray；alpha 为正步长。
    返回：下一轮权重 np.ndarray，shape (n,)，满足单纯形约束。
    数学提示：先沿负梯度移动一个步长，再调用 project_simplex，
    求离梯度步最近的可行权重。不要在此函数中重复实现排序投影。
    """
    return project_simplex(w - alpha * gradient)


def kkt_residual(w, gradient):
    """L=f+nu(sum(w)-1)-eta^T w，故 eta=gradient+nu。

    正权重坐标应满足 gradient_j+nu=0；零权重坐标要求 eta_j>=0。
    返回原始可行性、平稳性、对偶可行性和互补性的最大违反量。
    """
    active = w > 1e-8
    nu = -float(np.mean(gradient[active]))
    eta = gradient + nu
    return float(max(abs(w.sum() - 1.0), max(0.0, -w.min()),
                     np.max(np.abs(eta[active])), max(0.0, -eta.min()),
                     np.max(np.abs(w * eta))))


def projected_gradient(covariance, expected_return, gamma, step_factor=1.0):
    """使用 alpha=step_factor/L，默认 step_factor=1 保证目标不增。"""
    lip = float(gamma * np.linalg.eigvalsh(covariance)[-1])
    alpha = step_factor / lip
    w = np.full(len(expected_return), 1.0 / len(expected_return))
    history = []
    for iteration in range(MAX_ITER + 1):
        grad = objective_gradient(w, covariance, expected_return, gamma)
        # 最优点处梯度未必为零，投影梯度映射才是合适的停止指标。
        next_w = projected_update(w, grad, alpha)
        mapping = (w - next_w) / alpha
        norm = float(np.linalg.norm(mapping))
        history.append((iteration, objective(w, covariance, expected_return, gamma), norm))
        if norm <= TOL:
            return w, history, lip
        w = next_w
    raise RuntimeError("投影梯度法未在迭代上限内满足停止条件")


def run(output_dir=None):
    output_dir = Path(output_dir) if output_dir else Path(__file__).resolve().parent.parent / "results" / "lab04"
    output_dir.mkdir(parents=True, exist_ok=True)
    covariance, mu = make_data()
    eig = np.linalg.eigvalsh(covariance)
    w, history, lip = projected_gradient(covariance, mu, RISK_AVERSION)
    reference = minimize(objective, np.full(N_ASSETS, 1.0 / N_ASSETS),
                         args=(covariance, mu, RISK_AVERSION),
                         jac=lambda v, s, r, g: objective_gradient(v, s, r, g),
                         method="SLSQP", bounds=[(0.0, 1.0)] * N_ASSETS,
                         constraints=[{"type": "eq", "fun": lambda v: float(v.sum() - 1.0),
                                       "jac": lambda v: np.ones_like(v)}],
                         options={"ftol": 1e-13, "maxiter": 2000})
    if not reference.success:
        raise RuntimeError(f"SLSQP 参照求解失败：{reference.message}")
    comparisons = []
    for gamma in RISK_COMPARISONS:
        wc, hc, _ = projected_gradient(covariance, mu, gamma)
        comparisons.append({"gamma": gamma, "iterations": len(hc) - 1,
                            "synthetic_return": float(mu @ wc),
                            "synthetic_variance": float(wc @ covariance @ wc),
                            "positive_weights": int(np.sum(wc > 1e-6)),
                            "weights": wc.tolist()})
    step_comparisons = []
    for factor in (0.2, 1.0):
        _, hs, _ = projected_gradient(covariance, mu, RISK_AVERSION, factor)
        step_comparisons.append({"step_factor": factor, "iterations": len(hs) - 1,
                                 "final_mapping_norm": hs[-1][2]})
    grad = objective_gradient(w, covariance, mu, RISK_AVERSION)
    metrics = {"lab": "04", "seed": SEED, "data_source": "offline synthetic teaching data",
               "gamma": RISK_AVERSION, "min_covariance_eigenvalue": float(eig[0]),
               "max_covariance_eigenvalue": float(eig[-1]), "L": lip,
               "step_size": 1.0 / lip, "iterations": len(history) - 1,
               "objective": history[-1][1], "reference_objective": float(reference.fun),
               "objective_gap_abs": abs(history[-1][1] - float(reference.fun)),
               "weight_error_l2": float(np.linalg.norm(w - reference.x)),
               "projected_gradient_mapping_norm": history[-1][2],
               "kkt_residual": kkt_residual(w, grad),
               "sum_constraint_error": float(abs(w.sum() - 1.0)),
               "minimum_weight": float(w.min()), "weights": w.tolist(),
               "risk_comparisons": comparisons, "step_comparisons": step_comparisons}
    if not (eig[0] > 0 and metrics["sum_constraint_error"] < 1e-12
            and w.min() >= -1e-12 and metrics["projected_gradient_mapping_norm"] < 1e-8
            and metrics["kkt_residual"] < 1e-7 and metrics["objective_gap_abs"] < 1e-8
            and metrics["weight_error_l2"] < 1e-5):
        raise RuntimeError("实验 04 的可行性或最优性验证失败")
    # 排序阈值投影的两个性质：投影后可行，已可行点再次投影不变。
    p = project_simplex(np.array([0.2, -0.4, 1.3]))
    if abs(p.sum() - 1.0) > 1e-12 or np.linalg.norm(project_simplex(p) - p) > 1e-12:
        raise RuntimeError("单纯形投影的基本性质检查失败")
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["iteration", "objective", "projected_gradient_mapping_norm"])
        writer.writerows(history)
    np.savetxt(output_dir / "covariance.csv", covariance, delimiter=",")
    with (output_dir / "data.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["asset", "synthetic_expected_return", "weight", "reference_weight"])
        writer.writerows(zip(range(1, N_ASSETS + 1), mu, w, reference.x))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    h = np.asarray(history)
    axes[0].plot(h[:, 0], h[:, 1]); axes[0].set(xlabel="Iteration", ylabel="Objective")
    axes[1].semilogy(h[:, 0], np.maximum(h[:, 2], 1e-16))
    axes[1].set(xlabel="Iteration", ylabel="Projected gradient norm")
    axes[2].bar(np.arange(1, N_ASSETS + 1), w)
    axes[2].set(xlabel="Synthetic asset", ylabel="Optimal weight")
    fig.tight_layout(); fig.savefig(output_dir / "figure.png", dpi=160); plt.close(fig)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    try:
        summary = run(args.output_dir)
    except NotImplementedError as exc:
        parser.exit(2, f"实验 04 尚未完成：{exc}\n请按函数注释独立补全本实验的 3 个核心函数后再运行。\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
