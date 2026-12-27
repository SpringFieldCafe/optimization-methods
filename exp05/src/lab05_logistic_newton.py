"""L2 正则逻辑回归的梯度下降与阻尼牛顿法基准实验。

实验 05：带 L2 正则的逻辑回归、梯度下降与阻尼牛顿法。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np
import seaborn as sns
from scipy.special import expit

SEED = 202605
N_SAMPLES = 350
N_FEATURES = 6
REGULARIZATION = 0.08
REGULARIZATION_COMPARISONS = (0.02, 0.08, 0.3)
TOL = 1e-8
MAX_ITER = 20000
ARMIJO_C = 1e-4
BACKTRACK_FACTOR = 0.5


def make_data():
    """第 0 列为截距列；所有参数（含截距）都受到正则化。"""
    rng = np.random.default_rng(SEED)
    scales = np.array([0.2, 0.5, 1.0, 2.0, 3.0, 5.0])
    x = rng.normal(size=(N_SAMPLES, N_FEATURES)) * scales
    z = np.column_stack([np.ones(N_SAMPLES), x])
    truth = np.array([0.7, -1.2, 0.8, -0.5, 0.35, 0.2, -0.15])
    y = (rng.random(N_SAMPLES) < expit(z @ truth)).astype(float)
    return z, y


def objective(theta, z, y, lam):
    score = z @ theta
    # logaddexp 避免直接计算 exp(score) 时的上溢。
    return float(np.mean(np.logaddexp(0.0, score) - y * score) + 0.5 * lam * theta @ theta)


def gradient_hessian(theta, z, y, lam):
    """返回正则逻辑回归的梯度与 Hessian。

    输入：theta，shape (d,)；z，shape (m,d)；y，shape (m,)；lam 为正实数。
    第 0 列是截距列，全部 d 个参数均被正则化。
    返回：(gradient, hessian)，shape 分别为 (d,) 与 (d,d)。
    数学提示：用 expit 计算概率 p；平均损失的梯度由 Z.T@(p-y)/m 得到；
    Hessian 的样本权重为 p*(1-p)。再分别加入 L2 正则的导数。
    不要显式构造 m*m 的对角矩阵，可按样本权重缩放 Z 的转置。
    """
    probabilities = expit(z @ theta)
    sample_count = len(y)
    gradient = z.T @ (probabilities - y) / sample_count + lam * theta
    sample_weights = probabilities * (1.0 - probabilities)
    hessian = z.T @ (sample_weights[:, None] * z) / sample_count
    hessian += lam * np.eye(z.shape[1])
    return gradient, hessian


def objective_change(theta, delta, z, y, lam):
    """稳定计算 f(theta+delta)-f(theta)，供近解区域的线搜索使用。

    小步长时直接相减两个约 0.6 的目标值会丢失 1e-16 量级下降。
    利用 softplus(s+d)-softplus(s)=log1p(sigmoid(s)*expm1(d))
    单独计算变化量；较大的分数变化则用 logaddexp 避免 expm1 上溢。
    """
    score = z @ theta
    score_delta = z @ delta
    small = np.abs(score_delta) < 0.5
    loss_delta = np.empty_like(score)
    loss_delta[small] = np.log1p(expit(score[small]) * np.expm1(score_delta[small]))
    loss_delta[~small] = (np.logaddexp(0.0, score[~small] + score_delta[~small])
                          - np.logaddexp(0.0, score[~small]))
    return float(np.mean(loss_delta - y * score_delta)
                 + lam * (theta @ delta + 0.5 * delta @ delta))


def newton_direction(gradient, hessian):
    """求阻尼牛顿法的搜索方向。

    输入：gradient，shape (d,)；hessian，shape (d,d)，对称正定。
    返回：下降方向 np.ndarray，shape (d,)。
    数学提示：方向应使当前二次近似的一阶导数为零，解相应线性方程。
    使用 np.linalg.solve，不要显式计算 Hessian 逆矩阵；注意右端负号。
    """
    return np.linalg.solve(hessian, -gradient)

def armijo_accepts(actual_change, alpha, slope, c=ARMIJO_C):
    """判断当前步长是否满足 Armijo 充分下降条件。

    输入：actual_change=f(theta+alpha*direction)-f(theta)，标量；
    alpha>0 为标量步长，slope=gradient@direction<0 为标量；c 在 (0,1) 内。
    返回：Python bool，满足充分下降时为 True，否则为 False。
    数学提示：把实际目标变化与 c*alpha*slope 比较，方向必须正确。
    调用方已提供稳定目标增量与回溯循环，本函数只完成接受判断。
    """
    return bool(actual_change <= c * alpha * slope)


def solve(z, y, lam, method, initial_theta=None):
    """两种方法使用同一梯度范数容差和同一 Armijo 规则。

    牛顿法每轮解 H d=-g，不显式求逆；从 alpha=1 开始回溯。
    梯度法从全局安全步长 1/L 开始，L=||Z||²/(4m)+lambda。
    """
    theta = np.zeros(z.shape[1]) if initial_theta is None else np.asarray(initial_theta, dtype=float).copy()
    if theta.shape != (z.shape[1],) or not np.all(np.isfinite(theta)):
        raise ValueError("初始参数维数错误或含非有限数")
    lip = float(np.linalg.norm(z, 2) ** 2 / (4.0 * len(y)) + lam)
    history = []
    for iteration in range(MAX_ITER + 1):
        val = objective(theta, z, y, lam)
        grad, hess = gradient_hessian(theta, z, y, lam)
        norm = float(np.linalg.norm(grad))
        if norm <= TOL:
            history.append((iteration, val, norm, 0.0, 0))
            return theta, history, lip
        if method == "newton":
            direction = newton_direction(grad, hess)
            alpha = 1.0
        elif method == "gradient":
            direction = -grad
            alpha = 1.0 / lip
        else:
            raise ValueError("method 应为 newton 或 gradient")
        slope = float(grad @ direction)
        if slope >= 0:
            raise RuntimeError("搜索方向未满足下降方向条件")
        backtracks = 0
        # 比较实际目标变化与 Armijo 右端变化量，避免两个相近大数相减。
        while not armijo_accepts(objective_change(theta, alpha * direction, z, y, lam), alpha, slope):
            alpha *= BACKTRACK_FACTOR
            backtracks += 1
            if backtracks >= 60:
                raise RuntimeError("Armijo 线搜索未找到可接受步长")
        history.append((iteration, val, norm, alpha, backtracks))
        theta += alpha * direction
    raise RuntimeError(f"{method} 未在迭代上限内收敛")


def run(output_dir=None):
    output_dir = Path(output_dir) if output_dir else Path(__file__).resolve().parent.parent / "results" / "lab05"
    output_dir.mkdir(parents=True, exist_ok=True)
    z, y = make_data()
    newton, hn, lip = solve(z, y, REGULARIZATION, "newton")
    gradient, hg, _ = solve(z, y, REGULARIZATION, "gradient")
    # 有限差分只用于检查解析梯度，避免把实现错误误判为算法现象。
    probe = np.linspace(-0.2, 0.2, z.shape[1])
    eps = 1e-6
    finite_difference = np.array([(objective(probe + eps * np.eye(z.shape[1])[j], z, y, REGULARIZATION)
                                  - objective(probe - eps * np.eye(z.shape[1])[j], z, y, REGULARIZATION)) / (2 * eps)
                                 for j in range(z.shape[1])])
    check_grad, _ = gradient_hessian(probe, z, y, REGULARIZATION)
    derivative_error = float(np.max(np.abs(finite_difference - check_grad)))
    comparisons = []
    for lam in REGULARIZATION_COMPARISONS:
        t, h, _ = solve(z, y, lam, "newton")
        comparisons.append({"lambda": lam, "iterations": len(h) - 1,
                            "parameter_norm": float(np.linalg.norm(t)),
                            "training_accuracy": float(np.mean((expit(z @ t) >= 0.5) == y)),
                            "gradient_norm": h[-1][2]})
    far_start, far_history, _ = solve(z, y, REGULARIZATION, "newton", np.full(z.shape[1], 5.0))
    initializations = [{"initial_parameter_value": 0.0, "iterations": len(hn) - 1,
                        "backtracks": int(sum(h[4] for h in hn)), "final_objective": hn[-1][1]},
                       {"initial_parameter_value": 5.0, "iterations": len(far_history) - 1,
                        "backtracks": int(sum(h[4] for h in far_history)),
                        "final_objective": far_history[-1][1]}]
    metrics = {"lab": "05", "seed": SEED, "samples": N_SAMPLES, "features": N_FEATURES,
               "data_source": "offline synthetic Bernoulli teaching data", "lambda": REGULARIZATION,
               "regularized_intercept": True, "global_gradient_L": lip,
               "newton_iterations": len(hn) - 1, "gradient_iterations": len(hg) - 1,
               "newton_objective": hn[-1][1], "gradient_objective": hg[-1][1],
               "objective_difference": abs(hn[-1][1] - hg[-1][1]),
               "parameter_difference_l2": float(np.linalg.norm(newton - gradient)),
               "newton_gradient_norm": hn[-1][2], "gradient_method_gradient_norm": hg[-1][2],
               "minimum_hessian_eigenvalue": float(np.linalg.eigvalsh(gradient_hessian(newton, z, y, REGULARIZATION)[1])[0]),
               "newton_backtracks": int(sum(h[4] for h in hn)),
               "finite_difference_gradient_max_error": derivative_error,
               "training_accuracy": float(np.mean((expit(z @ newton) >= 0.5) == y)),
               "parameters": newton.tolist(), "regularization_comparisons": comparisons,
               "initialization_comparisons": initializations}
    if not (metrics["objective_difference"] < 1e-9 and metrics["parameter_difference_l2"] < 1e-5
            and hn[-1][2] <= 1e-7 and hg[-1][2] <= 1e-7
            and metrics["minimum_hessian_eigenvalue"] >= REGULARIZATION - 1e-12
            and derivative_error < 1e-7 and np.linalg.norm(far_start - newton) < 1e-5):
        raise RuntimeError("实验 05 的导数、强凸性或两种方法一致性验证失败")
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "iteration", "objective", "gradient_norm", "accepted_step", "backtracks"])
        for name, hist in (("newton", hn), ("gradient", hg), ("newton_far_start", far_history)):
            writer.writerows((name, *row) for row in hist)
    np.savetxt(output_dir / "data.csv", np.column_stack([z[:, 1:], y]), delimiter=",",
               header="x1,x2,x3,x4,x5,x6,label", comments="")
    blue, _, teal = sns.color_palette("colorblind", 3)
    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), layout="constrained")
        loss_ax, gradient_ax, coefficient_ax = axes
        for name, history, color, marker in (("Damped Newton", hn, teal, "o"),
                                              ("Gradient descent", hg, blue, None)):
            values = np.asarray(history)
            loss_ax.plot(values[:, 0], values[:, 1], label=name, color=color, marker=marker, ms=4)
            gradient_ax.semilogy(values[:, 0], np.maximum(values[:, 2], 1e-16),
                                 color=color, marker=marker, ms=4)
        loss_ax.set(ylabel="Regularized logistic loss", title="Objective")
        loss_ax.legend(frameon=False)
        gradient_ax.axhline(TOL, ls="--", color="0.45", lw=1, label="Gradient tolerance")
        gradient_ax.set(ylabel="Gradient 2-norm", title="Convergence")
        gradient_ax.legend(frameon=False)
        for ax in (loss_ax, gradient_ax):
            ax.set_xscale("symlog", linthresh=2)
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set(xlabel="Accepted updates", xlim=(0, len(hg) - 1))
        coefficient_ax.bar(np.arange(len(newton)), newton, color=teal)
        coefficient_ax.set(xticks=np.arange(len(newton)), xlabel="Parameter (0 = intercept)",
                           ylabel="Estimated coefficient", title="Newton solution")
        sns.despine(fig=fig)
        fig.savefig(output_dir / "figure.png", dpi=180, facecolor="white")
        plt.close(fig)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    try:
        summary = run(args.output_dir)
    except NotImplementedError as exc:
        parser.exit(2, f"实验 05 尚未完成：{exc}\n请按函数注释独立补全本实验的 3 个核心函数后再运行。\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
