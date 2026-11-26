"""实验02：最小二乘与步长选择。

比较四组固定步长下梯度下降的稳定性与收敛速度。

只用 NumPy 实现核心迭代；lstsq 作为独立参照。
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

SEED = 20261002
N_SAMPLES, N_FEATURES = 120, 6
HESSIAN_EIGENVALUES = np.array([1.0, 1.5, 2.0, 4.0, 6.0, 9.0])
TRUE_COEFFICIENTS = np.array([2.0, -1.0, 0.5, 0.0, 1.2, -0.7])
NOISE_STD = 0.15
ITERATIONS = 160
STEP_MULTIPLIERS = {"slow_0.1_over_L": 0.1, "standard_1_over_L": 1.0, "near_limit_1.9_over_L": 1.9, "unstable_2.1_over_L": 2.1}


def make_data():
    rng = np.random.default_rng(SEED)
    # QR 生成正交列，再控制每列尺度，使 A.T@A/m 的谱可解释。
    orthogonal, _ = np.linalg.qr(rng.normal(size=(N_SAMPLES, N_FEATURES)))
    a = orthogonal * np.sqrt(N_SAMPLES * HESSIAN_EIGENVALUES)[None, :]
    b = a @ TRUE_COEFFICIENTS + rng.normal(0.0, NOISE_STD, N_SAMPLES)
    return a, b


def least_squares_gradient(a, b, x):
    """02-1：计算平均平方残差目标的梯度。

    输入：a 为 shape=(m, n)，b 为 shape=(m,)，x 为 shape=(n,) 的 NumPy 数组。
    返回：shape=(n,) 的浮点数组，与参数 x 的维度相同。
    数学提示：目标为 ||a@x-b||^2/(2m)，其梯度是 a.T 乘残差，再除以样本数 m。
    样本数由 a.shape[0] 获取，适用于不同规模的输入。
    """
    return a.T @ (a @ x - b) / a.shape[0]


def gradient_lipschitz_constant(hessian):
    """02-2：由对称正定 Hessian 求梯度的 Lipschitz 常数 L。

    输入：hessian 为 shape=(n, n) 的实对称正定 NumPy 数组。
    返回：Python float，等于 hessian 的最大特征值。
    数学提示：本实验二次目标的 L=lambda_max(H)。可用 np.linalg.eigvalsh 求对称矩阵谱。
    L 由实际 Hessian 的谱决定，适用于不同的特征值设置。
    """
    return float(np.linalg.eigvalsh(hessian)[-1])


def gradient_step(x, gradient, alpha):
    """02-3：计算一次固定步长梯度下降。

    输入：x 与 gradient 均为 shape=(n,)；alpha 为正的标量步长。
    返回：shape=(n,) 的新参数数组，不要原地修改输入 x。
    数学提示：从当前点沿负梯度方向走 alpha 倍梯度，得到下一步参数。
    本函数只完成一步，迭代次数与步长对照由 run 提供。
    """
    return x - alpha * gradient


def run(output_dir=None) -> dict:
    out = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent.parent / "results" / "lab02"
    out.mkdir(parents=True, exist_ok=True)
    a, b = make_data()
    m = len(b)
    hessian = a.T @ a / m
    eigenvalues = np.linalg.eigvalsh(hessian)
    mu = float(eigenvalues[0])
    lipschitz = gradient_lipschitz_constant(hessian)
    reference, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    def objective(x):
        residual = a @ x - b
        return float(residual @ residual / (2.0 * m))
    f_star = objective(reference)
    curves, summary, rows = {}, {}, []
    for name, multiplier in STEP_MULTIPLIERS.items():
        alpha = multiplier / lipschitz
        x = np.zeros(N_FEATURES)
        history = []
        # 相同数据、初值和迭代次数下只改变步长，保证对照有明确解释。
        for k in range(ITERATIONS + 1):
            gradient = least_squares_gradient(a, b, x)
            loss = objective(x)
            error = float(np.linalg.norm(x - reference))
            history.append((k, loss, loss - f_star, error, float(np.linalg.norm(gradient))))
            rows.append([name, alpha, *history[-1]])
            if k < ITERATIONS:
                x = gradient_step(x, gradient, alpha)
        rho = float(np.max(np.abs(1.0 - alpha * eigenvalues)))
        curves[name] = np.array(history)
        summary[name] = {
            "step_size": alpha, "spectral_radius": rho,
            "final_objective": history[-1][1], "final_objective_gap": history[-1][2],
            "final_parameter_error": history[-1][3], "final_gradient_norm": history[-1][4],
            "objective_gap_ratio": history[-1][2] / history[0][2],
        }
    good = summary["standard_1_over_L"]
    bad = summary["unstable_2.1_over_L"]
    if rank != N_FEATURES or good["final_parameter_error"] > 1e-6 or good["final_gradient_norm"] > 1e-6:
        raise RuntimeError("稳定步长未通过最小二乘解与梯度检查。")
    if bad["spectral_radius"] <= 1.0 or bad["objective_gap_ratio"] < 1e6:
        raise RuntimeError("过大步长未呈现预期的发散，请检查主特征方向分量。")
    if not np.all(np.isfinite(np.array(rows, dtype=object)[:, 2:].astype(float))):
        raise RuntimeError("迭代出现非有限数，应缩短发散对照的运行时间。")
    with (out / "history.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "step_size", "iteration", "objective", "objective_gap", "parameter_error", "gradient_norm"])
        writer.writerows(rows)
    with (out / "data.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([f"a{j + 1}" for j in range(N_FEATURES)] + ["b"])
        writer.writerows(np.column_stack((a, b)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for name, curve in curves.items():
        axes[0].semilogy(curve[:, 0], np.maximum(curve[:, 2], 1e-16), label=name.replace("_over_L", "/L"))
        if name != "unstable_2.1_over_L":
            axes[1].semilogy(curve[:, 0], np.maximum(curve[:, 3], 1e-16), label=name.replace("_over_L", "/L"))
    axes[0].set(xlabel="Iteration", ylabel="Objective gap (floor 1e-16)", title="Stability depends on step size")
    axes[1].set(xlabel="Iteration", ylabel="Distance to least-squares solution", title="Stable methods at the same iteration budget")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.savefig(out / "figure.png", dpi=170)
    plt.close(fig)
    metrics = {
        "experiment": "lab02", "seed": SEED, "samples": m, "features": N_FEATURES,
        "iterations": ITERATIONS, "noise_std": NOISE_STD,
        "hessian_eigenvalues": eigenvalues.tolist(), "L": lipschitz, "mu": mu,
        "condition_number": lipschitz / mu, "stable_step_interval": [0.0, 2.0 / lipschitz],
        "stable_interval_endpoints_excluded": True,
        "reference_objective": f_star, "reference_coefficients": reference.tolist(),
        "reference_gradient_norm": float(np.linalg.norm(least_squares_gradient(a, b, reference))),
        "methods": summary,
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
    print(f"实验02完成：随机种子 {result['seed']}，{result['samples']} 个样本，"
          f"{result['features']} 个特征，{result['iterations']} 步迭代。")
    print(f"L={result['L']:.6g}，mu={result['mu']:.6g}，"
          f"参照目标值={result['reference_objective']:.8g}。")
    for name, values in result["methods"].items():
        print(f"{name}：步长={values['step_size']:.6g}，"
              f"谱半径={values['spectral_radius']:.6g}，"
              f"目标差={values['final_objective_gap']:.3e}，"
              f"参数误差={values['final_parameter_error']:.3e}。")
    print("完整指标已保存到 metrics.json，数据和图表已写入同一输出目录。")
