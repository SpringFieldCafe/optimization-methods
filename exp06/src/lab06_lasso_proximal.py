"""实验 06：Lasso 的 ISTA、FISTA 与非光滑最优性条件。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from plot_studies import save_figures

SEED = 202606
N_SAMPLES = 120
N_FEATURES = 40
REGULARIZATION = 0.08
REGULARIZATION_COMPARISONS = (0.02, 0.08, 0.25)
TOL = 1e-8
MAX_ITER = 30000
SUPPORT_THRESHOLD = 1e-6
INCREASE_THRESHOLD = 1e-13
THRESHOLD_EXAMPLE = (-2.0, -0.4, 0.0, 0.7, 2.0)


def make_data():
    """生成有相邻相关性的特征，并按每列均方根标准化。"""
    rng = np.random.default_rng(SEED)
    feature_covariance = 0.7 ** np.abs(np.arange(N_FEATURES)[:, None] - np.arange(N_FEATURES))
    a = rng.normal(size=(N_SAMPLES, N_FEATURES)) @ np.linalg.cholesky(feature_covariance).T
    a /= np.sqrt(np.mean(a * a, axis=0))
    truth = np.zeros(N_FEATURES)
    truth[[0, 4, 9, 15, 24, 31]] = [2.0, -1.7, 1.4, -1.1, 0.8, -0.6]
    b = a @ truth + 0.08 * rng.normal(size=N_SAMPLES)
    return a, b, truth


def soft_threshold(v, threshold):
    """逐坐标向零收缩，阈值内与阈值端点返回精确零。"""
    return np.sign(v) * np.maximum(np.abs(v) - threshold, 0.0)


def proximal_update(point, gradient, alpha, lam):
    """对平方损失做梯度步，再以 alpha * lam 为阈值。"""
    return soft_threshold(point - alpha * gradient, alpha * lam)


def fista_momentum(new_w, old_w, t):
    """使用本轮旧动量和前后两次迭代构造外推点。"""
    new_t = (1.0 + (1.0 + 4.0 * t * t) ** 0.5) / 2.0
    return new_w + ((t - 1.0) / new_t) * (new_w - old_w), new_t


def objective(w, a, b, lam):
    residual = a @ w - b
    return float(residual @ residual / (2.0 * len(b)) + lam * np.sum(np.abs(w)))


def proximal_mapping(w, a, b, lam, alpha):
    grad = a.T @ (a @ w - b) / len(b)
    return (w - proximal_update(w, grad, alpha, lam)) / alpha


def kkt_components(w, a, b, lam):
    """分别计算活跃坐标的站点误差和零坐标的边界违例。"""
    grad = a.T @ (a @ w - b) / len(b)
    active = np.abs(w) > 1e-7
    active_error = np.max(np.abs(grad[active] + lam * np.sign(w[active]))) if np.any(active) else 0.0
    inactive_error = np.max(np.maximum(np.abs(grad[~active]) - lam, 0.0)) if np.any(~active) else 0.0
    return float(active_error), float(inactive_error)


def kkt_residual(w, a, b, lam):
    return max(kkt_components(w, a, b, lam))


def solve(a, b, lam, method, step_factor=1.0, tol=TOL):
    """ISTA 在当前点求梯度，FISTA 在外推点求梯度。

    FISTA 采用经典 t 更新，不强制目标逐轮下降；停止判断总是在实际解 w 上计算。
    步长 alpha<=1/L，其中 L=||A||_2²/m，对应目标中的平均平方损失。
    """
    if method not in ("ista", "fista"):
        raise ValueError("method 应为 ista 或 fista")
    if not 0 < step_factor <= 1:
        raise ValueError("step_factor 应处于 (0,1]，以满足本实验的步长条件")
    lip = float(np.linalg.norm(a, 2) ** 2 / len(b))
    alpha = step_factor / lip
    w = np.zeros(a.shape[1])
    extrapolated = w.copy()
    t = 1.0
    history = []
    for iteration in range(MAX_ITER + 1):
        mapping_norm = float(np.linalg.norm(proximal_mapping(w, a, b, lam, alpha)))
        history.append((iteration, objective(w, a, b, lam), mapping_norm))
        if mapping_norm <= tol:
            return w, history, lip
        point = w if method == "ista" else extrapolated
        grad = a.T @ (a @ point - b) / len(b)
        new_w = proximal_update(point, grad, alpha, lam)
        if method == "fista":
            extrapolated, t = fista_momentum(new_w, w, t)
        w = new_w
    raise RuntimeError(f"{method} 未在迭代上限内满足近端梯度映射容差")


def qp_reference(a, b, lam):
    """用 w=u-v、u>=0、v>=0 将 Lasso 写成光滑凸二次规划。

    目标 = ||A(u-v)-b||²/(2m)+lambda*sum(u+v)。最优解可取
    u_i v_i=0，因此该问题与 Lasso 等价。普通光滑求解器只接收这个
    光滑重写后的问题，绝不直接接收含 abs(w) 的原目标。
    """
    n = a.shape[1]

    def fun(split):
        residual = a @ (split[:n] - split[n:]) - b
        return float(residual @ residual / (2.0 * len(b)) + lam * split.sum())

    def jac(split):
        grad = a.T @ (a @ (split[:n] - split[n:]) - b) / len(b)
        return np.concatenate([grad + lam, -grad + lam])

    result = minimize(
        fun,
        np.zeros(2 * n),
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, None)] * (2 * n),
        options={"ftol": 1e-13, "maxiter": 3000},
    )
    if not result.success:
        raise RuntimeError(f"Lasso 等价二次规划参照失败：{result.message}")
    return result.x[:n] - result.x[n:], result


def support(w):
    return np.flatnonzero(np.abs(w) > SUPPORT_THRESHOLD).tolist()


def compare_parameters(a, b, truth, baseline, reference_obj):
    regularization_cases = []
    for lam in REGULARIZATION_COMPARISONS:
        if lam == REGULARIZATION:
            w, history = baseline
        else:
            w, history, _ = solve(a, b, lam, "fista")
        row = {
            "lambda": lam,
            "iterations": len(history) - 1,
            "nonzero_coefficients": len(support(w)),
            "training_rmse": float(np.sqrt(np.mean((a @ w - b) ** 2))),
            "coefficient_error_l2": float(np.linalg.norm(w - truth)),
            "kkt_residual": kkt_residual(w, a, b, lam),
        }
        regularization_cases.append((row, w, history))

    w_loose, h_loose, _ = solve(a, b, REGULARIZATION, "fista", tol=1e-4)
    w_tight, h_tight = baseline
    tolerance_cases = []
    for tol, w, history in ((1e-4, w_loose, h_loose), (TOL, w_tight, h_tight)):
        row = {
            "tolerance": tol,
            "iterations": len(history) - 1,
            "mapping_norm": history[-1][2],
            "objective_gap_abs": abs(history[-1][1] - reference_obj),
        }
        tolerance_cases.append((row, w, history))
    return regularization_cases, tolerance_cases


def zero_threshold_study(a, b):
    gradient_abs = np.abs(a.T @ b / len(b))
    threshold = float(gradient_abs.max())
    lam = 2.0 * threshold
    zero = np.zeros(a.shape[1])
    results = {}
    coefficients = {}
    histories = {}
    for method in ("ista", "fista"):
        w, history, _ = solve(a, b, lam, method)
        residual = kkt_residual(w, a, b, lam)
        if len(history) != 1 or np.any(w) or history[-1][2] != 0.0 or residual != 0.0:
            raise RuntimeError(f"{method} 未在零初值处通过零解核验")
        results[method] = {
            "iterations": len(history) - 1,
            "nonzero_coefficients": len(support(w)),
            "mapping_norm": history[-1][2],
            "kkt_residual": residual,
            "objective": history[-1][1],
        }
        coefficients[method] = w
        histories[method] = history
    boundary = [
        {
            "threshold_multiple": factor,
            "lambda": factor * threshold,
            "zero_kkt_residual": kkt_residual(zero, a, b, factor * threshold),
        }
        for factor in (0.99, 1.0, 2.0)
    ]
    if boundary[0]["zero_kkt_residual"] <= 0 or boundary[1]["zero_kkt_residual"] > 1e-12:
        raise RuntimeError("零向量在临界正则值两侧的 KKT 核验失败")
    metrics = {"lambda_threshold": threshold, "lambda_used": lam, "boundary": boundary, "methods": results}
    return metrics, gradient_abs, coefficients, histories


def write_history(path, histories):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "iteration", "objective", "proximal_gradient_mapping_norm"])
        for name, history in histories.items():
            writer.writerows((name, *row) for row in history)


def write_coefficients(path, columns):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature", *columns])
        writer.writerows(zip(range(1, N_FEATURES + 1), *columns.values()))


def write_metrics(path, metrics):
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_cases(parent, parameter, cases):
    for row, w, history in cases:
        folder = parent / f"{parameter}_{row[parameter]:g}"
        folder.mkdir(parents=True, exist_ok=True)
        write_history(folder / "history.csv", {"fista": history})
        write_coefficients(folder / "coefficients.csv", {"fista": w})
        write_metrics(folder / "metrics.json", row)
