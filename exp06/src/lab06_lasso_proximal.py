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
