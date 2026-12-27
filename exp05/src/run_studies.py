"""复现实验 05，保存导数、稳定计算、初值与正则化对照。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from platform import python_version

import lab05_logistic_newton as lab
import matplotlib
import numpy as np
import scipy
from scipy.special import expit
import seaborn as sns

from plot_studies import save_figures


DIFFERENCE_STEP = 1e-6
TRACE_CASES = (("newton", "newton", 0.0), ("gradient", "gradient", 0.0),
               ("newton_far_start", "newton", 5.0))
HISTORY_FIELDS = ("iteration", "objective", "gradient_norm", "accepted_step", "backtracks")


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(name, value, tolerance):
    value = float(value)
    if not value <= tolerance:
        raise RuntimeError(f"{name} 的检查值 {value:.5g} 超出容差 {tolerance:g}")
    return {"check": name, "value": value, "tolerance": tolerance}


def finite_differences(theta, z, y, lam, step):
    gradient, columns = [], []
    for delta in step * np.eye(theta.size):
        plus, minus = theta + delta, theta - delta
        gradient.append((lab.objective(plus, z, y, lam) - lab.objective(minus, z, y, lam)) / (2 * step))
        g_plus, _ = lab.gradient_hessian(plus, z, y, lam)
        g_minus, _ = lab.gradient_hessian(minus, z, y, lam)
        columns.append((g_plus - g_minus) / (2 * step))
    return np.asarray(gradient), np.column_stack(columns)


def derivative_study(z, y, lam, theta, lipschitz, names):
    probe = np.linspace(-0.2, 0.2, z.shape[1])
    gradient, hessian = lab.gradient_hessian(probe, z, y, lam)
    estimated_g, estimated_h = finite_differences(probe, z, y, lam, DIFFERENCE_STEP)
    gradient_error = np.abs(gradient - estimated_g)
    hessian_error = np.max(np.abs(hessian - estimated_h), axis=0)
    derivative_rows = [
        {"parameter": name, "analytic_gradient": g, "difference_gradient": estimate,
         "gradient_absolute_error": g_error, "hessian_column_max_error": h_error}
        for name, g, estimate, g_error, h_error in zip(names, gradient, estimated_g, gradient_error, hessian_error)
    ]
    step_rows = []
    for step in 10.0 ** -np.arange(2, 11):
        g, h = finite_differences(probe, z, y, lam, step)
        step_rows.append({"step": step, "gradient_max_error": np.max(np.abs(g - gradient)),
                          "hessian_max_error": np.max(np.abs(h - hessian))})
    spectra = {}
    for name, point in (("zero", np.zeros_like(theta)), ("far", np.full_like(theta, 5.0)), ("solution", theta)):
        _, matrix = lab.gradient_hessian(point, z, y, lam)
        spectra[name] = np.linalg.eigvalsh(matrix)
    spectrum_rows = [
        {"rank": rank + 1, **{name: values[rank] for name, values in spectra.items()},
         "lower_bound": lam, "upper_bound": lipschitz}
        for rank in range(theta.size)
    ]
    checks = [
        check("central_difference_gradient", gradient_error.max(), 1e-7),
        check("central_difference_hessian", hessian_error.max(), 1e-7),
        check("hessian_symmetry", np.max(np.abs(hessian - hessian.T)), 1e-12),
        check("curvature_lower_bound", max(0.0, lam - min(v[0] for v in spectra.values())), 1e-12),
        check("curvature_upper_bound", max(0.0, max(v[-1] for v in spectra.values()) - lipschitz), 1e-12),
        check("global_L_at_zero", abs(lipschitz - spectra["zero"][-1]), 1e-12),
    ]
    return derivative_rows, step_rows, spectrum_rows, checks


def stable_study():
    scores = np.array([-1000.0, 1000.0])
    with np.errstate(over="ignore"):
        positive_exp = np.exp(scores)
        negative_exp = np.exp(-scores)
        direct_softplus = np.log(1.0 + positive_exp)
    return [
        {"score": float(score), "softplus": float(softplus), "sigmoid": float(probability),
         "direct_exp_score": float(positive), "direct_exp_negative_score": float(negative),
         "direct_softplus": float(direct)}
        for score, softplus, probability, positive, negative, direct in zip(
            scores, np.logaddexp(0.0, scores), expit(scores), positive_exp, negative_exp, direct_softplus
        )
    ]


def replay_trace(history, z, y, lam, lipschitz, method, initial):
    theta = np.full(z.shape[1], initial)
    parameters = []
    line_search = []
    objective_error = gradient_error = armijo_excess = 0.0
    first_step = 1.0 if method == "newton" else 1.0 / lipschitz
    for index, row in enumerate(history):
        parameters.append(theta.copy())
        gradient, hessian = lab.gradient_hessian(theta, z, y, lam)
        objective_error = max(objective_error, abs(lab.objective(theta, z, y, lam) - row["objective"]))
        gradient_error = max(gradient_error, abs(np.linalg.norm(gradient) - row["gradient_norm"]))
        if index == len(history) - 1:
            break
        direction = lab.newton_direction(gradient, hessian) if method == "newton" else -gradient
        step, backtracks = row["accepted_step"], row["backtracks"]
        slope = float(gradient @ direction)
        expected_step = first_step * lab.BACKTRACK_FACTOR ** backtracks
        if slope >= 0.0 or not np.isclose(step, expected_step, rtol=1e-14, atol=0.0):
            raise RuntimeError(f"{method} 在第 {index} 步的下降方向或回溯步长与记录不符")
        delta = step * direction
        change = lab.objective_change(theta, delta, z, y, lam)
        bound = lab.ARMIJO_C * step * slope
        armijo_excess = max(armijo_excess, change - bound)
        if backtracks:
            previous = step / lab.BACKTRACK_FACTOR
            if lab.objective_change(theta, previous * direction, z, y, lam) <= lab.ARMIJO_C * previous * slope:
                raise RuntimeError(f"{method} 在第 {index} 步跳过了可接受的步长")
        line_search.append({"iteration": int(row["iteration"]), "initial_step": first_step,
                            "accepted_step": step, "backtracks": int(backtracks),
                            "directional_derivative": slope, "objective_change": change, "armijo_bound": bound})
        theta += delta
    return np.asarray(parameters), line_search, (objective_error, gradient_error, armijo_excess)


def trace_study(source, z, y, lam, lipschitz, names):
    log = np.genfromtxt(source, delimiter=",", names=True, dtype=None, encoding="utf-8-sig", ndmin=1)
    traces, weight_rows, line_rows, checks = {}, [], [], []
    for case, method, initial in TRACE_CASES:
        history = log[log["method"] == case]
        parameters, line_search, errors = replay_trace(history, z, y, lam, lipschitz, method, initial)
        traces[case] = (history, parameters)
        weight_rows.extend({"method": case, "iteration": int(row["iteration"]), **dict(zip(names, theta))}
                           for row, theta in zip(history, parameters))
        line_rows.extend({"method": case, **row} for row in line_search)
        checks.extend([
            check(f"{case}_replay_objective", errors[0], 1e-12),
            check(f"{case}_replay_gradient_norm", errors[1], 1e-12),
            check(f"{case}_armijo_excess", errors[2], 0.0),
            check(f"{case}_terminal_gradient_norm", history[-1]["gradient_norm"], lab.TOL),
        ])
    return traces, weight_rows, line_rows, checks


def regularization_study(z, y, names):
    comparisons, coefficients, histories, history_rows = [], [], {}, []
    for lam in lab.REGULARIZATION_COMPARISONS:
        theta, history, _ = lab.solve(z, y, lam, "newton")
        probabilities = expit(z @ theta)
        comparisons.append({
            "lambda": lam, "iterations": len(history) - 1, "parameter_norm": float(np.linalg.norm(theta)),
            "training_accuracy": float(np.mean((probabilities >= 0.5) == y)),
            "gradient_norm": history[-1][2], "objective": history[-1][1],
        })
        coefficients.append({"lambda": lam, **dict(zip(names, theta))})
        histories[lam] = np.asarray(history)
        history_rows.extend({"lambda": lam, **dict(zip(HISTORY_FIELDS, row))} for row in history)
    return comparisons, coefficients, histories, history_rows


def prediction_study(z, y, theta):
    scores = z @ theta
    probabilities = expit(scores)
    labels = y.astype(int)
    predictions = (probabilities >= 0.5).astype(int)
    counts = np.zeros((2, 2), dtype=int)
    np.add.at(counts, (labels, predictions), 1)
    rows = [
        {"sample": index, "label": int(label), "score": score, "probability": probability, "prediction": int(prediction)}
        for index, (label, score, probability, prediction) in enumerate(
            zip(labels, scores, probabilities, predictions), start=1
        )
    ]
    return rows, counts


def run(output_dir):
    baseline_dir = output_dir / "lab05"
    baseline = lab.run(baseline_dir)
    study_dir = output_dir / "studies"
    study_dir.mkdir(parents=True, exist_ok=True)

    z, y = lab.make_data()
    names = ["intercept", *[f"x{index}" for index in range(1, z.shape[1])]]
    lam = lab.REGULARIZATION
    lipschitz = baseline["global_gradient_L"]
    traces, weights, steps, checks = trace_study(baseline_dir / "history.csv", z, y, lam, lipschitz, names)
    theta = traces["newton"][1][-1]
    derivatives, differences, spectra, derivative_checks = derivative_study(z, y, lam, theta, lipschitz, names)
    checks.extend(derivative_checks)
    stable = stable_study()
    comparisons, coefficients, reg_histories, reg_rows = regularization_study(z, y, names)
    predictions, confusion = prediction_study(z, y, theta)
    checks.extend([
        check("replayed_newton_parameters", np.linalg.norm(theta - baseline["parameters"]), 1e-12),
        check("newton_gradient_parameter_distance",
              np.linalg.norm(theta - traces["gradient"][1][-1]), 1e-5),
        check("far_start_parameter_distance",
              np.linalg.norm(theta - traces["newton_far_start"][1][-1]), 1e-5),
        check("stable_tail_evaluation_error", max(abs(stable[0]["softplus"]), abs(stable[0]["sigmoid"]),
              abs(stable[1]["softplus"] - 1000), abs(stable[1]["sigmoid"] - 1)), 0.0),
        check("training_accuracy", abs(np.trace(confusion) / len(y) - baseline["training_accuracy"]), 1e-15),
    ])

    for filename, rows in (
        ("derivatives.csv", derivatives), ("difference_steps.csv", differences),
        ("hessian_spectra.csv", spectra), ("stable_evaluation.csv", stable),
        ("parameter_history.csv", weights), ("line_search.csv", steps),
        ("regularization.csv", comparisons), ("regularization_coefficients.csv", coefficients),
        ("regularization_history.csv", reg_rows), ("training_predictions.csv", predictions),
        ("self_checks.csv", checks),
    ):
        write_rows(study_dir / filename, rows)
    figure_names = save_figures(
        study_dir / "figures", data=(z[:, 1:], y), names=names, traces=traces,
        derivatives=(derivatives, differences, spectra), stable=stable,
        regularization=(comparisons, coefficients, reg_histories),
        training=(predictions, confusion), lam=lam, tolerance=lab.TOL,
    )
    summary = {
        "seed": lab.SEED, "samples": len(y), "features": z.shape[1] - 1,
        "settings": {"lambda": lam, "gradient_tolerance": lab.TOL, "max_iterations": lab.MAX_ITER,
                     "armijo_c": lab.ARMIJO_C, "backtrack_factor": lab.BACKTRACK_FACTOR,
                     "central_difference_step": DIFFERENCE_STEP, "initial_values": [0, 5]},
        "versions": {"python": python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "matplotlib": matplotlib.__version__, "seaborn": sns.__version__},
        "baseline": baseline, "regularization": comparisons, "confusion_matrix": confusion.tolist(),
        "checks": checks, "original_figure": "lab05/figure.png", "study_figures": figure_names,
    }
    (study_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    result = run(args.output_dir)
    baseline = result["baseline"]
    print(f"实验 05 完成，牛顿法 {baseline['newton_iterations']} 步，梯度法 {baseline['gradient_iterations']} 步，"
          f"{len(result['checks'])} 项检查通过，保存 {1 + len(result['study_figures'])} 张图。")
