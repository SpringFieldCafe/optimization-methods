"""复现实验 04 并保存讲义规定的投影、风险系数与步长对照。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from platform import python_version

import lab04_projected_gradient as lab
import matplotlib
import numpy as np
import scipy

from plot_studies import save_figures


HISTORY_COLUMNS = ("iteration", "objective", "projected_gradient_mapping_norm")
STEP_FACTORS = (0.2, 1.0)
SUPPORT_TOL = 1e-6
KKT_ACTIVE_TOL = 1e-8


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def check(name, error, limit):
    error = float(error)
    if not error <= limit:
        raise RuntimeError(f"{name} 的检查值 {error:.5g} 超出容差 {limit:g}")
    return {"check": name, "value": error, "tolerance": limit, "passed": True}


def projection_study():
    vector = np.array([0.2, -0.4, 1.3])
    projected = lab.project_simplex(vector)
    clipped = np.maximum(vector, 0.0)
    normalized = clipped / clipped.sum()
    rows = []
    for name, point in (("Euclidean projection", projected), ("Clip and normalize", normalized)):
        rows.append({
            "method": name,
            "weight_1": float(point[0]),
            "weight_2": float(point[1]),
            "weight_3": float(point[2]),
            "squared_distance": float(np.sum((point - vector) ** 2)),
            "sum_error": float(abs(point.sum() - 1.0)),
            "nonnegative_error": float(max(0.0, -point.min())),
        })
    checks = [
        check("projection_manual_vector", np.max(np.abs(projected - [0.0, 0.0, 1.0])), 1e-14),
        check("projection_idempotence", np.max(np.abs(lab.project_simplex(projected) - projected)), 1e-14),
        check("projection_manual_distance", abs(rows[0]["squared_distance"] - 0.29), 1e-14),
        check("normalization_manual_distance", abs(rows[1]["squared_distance"] - 317 / 900), 1e-14),
        check("projection_feasibility", max(rows[0]["sum_error"], rows[0]["nonnegative_error"]), 1e-14),
        check("normalization_feasibility", max(rows[1]["sum_error"], rows[1]["nonnegative_error"]), 1e-14),
    ]
    return {"input": vector.tolist(), "rows": rows}, checks


def parameter_case(covariance, returns, gamma, factor, directory):
    weights, history, lipschitz = lab.projected_gradient(covariance, returns, gamma, factor)
    history_values = np.asarray(history)
    record = {
        "gamma": gamma,
        "step_factor": factor,
        "lipschitz": lipschitz,
        "step_size": factor / lipschitz,
        "iterations": len(history) - 1,
        "objective": history[-1][1],
        "mapping_norm": history[-1][2],
        "kkt_residual": lab.kkt_residual(
            weights, lab.objective_gradient(weights, covariance, returns, gamma)
        ),
        "synthetic_return": float(returns @ weights),
        "variance": float(weights @ covariance @ weights),
        "positive_weights": int(np.count_nonzero(weights > SUPPORT_TOL)),
        "sum_error": float(abs(weights.sum() - 1.0)),
        "minimum_weight": float(weights.min()),
        "max_objective_increase": float(max(0.0, np.max(np.diff(history_values[:, 1]), initial=0.0))),
        "weights": weights.tolist(),
    }
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "history.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(HISTORY_COLUMNS)
        writer.writerows(history)
    write_json(directory / "metrics.json", record)
    return record, history_values


def step_weight_study(covariance, returns, cases, histories):
    paths, rows, records, checks = [], [], [], []
    for case, history in zip(cases, histories, strict=True):
        gamma = case["gamma"]
        factor = case["step_factor"]
        alpha = case["step_size"]
        path = np.empty((len(history), returns.size))
        path[0] = 1.0 / returns.size
        for index in range(len(path) - 1):
            weight = path[index]
            gradient = lab.objective_gradient(weight, covariance, returns, gamma)
            path[index + 1] = lab.projected_update(weight, gradient, alpha)

        objectives = np.array([lab.objective(weight, covariance, returns, gamma) for weight in path])
        feasibility = max(np.max(np.abs(path.sum(axis=1) - 1.0)), max(0.0, -path.min()))
        label = f"step_{factor:g}_weight_history"
        checks.extend([
            check(f"{label}_end_weights", np.max(np.abs(path[-1] - case["weights"])), 1e-14),
            check(f"{label}_objectives", np.max(np.abs(objectives - history[:, 1])), 1e-14),
            check(f"{label}_feasibility", feasibility, 1e-12),
        ])

        changes = []
        for index, weight in enumerate(path):
            positive_assets = (np.flatnonzero(weight > SUPPORT_TOL) + 1).tolist()
            if not changes or changes[-1]["positive_assets"] != positive_assets:
                changes.append({"iteration": index, "positive_assets": positive_assets})
            row = {
                "gamma": gamma,
                "step_factor": factor,
                "step_size": alpha,
                "iteration": index,
                "positive_count": len(positive_assets),
                "positive_assets": " ".join(map(str, positive_assets)),
            }
            row.update({f"weight_{asset}": float(value) for asset, value in enumerate(weight, 1)})
            rows.append(row)
        paths.append(path)
        records.append({"step_factor": factor, "row_count": len(path), "support_changes": changes})
    return paths, rows, records, checks


def comparison_rows(cases):
    rows = []
    for case in cases:
        row = case.copy()
        weights = row.pop("weights")
        row.update({f"weight_{index}": value for index, value in enumerate(weights, 1)})
        rows.append(row)
    return rows


def kkt_diagnostics(baseline_data, covariance, returns):
    weights = baseline_data[:, 2]
    gradient = lab.objective_gradient(weights, covariance, returns, lab.RISK_AVERSION)
    active = weights > KKT_ACTIVE_TOL
    multiplier = -float(gradient[active].mean())
    dual_slacks = gradient + multiplier
    rows = [
        {
            "asset": int(asset),
            "synthetic_return": float(mu),
            "pg_weight": float(weight),
            "reference_weight": float(reference),
            "weight_abs_error": float(abs(weight - reference)),
            "gradient": float(grad),
            "dual_slack": float(slack),
            "complementarity": float(abs(weight * slack)),
        }
        for (asset, mu, weight, reference), grad, slack in zip(baseline_data, gradient, dual_slacks)
    ]
    return multiplier, rows


def verify_inputs(draws, returns_drawn, covariance, returns):
    model_covariance = 0.04 * (draws.T @ draws / lab.N_ASSETS + 0.25 * np.eye(lab.N_ASSETS))
    perturbations = np.eye(lab.N_ASSETS) * 1e-6
    initial = np.full(lab.N_ASSETS, 1 / lab.N_ASSETS)
    gradient = lab.objective_gradient(initial, covariance, returns, lab.RISK_AVERSION)
    numerical_gradient = np.array([
        (lab.objective(initial + delta, covariance, returns, lab.RISK_AVERSION)
         - lab.objective(initial - delta, covariance, returns, lab.RISK_AVERSION)) / 2e-6
        for delta in perturbations
    ])
    return [
        check("recreated_covariance", np.max(np.abs(model_covariance - covariance)), 1e-14),
        check("recreated_returns", np.max(np.abs(returns_drawn - returns)), 1e-14),
        check("covariance_symmetry", np.max(np.abs(covariance - covariance.T)), 1e-14),
        check("central_difference_gradient", np.max(np.abs(gradient - numerical_gradient)), 1e-9),
    ]


def run(output_dir=None):
    output = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parents[1] / "results"
    default_output = output / "lab04"
    study_output = output / "studies"
    baseline = lab.run(default_output)
    study_output.mkdir(parents=True, exist_ok=True)

    covariance, returns = lab.make_data()
    spectrum = np.linalg.eigvalsh(covariance)
    saved = np.loadtxt(default_output / "data.csv", delimiter=",", skiprows=1, encoding="utf-8-sig")
    multiplier, kkt_rows = kkt_diagnostics(saved, covariance, returns)
    rng = np.random.default_rng(lab.SEED)
    draws = rng.normal(size=(lab.N_ASSETS, lab.N_ASSETS))
    returns_drawn = rng.uniform(0.03, 0.15, size=lab.N_ASSETS)
    checks = verify_inputs(draws, returns_drawn, covariance, returns)
    checks.extend([
        check("diagonal_lower_eigenvalue_bound", max(0.0, 0.01 - spectrum[0]), 1e-14),
        check("baseline_saved_returns", np.max(np.abs(saved[:, 1] - returns)), 1e-14),
        check("baseline_saved_weights", np.max(np.abs(saved[:, 2] - baseline["weights"])), 1e-14),
    ])
    projection, projection_checks = projection_study()
    checks.extend(projection_checks)

    criteria = [
        ("Budget error", baseline["sum_constraint_error"], 1e-12),
        ("Negative weight", max(0.0, -baseline["minimum_weight"]), 1e-12),
        ("Mapping norm", baseline["projected_gradient_mapping_norm"], 1e-8),
        ("KKT residual", baseline["kkt_residual"], 1e-7),
        ("Objective gap", baseline["objective_gap_abs"], 1e-8),
        ("Weight L2 error", baseline["weight_error_l2"], 1e-5),
    ]
    thresholds = [{"metric": label, "value": value, "limit": limit} for label, value, limit in criteria]
    checks.extend(check(f"default {label.lower()}", value, limit) for label, value, limit in criteria)

    risks, risk_histories = [], []
    for gamma in lab.RISK_COMPARISONS:
        name = format(gamma, "g").replace(".", "_")
        record, history = parameter_case(covariance, returns, gamma, 1.0, study_output / "risk" / f"gamma_{name}")
        risks.append(record)
        risk_histories.append(history)
    steps, step_histories = [], []
    for factor in STEP_FACTORS:
        name = format(factor, "g").replace(".", "_")
        directory = study_output / "step" / f"factor_{name}"
        record, history = parameter_case(covariance, returns, lab.RISK_AVERSION, factor, directory)
        steps.append(record)
        step_histories.append(history)
    for prefix, cases in (("risk", risks), ("step", steps)):
        for index, case in enumerate(cases, 1):
            tag = f"{prefix}_{index}"
            checks.extend([
                check(f"{tag}_budget", case["sum_error"], 1e-12),
                check(f"{tag}_nonnegative", max(0.0, -case["minimum_weight"]), 1e-12),
                check(f"{tag}_mapping", case["mapping_norm"], lab.TOL),
                check(f"{tag}_kkt", case["kkt_residual"], 1e-7),
                check(f"{tag}_objective_increase", case["max_objective_increase"], 1e-14),
            ])
    checks.extend([
        check("nonincreasing_variance", max(0.0, max(np.diff([case["variance"] for case in risks]))), 1e-12),
        check("same_objective_across_steps", abs(steps[0]["objective"] - steps[1]["objective"]), 1e-12),
        check("same_weights_across_steps", np.linalg.norm(np.subtract(steps[0]["weights"], steps[1]["weights"])), 1e-7),
        check("default_repeated_objective", abs(steps[1]["objective"] - baseline["objective"]), 1e-14),
    ])

    weight_paths, weight_rows, weight_cases, weight_checks = step_weight_study(
        covariance, returns, steps, step_histories
    )
    checks.extend(weight_checks)

    write_rows(study_output / "projection.csv", projection["rows"])
    write_rows(study_output / "optimality.csv", thresholds)
    write_rows(study_output / "kkt_by_asset.csv", kkt_rows)
    write_rows(study_output / "risk_comparison.csv", comparison_rows(risks))
    write_rows(study_output / "step_comparison.csv", comparison_rows(steps))
    write_rows(study_output / "step_weight_history.csv", weight_rows)
    write_rows(study_output / "self_checks.csv", checks)
    np.savetxt(study_output / "normal_draws.csv", draws, delimiter=",")
    write_rows(study_output / "spectrum.csv", [
        {"index": index, "covariance_eigenvalue": float(value), "default_hessian_eigenvalue": float(lab.RISK_AVERSION * value)}
        for index, value in enumerate(spectrum, 1)
    ])
    summary = {
        "experiment": "lab04",
        "versions": {"python": python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "matplotlib": matplotlib.__version__},
        "parameters": {"seed": lab.SEED, "asset_count": lab.N_ASSETS, "initial_weight": 1 / lab.N_ASSETS,
                       "default_gamma": lab.RISK_AVERSION, "risk_levels": list(lab.RISK_COMPARISONS),
                       "step_factors": list(STEP_FACTORS), "mapping_tolerance": lab.TOL,
                       "iteration_limit": lab.MAX_ITER, "positive_weight_cutoff": SUPPORT_TOL,
                       "kkt_active_cutoff": KKT_ACTIVE_TOL, "return_bounds": [0.03, 0.15],
                       "covariance_scale": 0.04, "diagonal_addition": 0.25},
        "model": {"covariance_eigenvalues": spectrum.tolist(), "covariance_condition": float(spectrum[-1] / spectrum[0]),
                  "default_hessian_minimum": float(lab.RISK_AVERSION * spectrum[0]),
                  "default_hessian_maximum": float(lab.RISK_AVERSION * spectrum[-1])},
        "projection": projection,
        "baseline": baseline,
        "baseline_checks": thresholds,
        "kkt_multiplier": multiplier,
        "kkt_by_asset": kkt_rows,
        "risk_cases": risks,
        "step_cases": steps,
        "step_weight_history": {"csv": "step_weight_history.csv", "positive_weight_cutoff": SUPPORT_TOL,
                                "cases": weight_cases},
        "self_checks": checks,
    }
    summary["figures"] = save_figures(
        study_output / "figures", draws, covariance, returns, summary,
        risk_histories, step_histories, weight_paths,
    )
    write_json(study_output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    summary = run(args.output_dir)
    print(
        f"实验 04 完成。基准迭代 {summary['baseline']['iterations']} 次，"
        f"{len(summary['self_checks'])} 项数值检查通过，保存 {len(summary['figures']) + 1} 张图。"
    )
