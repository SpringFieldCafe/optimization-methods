"""Reproduce all five Lab 02 tasks using the completed starter interfaces."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import lab02_least_squares as main

TOLERANCE = 1e-6
EXTRA_BUDGET = 10000
PLOT_FLOOR = 1e-16
HISTORY_KEYS = ["iteration", "objective", "objective_gap", "quadratic_gap",
                "parameter_error", "gradient_norm", "true_parameter_error",
                "residual_rms", "step_norm", "max_eigenvector_component"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def save_rows(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / f"{name}.json", rows)
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def objective(a, b, x):
    residual = a @ x - b
    return float(residual @ residual / (2 * len(b)))


def problem(a, b):
    hessian = a.T @ a / len(b)
    eigenvalues, eigenvectors = np.linalg.eigh(hessian)
    direction = eigenvectors[:, -1].copy()
    direction *= np.sign(direction[np.argmax(np.abs(direction))])
    reference, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
    if rank != a.shape[1]:
        raise RuntimeError("A parameter comparison lost full column rank.")
    return dict(a=a, b=b, hessian=hessian, eigenvalues=eigenvalues,
                eigenvectors=eigenvectors, direction=direction, reference=reference,
                rank=int(rank), L=main.gradient_lipschitz_constant(hessian),
                mu=float(eigenvalues[0]), f_star=objective(a, b, reference))


def trace(p, multiplier, max_steps=main.ITERATIONS, stop_when_converged=False):
    x = np.zeros(p["a"].shape[1])
    alpha, rows, step_norm = multiplier / p["L"], [], 0.0
    for k in range(max_steps + 1):
        gradient = main.least_squares_gradient(p["a"], p["b"], x)
        error = x - p["reference"]
        loss = objective(p["a"], p["b"], x)
        parameter_error, gradient_norm = float(np.linalg.norm(error)), float(np.linalg.norm(gradient))
        values = [k, loss, loss - p["f_star"], float(error @ p["hessian"] @ error / 2),
                  parameter_error, gradient_norm, float(np.linalg.norm(x - main.TRUE_COEFFICIENTS)),
                  float(np.linalg.norm(p["a"] @ x - p["b"]) / np.sqrt(len(p["b"]))),
                  step_norm, float(error @ p["direction"])]
        rows.append(dict(zip(HISTORY_KEYS, values), **{f"x{j}": float(v) for j, v in enumerate(x)}))
        if k == max_steps or (stop_when_converged and k >= main.ITERATIONS
                              and parameter_error < TOLERANCE and gradient_norm < TOLERANCE):
            break
        next_x = main.gradient_step(x, gradient, alpha)
        step_norm = float(np.linalg.norm(next_x - x))
        x = next_x
    if not np.isfinite(np.array([[row[key] for key in row] for row in rows], dtype=float)).all():
        raise RuntimeError("A history contains a non-finite value.")
    return rows


def spectrum_summary(p, multiplier):
    return {"step_multiplier": float(multiplier), "step_size": multiplier / p["L"],
            "rho": float(np.max(np.abs(1 - multiplier / p["L"] * p["eigenvalues"]))),
            "mu": p["mu"], "L": p["L"], "kappa": p["L"] / p["mu"], "rank": p["rank"]}


def first_step(rows, key):
    return next((row["iteration"] for row in rows if row[key] < TOLERANCE), None)


def tagged(rows, **tags):
    return [dict(tags, **row) for row in rows]


def column(rows, key):
    return np.array([row[key] for row in rows])


def x_at(row):
    return np.array([row[f"x{j}"] for j in range(main.N_FEATURES)])


def plot_history(ax, rows, key, label, **style):
    ax.semilogy(column(rows, "iteration"), np.maximum(column(rows, key), PLOT_FLOOR),
                label=label, **style)
    ax.set_xlabel("Iteration")
    ax.grid(alpha=.25)


def figures(out, p, defaults, checkpoints, boundary, conditions, fd, scan, noises, summary):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "legend.fontsize": 9})
    saved = []

    def finish(fig, name, note=None):
        if note:
            fig.supxlabel(textwrap.fill(note, width=94), fontsize=9)
        fig.savefig(out / f"{name}.png", dpi=180)
        plt.close(fig)
        saved.append(f"studies/figures/{name}.png")

    def grid(nrows, ncols, size):
        if nrows == 1:
            return plt.subplots(ncols, 1, figsize=(6.4, 2.6 * ncols + .5), layout="constrained")
        if (nrows, ncols) == (2, 3):
            fig, axes = plt.subplots(3, 2, figsize=(6.5, 9), layout="constrained")
            return fig, axes.reshape(2, 3)
        return plt.subplots(nrows, ncols, figsize=(6.5, 8.3), layout="constrained")

    fig, axes = grid(1, 3, (14, 4.2))
    for method, (multiplier, rows) in defaults.items():
        for ax, key in zip(axes, ["objective_gap", "parameter_error", "gradient_norm"]):
            plot_history(ax, rows, key, f"alpha L={multiplier:g}")
    for ax, title in zip(axes, ["Raw objective gap (plot floor only)", "Distance to least-squares solution", "Gradient norm"]):
        ax.set_title(title)
        ax.legend()
    finish(fig, "01_default_convergence", "Plot floor = 1e-16; objective subtraction near zero reflects roundoff.")

    fig, axes = grid(1, 3, (14, 4.2))
    for method, (multiplier, _) in defaults.items():
        rows = [row for row in checkpoints if row["method"] == method]
        for ax, key in zip(axes, ["objective_gap", "parameter_error", "gradient_norm"]):
            plot_history(ax, rows, key, f"alpha L={multiplier:g}", marker="o")
            ax.set_xticks([0, 20, 80, 160])
    for ax, title in zip(axes, ["Objective gap at common checkpoints", "Parameter error at common checkpoints", "Gradient norm at common checkpoints"]):
        ax.set_title(title)
        ax.legend()
    finish(fig, "02_common_checkpoints", "Values come from the default history.csv; all methods use the same data and initial point.")

    fig, axes = grid(1, 2, (12, 4.4))
    alpha_l = np.linspace(0, 2.15, 861)
    multipliers = 1 - alpha_l[:, None] * p["eigenvalues"][None, :] / p["L"]
    axes[0].plot(alpha_l, np.max(np.abs(multipliers), axis=1), color="black", label="rho")
    for multiplier, _ in defaults.values():
        axes[0].scatter(multiplier, spectrum_summary(p, multiplier)["rho"], label=f"alpha L={multiplier:g}")
    for j, eigenvalue in enumerate(p["eigenvalues"]):
        axes[1].plot(alpha_l, multipliers[:, j], label=f"lambda={eigenvalue:g}")
    for ax in axes:
        ax.axvline(2, color="gray", ls="--")
        ax.axhline(1, color="gray", ls=":")
        ax.set_xlabel("alpha L")
        ax.grid(alpha=.25)
        ax.legend()
    axes[0].set(title="Worst-direction contraction", ylabel="Spectral radius")
    axes[1].axhline(-1, color="gray", ls=":")
    axes[1].set(title="Signed factor on every eigenvector", ylabel="1 - alpha lambda")
    finish(fig, "03_spectral_radius_and_factors")

    fig, axes = grid(1, 2, (12, 4.4))
    for multiplier in [1.99, 2., 2.01]:
        rows = boundary[multiplier]
        k, component = column(rows, "iteration"), column(rows, "max_eigenvector_component")
        axes[0].plot(k[:41], component[:41], marker=".", label=f"alpha L={multiplier:g}")
        axes[1].plot(k, component / component[0], label=f"alpha L={multiplier:g}")
    axes[0].set(title="Signed largest-eigenvalue component, first 40 steps", ylabel="<x - x*, v_max>")
    axes[1].set(title="Signed component relative to its initial value", ylabel="Component / initial component")
    for ax in axes:
        ax.set_xlabel("Iteration")
        ax.grid(alpha=.25)
        ax.legend()
    finish(fig, "04_boundary_signed_direction", "Boundary oscillation or growth requires a nonzero initial component along v_max.")

    fig, axes = grid(1, 2, (12, 4.4))
    for multiplier, rows in boundary.items():
        plot_history(axes[0], rows, "parameter_error", f"alpha L={multiplier:g}")
        plot_history(axes[1], rows[1:], "step_norm", f"alpha L={multiplier:g}")
    axes[0].set_title("Error norm at all seven step sizes")
    axes[1].set_title("Norm of each actual update")
    for ax in axes:
        ax.legend()
    finish(fig, "05_boundary_error_and_updates")

    for extended, number in [(False, "06"), (True, "07")]:
        fig, axes = grid(1, 2, (12, 4.4))
        for mu, rows in conditions.items():
            chosen = rows if extended else rows[:main.ITERATIONS + 1]
            for ax, key in zip(axes, ["parameter_error", "gradient_norm"]):
                plot_history(ax, chosen, key, f"mu={mu:g}, kappa={9 / mu:g}")
        for ax, title in zip(axes, ["Parameter error", "Gradient norm"]):
            ax.axhline(TOLERANCE, color="black", ls="--", label="1e-6 threshold")
            ax.set_title(title + (": increased budget" if extended else ": same 160 steps"))
            ax.legend()
        finish(fig, number + ("_condition_extended_budget" if extended else "_condition_common_budget"))

    fig, axes = grid(1, 2, (12, 4.4))
    positions = np.arange(len(fd))
    axes[0].bar(positions - .18, [row["analytic_gradient"] for row in fd], .36, label="Analytic")
    axes[0].bar(positions + .18, [row["central_difference"] for row in fd], .36, label="Central, h=1e-5")
    axes[0].set(xticks=positions, xticklabels=[f"Coordinate {row['coordinate']}" for row in fd], ylabel="Gradient component", title="Initial gradient: two independent checks")
    axes[0].legend()
    for coordinate in [0, 1]:
        rows = [row for row in scan if row["coordinate"] == coordinate]
        axes[1].semilogx(column(rows, "h"), column(rows, "absolute_error"), marker=".", label=f"Coordinate {coordinate}")
    axes[1].axvline(1e-5, color="black", ls="--")
    axes[1].set(title="Difference-step sensitivity", xlabel="Central-difference h", ylabel="Absolute gradient error")
    axes[1].legend()
    axes[1].grid(alpha=.25)
    finish(fig, "08_finite_difference", "For a quadratic, central differences are exact in exact arithmetic; small h exposes cancellation.")

    fig, axes = grid(1, 3, (14, 4.3))
    for sigma, (_, rows) in noises.items():
        for ax, key in zip(axes, ["objective_gap", "parameter_error", "true_parameter_error"]):
            plot_history(ax, rows, key, f"noise std={sigma:g}")
    for ax, title in zip(axes, ["Raw objective gap (plot floor only)", "Optimization error: ||x - x*||", "Error to generating coefficients"]):
        ax.set_title(title)
        ax.legend()
    finish(fig, "09_noise_convergence", "All noise levels share the same matrix, initial point and underlying Gaussian sample.")

    fig, axes = grid(1, 3, (14, 4.3))
    noise_rows = summary["noise"]
    labels = [f"sigma={row['noise_std']:g}" for row in noise_rows]
    axes[0].bar(labels, [row["reference_objective"] for row in noise_rows])
    axes[0].set(title="Minimum training objective", ylabel="f*")
    axes[1].bar(np.arange(3) - .18, [row["estimation_error"] for row in noise_rows], .36, label="||x* - w_true||")
    axes[1].bar(np.arange(3) + .18, [row["final_parameter_error"] for row in noise_rows], .36, label="||x_160 - x*||")
    axes[1].set(xticks=np.arange(3), xticklabels=labels, title="Estimation and optimization errors")
    axes[1].legend()
    axes[2].bar(np.arange(3) - .18, [row["reference_residual_rms"] for row in noise_rows], .36, label="At x*")
    axes[2].bar(np.arange(3) + .18, [row["final_residual_rms"] for row in noise_rows], .36, label="At x_160")
    axes[2].set(xticks=np.arange(3), xticklabels=labels, title="Residual RMS")
    axes[2].legend()
    finish(fig, "10_noise_residual_and_estimation", "Tiny zero-noise residuals reflect floating-point arithmetic; positive-noise residuals remain at the optimum.")

    fig, axes = grid(1, 3, (14, 4.3))
    fitted = p["a"] @ p["reference"]
    residual = fitted - p["b"]
    axes[0].scatter(p["b"], fitted, s=16, alpha=.7)
    limits = [min(p["b"].min(), fitted.min()), max(p["b"].max(), fitted.max())]
    axes[0].plot(limits, limits, color="black", ls="--")
    axes[0].set(title="Default least-squares fit", xlabel="Observed b", ylabel="Fitted A x*")
    axes[1].plot(np.arange(len(residual)), residual, marker=".", lw=.6)
    axes[1].axhline(0, color="black", ls="--")
    axes[1].set(title="Default optimum residuals", xlabel="Sample", ylabel="A x* - b")
    axes[2].hist(residual, bins=16, edgecolor="white")
    axes[2].set(title="Residual distribution", xlabel="A x* - b", ylabel="Count")
    finish(fig, "11_default_fit_and_residuals")

    fig, axes = grid(1, 2, (12, 5))
    for ax, pair in zip(axes, [(0, 1), (4, 5)]):
        paths = [(multiplier, rows if multiplier < 2 else rows[:21]) for multiplier, rows in defaults.values()]
        points = np.vstack([np.array([[row[f"x{pair[0]}"], row[f"x{pair[1]}"]] for row in rows]) for _, rows in paths])
        lo, hi = points.min(axis=0), points.max(axis=0)
        margin = .12 * np.maximum(hi - lo, .1)
        u, v = np.meshgrid(np.linspace(lo[0] - margin[0], hi[0] + margin[0], 160), np.linspace(lo[1] - margin[1], hi[1] + margin[1], 160))
        error = np.stack([u - p["reference"][pair[0]], v - p["reference"][pair[1]]], axis=-1)
        reduced_hessian = p["hessian"][np.ix_(pair, pair)]
        values = np.einsum("...i,ij,...j->...", error, reduced_hessian, error) / 2
        contour = ax.contour(u, v, values, levels=np.geomspace(max(float(values.max()) * 1e-5, 1e-5), float(values.max()), 8), cmap="cividis", linewidths=.8)
        ax.clabel(contour, fontsize=9, fmt="%.2g")
        for multiplier, rows in paths:
            ax.plot(column(rows, f"x{pair[0]}"), column(rows, f"x{pair[1]}"), marker=".", ms=2, label=f"alpha L={multiplier:g}")
        ax.scatter(*p["reference"][list(pair)], color="black", marker="*", s=75, label="x* projection", zorder=5)
        ax.set(xlabel=f"Coordinate {pair[0]}", ylabel=f"Coordinate {pair[1]}", title=f"Coordinates {pair[0]}, {pair[1]}")
        ax.legend()
    finish(fig, "12_coordinate_contours_and_paths", "Contours fix other coordinates at x*; paths are projections. Unstable trajectory is shown through step 20.")

    fig, axes = grid(2, 2, (12, 8))
    for ax, (multiplier, rows) in zip(axes.flat, defaults.values()):
        errors = np.vstack([x_at(row) - p["reference"] for row in rows]) @ p["eigenvectors"]
        for j, eigenvalue in enumerate(p["eigenvalues"]):
            ax.semilogy(column(rows, "iteration"), np.maximum(np.abs(errors[:, j]), PLOT_FLOOR), label=f"lambda={eigenvalue:g}")
        ax.set(title=f"alpha L={multiplier:g}", xlabel="Iteration", ylabel="Absolute eigenvector component")
        ax.grid(alpha=.25)
        ax.legend()
    finish(fig, "13_eigenvector_error_components", "Plot floor = 1e-16. Tiny components near roundoff, especially with a growing unstable mode, include floating-point leakage.")

    fig, axes = grid(2, 3, (15, 8))
    labels = [f"{multiplier:g}/L" for multiplier, _ in defaults.values()]
    axes[0, 0].bar(labels, [rows[-1]["parameter_error"] for _, rows in defaults.values()])
    axes[0, 0].set(yscale="log", title="Default final parameter errors")
    axes[0, 1].bar(labels, [spectrum_summary(p, multiplier)["rho"] for multiplier, _ in defaults.values()])
    axes[0, 1].axhline(1, color="black", ls="--")
    axes[0, 1].set_title("Default spectral radii")
    selected = [row for row in summary["boundary"] if row["step_multiplier"] in [1.99, 2., 2.01]]
    axes[0, 2].bar([f"{row['step_multiplier']:g}/L" for row in selected], [row["parameter_error_ratio_160"] for row in selected])
    axes[0, 2].set_title("Boundary error / initial error")
    labels = [f"kappa={row['kappa']:.0f}" for row in summary["condition"]]
    axes[1, 0].bar(labels, [row["parameter_error_160"] for row in summary["condition"]])
    axes[1, 0].set(yscale="log", title="Condition number: error at step 160")
    axes[1, 1].bar(labels, [row["first_joint_tolerance_step"] for row in summary["condition"]])
    axes[1, 1].set_title("Steps until both errors < 1e-6")
    axes[1, 2].bar([f"sigma={row['noise_std']:g}" for row in noise_rows], [row["estimation_error"] for row in noise_rows])
    axes[1, 2].set_title("Noise: estimation error at x*")
    finish(fig, "14_study_overview")
    return saved


def run(output_dir=None):
    root = Path(output_dir) if output_dir else Path(__file__).resolve().parent.parent / "results"
    default_metrics = main.run(root / "lab02")
    out = root / "studies"
    a, b = main.make_data()
    p = problem(a, b)
    base_noise = b - a @ main.TRUE_COEFFICIENTS
    standardized_noise = base_noise / main.NOISE_STD
    defaults, checkpoints = {}, []
    with (root / "lab02" / "history.csv").open(encoding="utf-8", newline="") as stream:
        original = list(csv.DictReader(stream))
    for method, multiplier in main.STEP_MULTIPLIERS.items():
        rows = trace(p, multiplier)
        defaults[method] = (multiplier, rows)
        records = [row for row in original if row["method"] == method]
        for actual, record in zip(rows, records):
            if not all(np.isclose(actual[key], float(record[key]), rtol=1e-12, atol=1e-14) for key in ["objective", "objective_gap", "parameter_error", "gradient_norm"]):
                raise RuntimeError("Research reproduction differs from the default history.")
        if len(records) != main.ITERATIONS + 1:
            raise RuntimeError("Default history does not contain every required iteration.")
        for record in records:
            if int(record["iteration"]) in [0, 20, 80, 160]:
                checkpoints.append(dict(method=method, **spectrum_summary(p, multiplier),
                                        **{key: int(record[key]) if key == "iteration" else float(record[key]) for key in ["iteration", "objective", "objective_gap", "parameter_error", "gradient_norm"]}))
    save_rows(out / "default", "history", [entry for method, (_, rows) in defaults.items() for entry in tagged(rows, method=method)])
    save_rows(out / "default", "checkpoints", checkpoints)

    boundary, boundary_summary = {}, []
    for multiplier in sorted(set(main.STEP_MULTIPLIERS.values()) | {1.99, 2., 2.01}):
        rows = trace(p, multiplier)
        boundary[multiplier] = rows
        initial, final = rows[0], rows[-1]
        boundary_summary.append(dict(spectrum_summary(p, multiplier),
            largest_direction_factor=1 - multiplier,
            initial_max_eigenvector_component=initial["max_eigenvector_component"],
            final_max_eigenvector_component=final["max_eigenvector_component"],
            observed_max_component_ratio=final["max_eigenvector_component"] / initial["max_eigenvector_component"],
            theoretical_max_component_ratio=(1 - multiplier) ** main.ITERATIONS,
            parameter_error_0=initial["parameter_error"], parameter_error_160=final["parameter_error"],
            parameter_error_ratio_160=final["parameter_error"] / initial["parameter_error"],
            final_objective_gap=final["objective_gap"], final_gradient_norm=final["gradient_norm"],
            actual_iterations=final["iteration"], direction_condition="Oscillation or divergence requires a nonzero initial component in the relevant eigendirection."))
    save_rows(out / "boundary", "history", [entry for multiplier, rows in boundary.items() for entry in tagged(rows, step_multiplier=multiplier)])
    save_rows(out / "boundary", "summary", boundary_summary)

    conditions, condition_summary = {}, []
    for mu in [1., .2, .05]:
        changed_a = a.copy()
        changed_a[:, 0] *= np.sqrt(mu / main.HESSIAN_EIGENVALUES[0])
        changed_b = b.copy() if mu == 1 else changed_a @ main.TRUE_COEFFICIENTS + base_noise
        q = problem(changed_a, changed_b)
        rows = trace(q, 1., EXTRA_BUDGET, True)
        conditions[mu] = rows
        fixed = rows[main.ITERATIONS]
        passed = fixed["parameter_error"] < TOLERANCE and fixed["gradient_norm"] < TOLERANCE
        joint = next((row["iteration"] for row in rows if row["parameter_error"] < TOLERANCE and row["gradient_norm"] < TOLERANCE), None)
        condition_summary.append(dict(spectrum_summary(q, 1.), target_mu=mu,
            eigenvalues=q["eigenvalues"].tolist(), reference_coefficients=q["reference"].tolist(),
            reference_objective=q["f_star"], parameter_error_160=fixed["parameter_error"],
            gradient_norm_160=fixed["gradient_norm"], default_threshold_pass=passed,
            threshold_failure_reason="" if passed else "The smaller minimum eigenvalue slows contraction; 160 steps do not meet both 1e-6 thresholds.",
            first_parameter_tolerance_step=first_step(rows, "parameter_error"),
            first_gradient_tolerance_step=first_step(rows, "gradient_norm"), first_joint_tolerance_step=joint,
            actual_iterations=rows[-1]["iteration"], max_budget=EXTRA_BUDGET,
            final_parameter_error=rows[-1]["parameter_error"], final_gradient_norm=rows[-1]["gradient_norm"]))
        save_rows(out / "condition", f"data_mu_{mu:g}", [dict(**{f"a{j}": float(value) for j, value in enumerate(row)}, b=float(response)) for row, response in zip(changed_a, changed_b)])
        if joint is None:
            raise RuntimeError("The increased budget did not reach both requested thresholds.")
    save_rows(out / "condition", "history", [entry for mu, rows in conditions.items() for entry in tagged(rows, target_mu=mu)])
    save_rows(out / "condition", "summary", condition_summary)

    initial = np.zeros(main.N_FEATURES)
    analytic = main.least_squares_gradient(a, b, initial)
    fd, scan = [], []
    for coordinate in [0, 1]:
        for h in sorted(set(np.logspace(-12, -1, 23).tolist() + [1e-5])):
            offset = np.zeros_like(initial)
            offset[coordinate] = h
            estimate = (objective(a, b, initial + offset) - objective(a, b, initial - offset)) / (2 * h)
            row = dict(coordinate=coordinate, h=h, analytic_gradient=float(analytic[coordinate]),
                       central_difference=estimate, absolute_error=abs(estimate - analytic[coordinate]),
                       relative_error=abs(estimate - analytic[coordinate]) / max(abs(analytic[coordinate]), np.finfo(float).eps))
            scan.append(row)
            if h == 1e-5:
                fd.append(row)
    save_rows(out / "finite_difference", "checks", fd)
    save_rows(out / "finite_difference", "step_scan", scan)

    noises, noise_summary, residual_rows = {}, [], []
    for sigma in [0., .15, .3]:
        changed_b = b.copy() if sigma == main.NOISE_STD else a @ main.TRUE_COEFFICIENTS + sigma * standardized_noise
        q = problem(a, changed_b)
        rows = trace(q, 1.)
        noises[sigma] = (q, rows)
        final = rows[-1]
        fitted_reference, fitted_final = a @ q["reference"], a @ x_at(final)
        noise_summary.append(dict(spectrum_summary(q, 1.), noise_std=sigma,
            reference_objective=q["f_star"], reference_coefficients=q["reference"].tolist(),
            reference_residual_rms=float(np.linalg.norm(fitted_reference - changed_b) / np.sqrt(len(b))),
            estimation_error=float(np.linalg.norm(q["reference"] - main.TRUE_COEFFICIENTS)),
            final_parameter_error=final["parameter_error"], final_true_parameter_error=final["true_parameter_error"],
            final_gradient_norm=final["gradient_norm"], final_objective_gap=final["objective_gap"],
            final_residual_rms=final["residual_rms"], actual_iterations=final["iteration"]))
        for i in range(len(b)):
            residual_rows.append(dict(noise_std=sigma, sample=i, observed=float(changed_b[i]),
                fitted_reference=float(fitted_reference[i]), fitted_final=float(fitted_final[i]),
                residual_reference=float(fitted_reference[i] - changed_b[i]), residual_final=float(fitted_final[i] - changed_b[i]),
                standardized_noise=float(standardized_noise[i])))
        save_rows(out / "noise", f"data_sigma_{sigma:g}", [dict(**{f"a{j}": float(value) for j, value in enumerate(row)}, b=float(response)) for row, response in zip(a, changed_b)])
    save_rows(out / "noise", "history", [entry for sigma, (_, rows) in noises.items() for entry in tagged(rows, noise_std=sigma)])
    save_rows(out / "noise", "summary", noise_summary)
    save_rows(out / "noise", "residuals", residual_rows)

    sweep = []
    for multiplier in np.linspace(0, 2.15, 861):
        factors = 1 - multiplier / p["L"] * p["eigenvalues"]
        sweep.append(dict(alpha_L=float(multiplier), rho=float(np.max(np.abs(factors))),
                          **{f"factor_lambda_{j}": float(value) for j, value in enumerate(factors)}))
    save_rows(out / "spectral", "sweep", sweep)
    summary = dict(experiment="lab02_all_tasks", seed=main.SEED,
        versions=dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__),
        fixed_parameters=dict(samples=main.N_SAMPLES, features=main.N_FEATURES,
            default_eigenvalues=main.HESSIAN_EIGENVALUES.tolist(), true_coefficients=main.TRUE_COEFFICIENTS.tolist(),
            default_noise_std=main.NOISE_STD, common_iterations=main.ITERATIONS, tolerance=TOLERANCE,
            maximum_extended_budget=EXTRA_BUDGET, initial_point=initial.tolist(),
            initial_gradient=analytic.tolist(), first_standard_iterate=x_at(defaults["standard_1_over_L"][1][1]).tolist(),
            finite_difference_coordinates=[0, 1], finite_difference_h=1e-5,
            noise_sample_policy="Reuse main.make_data(); extract and scale the same realized Gaussian noise. No module globals are modified."),
        default=default_metrics, checkpoints=checkpoints, boundary=boundary_summary,
        condition=condition_summary, finite_difference=fd, noise=noise_summary,
        notes=["All stored objective gaps are raw objective differences, including zeros and small negative values.",
               "A 1e-16 floor is applied only inside semilogy plotting, never to stored histories.",
               "quadratic_gap is the independent nonnegative quadratic error energy; it diagnoses cancellation in raw gaps.",
               "The boundary behavior of the maximum-eigenvalue mode depends on its initial projection being nonzero.",
               "Reference residual, optimization error and noise-induced estimation error measure different quantities.",
               "Condition comparisons retain the same orthogonal directions, noise realization, true coefficients and zero initial point."], figures=[])
    figure_dir = out / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    summary["figures"] = figures(figure_dir, p, defaults, checkpoints, boundary, conditions, fd, scan, noises, summary)
    write_json(out / "summary.json", summary)
    write_json(out / "metadata.json", {key: summary[key] for key in ["experiment", "seed", "versions", "fixed_parameters", "notes", "figures"]})
    print(f"Lab 02 complete: 5 tasks, {len(summary['figures'])} study figures, full CSV/JSON histories; all requested thresholds checked.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Results root, containing lab02/ and studies/.")
    run(parser.parse_args().output_dir)
