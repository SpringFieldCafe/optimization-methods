"""最小二乘梯度下降的独立数值验证，不生成实验输出文件。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import lab02_least_squares as lab


class LeastSquaresTests(unittest.TestCase):
    def test_gradient_matches_finite_differences_for_seven_samples(self):
        rng = np.random.default_rng(314159)
        a = rng.normal(size=(7, 4))
        b = rng.normal(size=7)
        x = rng.normal(size=4)

        def objective(point):
            residual = a @ point - b
            return float(residual @ residual / (2 * len(b)))

        epsilon = 1e-6
        numerical_gradient = np.empty_like(x)
        for index in range(len(x)):
            displacement = np.zeros_like(x)
            displacement[index] = epsilon
            numerical_gradient[index] = (
                objective(x + displacement) - objective(x - displacement)
            ) / (2 * epsilon)

        actual = lab.least_squares_gradient(a, b, x)
        self.assertEqual(actual.shape, x.shape)
        self.assertTrue(np.issubdtype(actual.dtype, np.floating))
        np.testing.assert_allclose(actual, numerical_gradient, rtol=2e-7, atol=1e-8)

    def test_lipschitz_constant_uses_a_nondefault_rotated_spectrum(self):
        basis, _ = np.linalg.qr(np.array([
            [1.0, 2.0, -1.0],
            [2.0, -1.0, 3.0],
            [1.0, 1.0, 2.0],
        ]))
        hessian = basis @ np.diag([0.3, 2.4, 13.7]) @ basis.T

        actual = lab.gradient_lipschitz_constant(hessian)
        self.assertIsInstance(actual, float)
        self.assertAlmostEqual(actual, 13.7, places=12)

    def test_gradient_step_returns_a_new_array_without_mutating_inputs(self):
        x = np.array([1.0, -2.0, 4.0])
        gradient = np.array([2.0, 0.0, 4.0])
        original_x = x.copy()
        original_gradient = gradient.copy()

        updated = lab.gradient_step(x, gradient, 0.25)

        np.testing.assert_array_equal(updated, [0.5, -2.0, 3.0])
        np.testing.assert_array_equal(x, original_x)
        np.testing.assert_array_equal(gradient, original_gradient)
        self.assertFalse(np.shares_memory(updated, x))
        self.assertFalse(np.shares_memory(updated, gradient))

    def test_descent_reaches_a_known_overdetermined_least_squares_solution(self):
        a = np.array([
            [1.0, 0.0],
            [0.0, 2.0],
            [1.0, 0.0],
            [0.0, 2.0],
            [0.0, 0.0],
        ])
        expected = np.array([1.5, -0.75])
        orthogonal_noise = np.array([0.2, -0.1, -0.2, 0.1, 0.5])
        b = a @ expected + orthogonal_noise
        x = np.array([-2.0, 1.0])
        lipschitz = lab.gradient_lipschitz_constant(a.T @ a / len(b))
        losses = []

        for _ in range(80):
            residual = a @ x - b
            losses.append(float(residual @ residual / (2 * len(b))))
            gradient = lab.least_squares_gradient(a, b, x)
            x = lab.gradient_step(x, gradient, 1 / lipschitz)

        np.testing.assert_allclose(x, expected, rtol=0, atol=1e-9)
        self.assertLess(np.linalg.norm(lab.least_squares_gradient(a, b, x)), 1e-9)
        self.assertTrue(np.all(np.diff(losses) <= 1e-14))
        residual = a @ x - b
        self.assertAlmostEqual(float(residual @ residual / (2 * len(b))), 0.035, places=14)

    def test_default_step_comparison_against_an_independent_lstsq_solution(self):
        a, b = lab.make_data()
        reference, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
        self.assertEqual(rank, a.shape[1])
        lipschitz = lab.gradient_lipschitz_constant(a.T @ a / len(b))
        reference_residual = a @ reference - b
        reference_objective = float(reference_residual @ reference_residual / (2 * len(b)))
        initial_gap = float(b @ b / (2 * len(b))) - reference_objective

        for name, multiplier in lab.STEP_MULTIPLIERS.items():
            with self.subTest(step=name):
                x = np.zeros(a.shape[1])
                for _ in range(lab.ITERATIONS):
                    gradient = lab.least_squares_gradient(a, b, x)
                    x = lab.gradient_step(x, gradient, multiplier / lipschitz)
                residual = a @ x - b
                gap = float(residual @ residual / (2 * len(b))) - reference_objective
                error = float(np.linalg.norm(x - reference))

                self.assertTrue(np.all(np.isfinite(x)))
                if multiplier in (1.0, 1.9):
                    np.testing.assert_allclose(x, reference, rtol=0, atol=1e-6)
                    self.assertLess(np.linalg.norm(lab.least_squares_gradient(a, b, x)), 1e-6)
                elif multiplier < 1.0:
                    self.assertGreater(error, 1e-2)
                    self.assertGreater(gap, 0)
                    self.assertLess(gap, initial_gap)
                else:
                    self.assertGreater(gap / initial_gap, 1e6)
                    self.assertGreater(error, 1e6)


if __name__ == "__main__":
    unittest.main()
