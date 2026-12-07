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
