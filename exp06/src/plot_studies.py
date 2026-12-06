"""将实验六的基准曲线和参数对照保存为可嵌入报告的图。"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import seaborn as sns

BLUE = "#0F4D92"
RED = "#B64342"
GRAY = "#666666"
FLOOR = 1e-16
