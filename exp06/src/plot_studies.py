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


def save(fig, path):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D6DCE3", linewidth=0.65, alpha=0.65)
    sns.despine(fig=fig)
    fig.tight_layout(pad=1.25)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
