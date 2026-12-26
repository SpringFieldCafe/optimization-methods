# 最优化方法

本仓库收录 6 个已完成的 Python 实验。

| 实验目录 | 实验内容 |
| --- | --- |
| [exp01](exp01/) | 判断集合与函数的凸性，构造非凸反例 |
| [exp02](exp02/) | 用梯度下降求解最小二乘问题，比较步长对收敛的影响 |
| [exp03](exp03/) | 用线性规划分配资源，通过对偶问题解释影子价格 |
| [exp04](exp04/) | 用投影梯度法求解单纯形约束下的二次规划 |
| [exp05](exp05/) | 求解 L2 正则化逻辑回归，比较梯度下降与阻尼牛顿法 |
| [exp06](exp06/) | 用 ISTA 和 FISTA 求解 Lasso，分析软阈值与稀疏性 |

## 目录与运行

每个实验有独立目录，`src/` 存放代码，`results/` 保存数据和图表，实验一、二另有 `tests/` 存放测试。

进入对应实验目录，按 `requirements.txt` 安装依赖。实验一至三也可用 `environment.yml` 创建 Conda 环境。

实验一至五运行 `python src/run_studies.py`，实验六运行 `python src/lab06_lasso_proximal.py`。
