# Optimization Methods（最优化方法）

本仓库用于整理最优化方法课程的作业与实验，包括算法实现、数学分析、实验结果及相关文档。

## 实验作业

| 编号 | 内容 | 目录 | 状态 |
| --- | --- | --- | --- |
| 01 | 凸集、凸函数与数值反例 | [exp01](exp01/) | 已完成，含参数对照与数值验证 |
| 02 | 最小二乘与梯度下降的步长选择 | [exp02](exp02/) | 已完成五项任务、参数对照、15 张图及数值验证 |

每次实验使用独立目录，按 `exp01`、`exp02`、`exp03` 等编号组织。实验目录中的 `src` 存放源代码，`doc` 存放题目与参考文档，`results` 存放运行结果，`report` 存放实验报告。

## 实验一

实验使用 Python、NumPy 和 matplotlib。本机已在现有 Anaconda `pg` 环境中验证通过，未修改其依赖。进入实验目录后运行：

```bash
cd exp01
conda run -n pg python src/check_progress.py --labs 01
conda run -n pg python -m unittest discover -s tests -v
conda run -n pg python src/run_studies.py
```

在其他机器上，可使用实验目录中的 `environment.yml` 从南京大学镜像创建独立环境：

```bash
conda env create -f environment.yml
conda activate optimization-methods
python src/run_studies.py
```

也可在已激活的 Python 环境中通过 `python -m pip install --index-url https://mirror.nju.edu.cn/pypi/web/simple -r requirements.txt` 安装对应版本依赖。镜像仅在项目配置或当前命令中指定。

`src/lab01_convexity.py` 运行默认实验，支持 `--output-dir` 指定输出位置。`src/run_studies.py` 完成默认实验、样本量对照、内半径对照、Hessian 扩展及保存数据复核；结果写入当前实验的 `results` 目录。

默认设置为随机种子 `20261001`、样本量 `4000`、内半径 `0.6`、容差 `1e-10`。圆盘与凸二次函数的违例数均为 `0`，圆环成员违例数为 `1398`，鞍函数 Jensen 违例数为 `1957`。抽样用于发现反例，全局凸性结论须结合数学证明。

| 结果文件 | 内容 |
| --- | --- |
| `results/data.csv`、`results/metrics.json` | 默认实验原始数值与指标 |
| `results/sample_comparison.csv` | 样本量 100、1000、10000 的对照 |
| `results/radius_comparison.csv` | 内半径 0、0.3、0.6、0.8 的对照 |
| `results/hessian_comparison.csv` | 正定、半正定与不定矩阵的对照 |
| `results/csv_audit.csv` | 默认数据前三组的独立数值复核 |
| `results/*.png` | 默认实验、参数变化、二次曲面与明确反例的 matplotlib 图形 |
| `results/study_summary.json` | 全部对照指标与运行版本 |

实验一的 7 项自动测试均通过。实验报告与课程文档仅在本地保存。

## 实验二

实验实现平均平方残差目标的梯度、梯度 Lipschitz 常数及固定步长更新，使用 `numpy.linalg.lstsq` 作为独立参照。已完成默认复现、四步长对照、稳定边界、条件数对照、中心差分及噪声分析。题目中的 `code/` 路径在本仓库中对应 `src/`。

本机使用现有 Anaconda `pg` 环境完成验证，版本为 Python 3.10.20、NumPy 2.2.6、matplotlib 3.10.8，未更改其依赖。进入实验目录后运行：

```bash
cd exp02
conda run --no-capture-output -n pg python -X utf8 src/check_progress.py --labs 02
conda run --no-capture-output -n pg python -X utf8 -B -m unittest discover -s tests -v
conda run --no-capture-output -n pg python -X utf8 -B src/run_studies.py
```

进度检查现返回 `0`，5 项独立测试全部通过。研究脚本先运行默认实验，再执行全部参数对照；全部 5663 条研究历史已用特征分解闭式迭代独立核对，最大范数相对差约为 `5.99e-14`。上述命令关闭 Conda 的输出捕获并启用 Python UTF-8 模式，避免 Windows 下中文输出的编码错误。

在其他机器上，可从当前实验的 `environment.yml` 使用南京大学镜像创建独立环境：

```bash
conda env create -f environment.yml
conda activate optimization-methods-exp02
python -X utf8 src/check_progress.py --labs 02
```

也可在已有 Python 3.10 或更高版本的环境中运行 `python -m pip install --index-url https://mirror.nju.edu.cn/pypi/web/simple -r requirements.txt`。依赖版本记录在当前实验的 `requirements.txt` 中。

单独复现默认四步长时，在 `exp02` 目录运行：

```bash
conda run --no-capture-output -n pg python -X utf8 src/lab02_least_squares.py
```

默认随机种子为 `20261002`，120 个样本、6 个特征、噪声标准差 `0.15`、零初值和 160 步迭代；对照 `0.1/L`、`1/L`、`1.9/L`、`2.1/L`。实测最优目标为 `0.011345850994527484`，`L=9`、`mu=1`、Hessian 条件数为 `9`。标准步长终点参数误差与梯度范数均约为 `1.30e-8`；过大步长目标差扩大约 `4.09e12` 倍，全部输出保持有限。

| Hessian 条件数 | 谱半径 | 第 160 步参数误差 | 参数与梯度均小于 1e-6 的首次步数 |
| --- | --- | --- | --- |
| 9 | 0.888889 | 1.30086e-8 | 124 |
| 45 | 0.977778 | 0.0542098 | 646 |
| 180 | 0.994444 | 0.800000 | 2600 |

高条件数组保留共同 160 步预算下未达标的结果，再增加预算记录首次达标步数。边界对照新增 `1.99/L`、`2/L`、`2.01/L`，同时保存最大特征方向的带符号投影；边界等幅振荡或发散取决于初始误差在相应方向上是否非零。

| 结果目录或文件 | 内容 |
| --- | --- |
| `results/lab02/` | 默认原始数据、四法完整历史、指标及课程默认图 |
| `results/studies/default/` | 带参数坐标的完整历史，第 0、20、80、160 步对照 |
| `results/studies/boundary/` | 七种步长的误差、实际更新与特征方向投影 |
| `results/studies/condition/` | 三组条件数的输入数据、完整历史与阈值检查 |
| `results/studies/finite_difference/` | 坐标 0、1 在 h=1e-5 的差分核对及步长敏感性扫描 |
| `results/studies/noise/` | 噪声标准差 0、0.15、0.3 的数据、残差及两类参数误差 |
| `results/studies/spectral/` | 归一化步长与所有特征方向乘子的连续扫描 |
| `results/studies/figures/` | 14 张 Matplotlib 图，含收敛、边界、谱、条件数、差分、噪声、拟合、等高线和总览 |
| `results/studies/summary.json`、`metadata.json` | 真实指标汇总、参数、随机种子及运行版本 |

研究表格与历史同时保存 CSV 和 JSON，原始目标差不截断；半对数绘图仅对显示使用 `1e-16` 下限。最优目标、优化参数误差和含噪估计误差分别记录，避免把数值收敛等同于恢复真实系数。研究脚本的 `--output-dir` 指定结果根目录，并在其下分别建立 `lab02/` 和 `studies/`。

## 许可证

本仓库的原创内容采用 [MIT 许可证](LICENSE)。
