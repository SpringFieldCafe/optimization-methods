# Optimization Methods（最优化方法）

本仓库用于整理最优化方法课程的作业与实验，包括算法实现、数学分析、实验结果及相关文档。

## 实验作业

| 编号 | 内容 | 目录 | 状态 |
| --- | --- | --- | --- |
| 01 | 凸集、凸函数与数值反例 | [exp01](exp01/) | 已完成，含参数对照与数值验证 |
| 02 | 最小二乘与梯度下降的步长选择 | [exp02](exp02/) | 已完成五项任务、参数对照、15 张图及数值验证 |
| 03 | 线性规划资源配置、对偶与影子价格 | [exp03](exp03/) | 已完成五项任务与 8 张图 |
| 04 | 单纯形约束二次规划与投影梯度法 | [exp04](exp04/) | 已完成五项任务与 9 张图 |
| 05 | 正则逻辑回归与阻尼牛顿法 | [exp05](exp05/) | 已完成五项任务、23 项数值检查与 10 张图 |
| 06 | Lasso、软阈值与近端加速方法（ISTA、FISTA） | [exp06](exp06/) | 已完成 6 项任务、数值核验与 6 张图 |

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

## 实验三

实验三使用 Python 3.10+、NumPy、SciPy 的 HiGHS 求解器和 Matplotlib，依赖见 `exp03/requirements.txt`。本机在 `pg` 环境用 Python 3.10.20 运行。实验使用固定的资源表、利润向量和容量增量，无随机输入。题目中的 `code/` 对应本仓库的 `src/`。

```bash
cd exp03
conda run --no-capture-output -n pg python -X utf8 -B src/check_progress.py --labs 03
conda run --no-capture-output -n pg python -X utf8 -B src/run_studies.py
```

`src/run_studies.py` 先运行课程默认程序，再做全部对照和绘图，可用 `--output-dir` 指定结果根目录。单独运行 `src/lab03_linear_programming.py` 可生成 `results/lab03/` 下的四个课程默认输出。

### 模型与默认解

| 每单位产量对应的数值 | 产品 1 | 产品 2 | 可用容量 |
| --- | --- | --- | --- |
| 单位利润 | 3 | 2 | |
| 资源 1 用量 | 1 | 1 | 4 |
| 资源 2 用量 | 2 | 1 | 5 |

产量 $x_1,x_2$ 为非负连续变量。原始问题最大化 $p^\top x$，约束为 $Ax\le b$ 和 $x\ge0$。对偶问题最小化 $b^\top y$，约束为 $A^\top y\ge p$ 和 $y\ge0$。HiGHS 最小化 $-p^\top x$，程序将容量边际值取负得到利润影子价格。

两个容量边界与坐标轴给出四个可行顶点 $(0,0)$、$(2.5,0)$、$(1,3)$、$(0,4)$，对应利润为 0、7.5、9、8。默认唯一最优产量为 $(1,3)$，两项资源剩余量均为 0。对偶解 $y=(1,1)$ 给出上界 $4+5=9$，与实际利润相等。弱对偶将最优利润夹在可行原始解与可行对偶解的目标值之间，因此这里取得了最优值。默认原始可行性、对偶可行性、站点条件、互补松弛和对偶间隙的检查值均为 0。

### 容量扰动与利润结构

两项资源分别增加 0.001、0.1、0.5 时，两条资源约束仍同时取等且两个产品产量仍为正。原影子价格 1 给出的利润增量等于容量增量，六组预测的最大实测绝对误差为 $1.22\times10^{-15}$。在这一区间，最小化目标是最优利润的相反数，故容量增加一单位对应的最小化边际值为 −1。

保持两条资源约束取等可分别求得产量方向 $(-1,2)$ 和 $(1,-1)$，直到其中一个产量达到 0。对非负增量 $\delta$，分别令 $t_1=\min(\delta,1)$、$t_2=\min(\delta,3)$。只增加资源 1 时，最优产量为 $(1-t_1,3+2t_1)$，利润增加 $t_1$。只增加资源 2 时，最优产量为 $(1+t_2,3-t_2)$，利润增加 $t_2$。

| 增容对象 | 转折点 | 转折后的约束与影子价格 | $\delta=2$ 的利润增量 |
| --- | --- | --- | --- |
| 资源 1 | $\delta=1$，$x_1=0$ | 产量固定为 $(0,5)$，资源 2 限制产量，$y=(0,2)$ | 按原价格预测 2，重求解得 1 |
| 资源 2 | $\delta=3$，$x_2=0$ | 产量固定为 $(4,0)$，资源 1 限制产量，$y=(3,0)$ | 按原价格预测 2，重求解得 2 |

转折后的对偶解分别给出利润上界 10 和 12，与相应可行产量的利润相等。大幅增容应按新容量求解，因为转折处生效的约束改变，所增加资源的边际利润从 1 变为 0。离散对照使用讲义要求的八个增量，另以 0.05 为网格步长重求解，共核对 164 个容量点。

改用 $p=(2,2)$ 后，目标变为 $2(x_1+x_2)$，资源 1 的容量边界上从 $(0,4)$ 到 $(1,3)$ 的整条可行边都达到利润 8。HiGHS 本次选出 $(0,4)$，可行对偶解 $y=(2,0)$ 给出的上界也为 8。互补松弛使影子价格为正的资源必须用尽。在最优边的另一个端点 $(1,3)$，两条约束都取等，第二项资源的影子价格仍为 0。

### 实测数据和图

| 结果 | 内容 |
| --- | --- |
| [默认结果](exp03/results/lab03/) | 课程程序生成的顶点表、扰动表、指标与双面板图 |
| [顶点利润](exp03/results/studies/vertex_profits.csv) | 逐顶点比较原利润和修改后的利润 |
| [小扰动](exp03/results/studies/small_perturbations.csv) | 6 组影子价格预测与重求解误差 |
| [指定增量](exp03/results/studies/capacity_cases.csv) · [完整扫描](exp03/results/studies/capacity_sweep.csv) | 实测产量、利润、影子价格、余量、活跃的非负约束和解析对照 |
| [汇总](exp03/results/studies/summary.json) · [数值检查](exp03/results/studies/self_checks.csv) | 版本、参数、两处分段模型、最优边和 25 项数值检查 |
| [补充图片](exp03/results/studies/figures/) | 可行域、最优性、小扰动、分段利润、产量轨迹、影子价格与最优边 |

## 实验四

实验四实现欧氏单纯形投影、凸二次目标梯度和投影梯度更新。本机在现有 `pg` 环境运行，使用 Python 3.10.20、NumPy 2.2.6、SciPy 1.15.2 和 Matplotlib 3.10.8。

```bash
cd exp04
conda run --no-capture-output -n pg python -X utf8 -B src/check_progress.py --labs 04
conda run --no-capture-output -n pg python -X utf8 -B src/run_studies.py
```

`src/lab04_projected_gradient.py` 可单独运行讲义基准。`src/run_studies.py` 复现基准和全部对照，支持 `--output-dir` 指定结果根目录。各组对照分别保存指标和完整迭代历史。

输入由固定随机种子 `202604` 生成，共 8 个合成资产，初始权重均为 1/8。协方差最小特征值为 `0.0100047025`，正对角项使其严格正定。在正风险系数下，Hessian 严格正定，非空紧致单纯形上的最优权重唯一。

手算向量 `(0.2, -0.4, 1.3)` 的欧氏投影为 `(0, 0, 1)`，平方距离为 `0.29`。截断归一化得到 `(2/15, 0, 13/15)`，平方距离为 `317/900`。两者都满足预算与非负约束。

基准 γ = 3 在第 90 次迭代满足 `1e-9` 映射范数容差，最终目标值为 `-0.12830941784546`。预算误差为 `0`，映射范数为 `8.73e-10`，KKT 残差为 `7.27e-10`。相对 SLSQP 的目标绝对差为 `2.98e-14`，权重二范数差为 `6.9e-07`。第 3、5 个资产权重为零，对应的下界乘子为正。

| γ | 合成收益 | 方差 | 正权重数 | 迭代数 |
| --- | --- | --- | --- | --- |
| 0.5 | 0.14638430 | 0.01818920 | 3 | 47 |
| 3 | 0.13861087 | 0.00686763 | 6 | 90 |
| 12 | 0.12860080 | 0.00344505 | 7 | 164 |

所有对照共享同一协方差、合成收益向量和均匀初值。权重按资产 1 至 8 排列，方差为 $w^\top\Sigma w$。在三组 γ 中，风险惩罚增大时，实测方差和收益下降，正权重数由 3 增至 7。

| 步长 | 实际 α | 迭代数 | 终止映射范数 | 终止目标值 |
| --- | --- | --- | --- | --- |
| 0.2/L | 0.50184043 | 482 | 9.82e-10 | -0.128309417845 |
| 1/L | 2.50920216 | 90 | 8.73e-10 | -0.128309417845 |

两种步长达到相同容差时，保守步长多用 392 次迭代。同一模型下两组最终目标绝对差为 `2.78e-17`。

逐次轨迹包含初值与终止点，共 574 条记录，按 `w > 1e-06` 统计正权重。资产 3、5 在 `1/L` 下分别于第 1、2 步归零，在 `0.2/L` 下分别于第 4、10 步归零。随后正权重集合保持稳定，其余权重继续调整，直到达到投影梯度映射的停止容差。

| 保存结果 | 内容 |
| --- | --- |
| [基准结果](exp04/results/lab04/) | 默认三联图、协方差、权重、迭代历史与最优性指标 |
| [投影](exp04/results/studies/projection.csv) · [特征值](exp04/results/studies/spectrum.csv) · [KKT](exp04/results/studies/kkt_by_asset.csv) | 两种投影结果、协方差与 Hessian 特征值及逐资产乘子 |
| [风险对照](exp04/results/studies/risk_comparison.csv) · [步长对照](exp04/results/studies/step_comparison.csv) | 各组实际步长、终止指标、权重、收益与方差 |
| [逐次权重](exp04/results/studies/step_weight_history.csv) · [轨迹图](exp04/results/studies/figures/step_weight_trajectories.png) | 两种步长下每一步的 8 个权重、正权重数和资产集合 |
| [汇总](exp04/results/studies/summary.json) · [数值检查](exp04/results/studies/self_checks.csv) · [补充图](exp04/results/studies/figures/) | 运行环境、参数、全部数值检查和可视化 |

## 实验五

使用随机种子 `202605` 生成 350 条样本与 6 个特征。模型对截距和 6 个特征系数同等施加 L2 正则。在同一数据、零初值、$\lambda=0.08$ 及梯度范数容差 $10^{-8}$ 下比较梯度下降与阻尼牛顿法。讲义中的 `code/` 对应仓库的 `src/`。

本机沿用 `pg` 环境，使用 Python 3.10.20、NumPy 2.2.6、SciPy 1.15.2、Matplotlib 3.10.8 和 Seaborn 0.13.2。图表由 Matplotlib 导出，采用 Seaborn 配色与样式。进入 `exp05` 后运行以下命令。满足 `requirements.txt` 的 Python 3.10+ 环境也可直接执行对应的 `python` 命令。

```bash
cd exp05
conda run --no-capture-output -n pg python -X utf8 -B src/check_progress.py --labs 05
conda run --no-capture-output -n pg python -X utf8 -B src/run_studies.py
```

`src/lab05_logistic_newton.py` 单独运行讲义基准。`src/run_studies.py` 同时生成基准和补充对照，支持 `--output-dir` 指定结果根目录。

### 模型与对照结果

设 $p=\sigma(Z\theta)$、$D=\operatorname{diag}(p_i(1-p_i))$。平均损失加 $\lambda\|\theta\|_2^2/2$ 后，梯度为 $Z^\top(p-y)/m+\lambda\theta$，Hessian 为 $Z^\top D Z/m+\lambda I$。权重满足 $0\le p_i(1-p_i)\le 1/4$，因此强凸下界为 $\lambda$，全局梯度 Lipschitz 上界为 $\|Z\|_2^2/(4m)+\lambda$。基准上界为 $6.54424428$，解处最小 Hessian 特征值为 $0.08717324$。

以 $10^{-6}$ 做中心差分，梯度与 Hessian 的最大绝对误差分别为 $1.69\times10^{-10}$ 和 $8.82\times10^{-10}$。在 $s=-1000$ 和 $s=1000$ 时，稳定 softplus 的输出分别为 0、1000，稳定 sigmoid 的输出分别为 0、1。直接计算 $\exp(1000)$ 时发生上溢。

| 方法与初值 | 迭代数 | 终止梯度范数 | 回溯总数 |
| --- | ---: | ---: | ---: |
| 阻尼牛顿法，零初值 | 4 | $6.37\times10^{-10}$ | 0 |
| 梯度下降，零初值 | 1012 | $9.91\times10^{-9}$ | 0 |
| 阻尼牛顿法，初始参数全为 5 | 11 | $2.13\times10^{-12}$ | 5 |

零初值的两种方法最终目标均约为 $0.574969886142$，目标差为 $4.44\times10^{-16}$，参数二范数差为 $1.14\times10^{-7}$。远初值的前两次牛顿更新分别接受 $\alpha=0.5$、$0.25$，最终达到同一目标值。逐步记录保存了每次接受步长、回溯数和实际目标变化。

| 正则化 $\lambda$ | 参数二范数 | 训练准确率 | 牛顿迭代数 |
| ---: | ---: | ---: | ---: |
| 0.02 | 0.951996 | 70.29% | 5 |
| 0.08 | 0.669025 | 69.43% | 4 |
| 0.30 | 0.395689 | 67.71% | 4 |

### 保存结果

| 结果 | 内容 |
| --- | --- |
| [基准结果](exp05/results/lab05/) | 样本、迭代记录、指标和课程三联图 |
| [导数](exp05/results/studies/derivatives.csv) · [差分步长](exp05/results/studies/difference_steps.csv) · [曲率](exp05/results/studies/hessian_spectra.csv) · [稳定计算](exp05/results/studies/stable_evaluation.csv) | 导数、谱界和极端分数的实测检查 |
| [参数轨迹](exp05/results/studies/parameter_history.csv) · [线搜索](exp05/results/studies/line_search.csv) · [正则化对照](exp05/results/studies/regularization.csv) · [训练预测](exp05/results/studies/training_predictions.csv) | 参数、Armijo 步长、正则化指标和逐样本预测 |
| [运行汇总](exp05/results/studies/summary.json) · [数值检查](exp05/results/studies/self_checks.csv) · [补充图](exp05/results/studies/figures/) | 运行参数、23 项检查和 9 张补充图 |

## 实验六

在同一组 120 个合成样本、40 个相关特征上比较 ISTA 与 FISTA。随机种子为 `202606`，真实系数中有 6 个非零项。两种方法均从零向量出发，步长为 $1/L$，其中 $L=\|A\|_2^2/120$。程序用变量分裂二次规划求参照解，并用近端梯度映射和逐坐标 KKT 条件核验结果。

### 运行方法

使用 Python 3.10 或更高版本，依赖范围见 [requirements.txt](exp06/requirements.txt)。在仓库根目录运行以下命令。

```bash
cd exp06
python -m pip install --index-url https://mirror.nju.edu.cn/pypi/web/simple -r requirements.txt
python -X utf8 -B src/check_progress.py --labs 06
python -X utf8 -B src/lab06_lasso_proximal.py
```

已有依赖时可跳过安装。`check_progress.py` 只检查语法和填空进度。`lab06_lasso_proximal.py` 生成数据、运行基准与全部对照，并调用 `plot_studies.py` 绘图。默认输出目录为 `results/lab06/`，可用 `--output-dir` 指定其他位置。

已保存结果使用 Python 3.10.20、NumPy 2.2.6、SciPy 1.15.2、Matplotlib 3.10.8 和 Seaborn 0.13.2。

### 基准与参数对照

正则参数为 0.08、映射范数容差为 $10^{-8}$ 时，两种方法均恢复了全部 6 个非零位置，终点目标值均为 0.589265748763，与 SLSQP 参照解的目标值相差约 $2.89\times10^{-15}$。非零判定阈值为 $10^{-6}$，目标上升次数只统计增量超过 $10^{-13}$ 的迭代。

| 方法 | 迭代数 | 终点映射范数 | KKT 残差 | 目标上升次数 |
| --- | ---: | ---: | ---: | ---: |
| ISTA | 212 | 9.82e-9 | 5.79e-9 | 0 |
| FISTA | 190 | 7.67e-9 | 4.44e-9 | 49 |

FISTA 的正则参数从 0.02 增至 0.08 和 0.25 时，非零系数数目分别为 8、6、6，训练均方根误差分别为 0.0951、0.2349、0.6966。固定正则参数为 0.08，将映射容差从 $10^{-4}$ 收紧到 $10^{-8}$，迭代数从 85 增至 190。零解阈值为 1.627210705，取其两倍时两种算法均在第 0 轮通过停止检查。

### 保存结果

| 保存结果 | 内容 |
| --- | --- |
| [基准三联图](exp06/results/lab06/figure.png) · [基准指标](exp06/results/lab06/metrics.json) | 目标差、近端梯度映射、系数恢复与 KKT 核验 |
| [原始迭代记录](exp06/results/lab06/history.csv) · [合成数据](exp06/results/lab06/data.csv) · [系数](exp06/results/lab06/coefficients.csv) | 两法逐轮的目标和映射范数、原始样本、真实及估计系数 |
| [正则化对照](exp06/results/lab06/regularization/) · [容差对照](exp06/results/lab06/tolerance/) · [零解核验](exp06/results/lab06/zero_threshold/) | 分组保存各参数的迭代记录、系数和指标 |
| [补充图](exp06/results/lab06/figures/) | 软阈值、FISTA 目标变化、正则化、容差与零解阈值 |

## 许可证

本仓库的原创内容采用 [MIT 许可证](LICENSE)。
