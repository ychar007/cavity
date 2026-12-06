# 20点空腔形状代理模型

输入：固定编号的20个二维点，共40个坐标。输出：`mean_depth`、`max_depth`。
提供 **GPR/Kriging** 与 **小型全连接神经网络 MLP** 两条训练、验证、预测流程。
每个输出独立选模型；不包含几何生成、遗传算法或仿真求解。

## 项目结构

日常修改代码看 `src/cavity/`，填写数据看 `data/`，训练结果写到 `runs/`。

```text
cavity/
├── src/cavity/              # 项目业务代码
│   ├── cli.py               # 命令行入口：template / train / predict
│   ├── data.py              # CSV格式、数据校验、模板生成
│   ├── training.py          # 分组划分、交叉验证、选参、训练和保存
│   ├── prediction.py        # 模型加载、批量预测、坐标数组接口
│   ├── metrics.py           # 误差指标和物理顺序检查
│   ├── models/
│   │   ├── gpr.py           # GPR核函数和候选参数
│   │   ├── mlp.py           # MLP网络结构和候选参数
│   │   └── __init__.py      # 统一模型接口、标准化和单响应拟合
│   ├── __init__.py          # 模型文件格式版本
│   └── __main__.py          # python -m cavity 入口
├── tests/                   # 自动化测试
├── data/
│   └── train_template.csv   # 输入数据表头模板
├── docs/
│   └── validation.md        # 验证记录
├── runs/                    # 训练后生成：模型、报告、预测结果，不提交Git
├── README.md                # 项目说明和使用入口
├── pyproject.toml           # 项目信息、依赖和命令入口
└── uv.lock                  # 完整依赖版本锁定
```

`.venv/` 是 uv 创建的本地运行环境；`.git/` 是 Git 历史记录，均不属于业务源码。
`.python-version` 指定 Python 版本；`.gitignore` 和 `.gitattributes` 管理 Git 忽略规则及文本换行。
`runs/` 在训练时自动创建。GPR 与 MLP 分别定义在 `models/` 下，共用训练和预测流程。

## 安装与运行

使用 uv 管理 Python、项目环境和依赖。支持 Python 3.11–3.13，
`.python-version` 固定使用已验证的 Python 3.13.2。
先按 https://docs.astral.sh/uv/getting-started/installation/ 安装 uv，然后在本目录执行：

```bash
uv sync --locked
uv run --locked cavity template --out data/train.csv
```

uv 会创建项目内的 `.venv`，无需手动激活环境；缺少指定 Python 时会自动下载。
`pyproject.toml` 声明运行依赖和开发依赖，`uv.lock` 锁定包含传递依赖的具体版本，
二者与 `.python-version` 一起纳入版本控制。默认安装开发依赖（pytest）；
仅训练和预测时可用 `uv sync --locked --no-dev`，运行时也加 `--no-dev`。
`data/train_template.csv` 已附带表头，可以直接复制后填写。

新增运行依赖用 `uv add 包名`，新增开发依赖用 `uv add --dev 包名`，同时保存配置和锁文件。

填写真实仿真结果后运行：

```bash
uv run --locked cavity train --data data/train.csv --out runs/first
uv run --locked cavity predict --model runs/first/gpr.joblib --data data/new_shapes.csv --out runs/gpr_predictions.csv
uv run --locked cavity predict --model runs/first/mlp.joblib --data data/new_shapes.csv --out runs/mlp_predictions.csv
```

原来的 `python surrogate.py ...` 入口已迁移为 `uv run --locked cavity ...`；也可使用 `uv run --locked python -m cavity ...`。

可只训练一种：`--methods gpr` 或 `--methods mlp`。
运行目录非空时拒绝覆盖；预测文件已存在时拒绝覆盖。

也可以直接传入20×2坐标数组，无需生成预测CSV：

```python
from cavity.prediction import predict_points

# points是你实际生成并校验后的20×2数组，也支持批量M×20×2。
records = predict_points("runs/first/gpr.joblib", points)
print(records[0]["mean_depth"], records[0]["max_depth"])
```

需要反复预测时，先调用 `load_bundle` 缓存模型，再用 `prediction_rows(bundle, X, ids)`；
其中X是M×40数组，ids是长度M的编号列表，避免每次重新从磁盘加载。

## CSV格式

```text
shape_id,group_id,x1,y1,x2,y2,...,x20,y20,mean_depth,max_depth
```

- `...` 仅为说明，真实CSV必须包含全部40列；用 `template` 生成正确表头。
- 一行一个独立形状。`shape_id` 唯一、非空；深度满足 `max_depth >= mean_depth >= 0`。
- 坐标、深度单位各自统一。所有数值必须有限；不静默填补缺失值。
- `group_id` 可省略，此时每个形状独立分组。模板保留此列：无关联时填与 `shape_id` 相同的值。
- 同一母形状的紧密相关变体若应整组验证，请用相同 `group_id`，避免它们进入不同折。
- 精确重复坐标（四舍五入至12位小数）会被拒绝；等价的循环编号、反向编号和近重复需要自行整理。
- 预测CSV只需要40个坐标列，`shape_id` 可选。额外元数据列允许存在但不参与训练。
- 固定材料、冲击条件、板厚、周期等；若这些变化，当前40维模型不能表达，需扩展输入。

## 几何编码注意事项

1. 点必须始终是相同种类：不要混合B样条控制点、实际边界点和网格节点。
2. 固定曲线次数、节点、闭合规则、点顺序与起点约定。相同坐标应对应相同实际几何。
3. 不自动旋转、平移、对称化或尺度归一化：这些变换可能改变物理响应。
4. 本项目只验证数值格式，不检查自交、壁厚、封闭性或30%空腔率。训练和预测前应使用同一几何模块检查。
5. 若面积修复改变了坐标，CSV必须记录修复后的实际坐标。不能用修复前坐标配修复后的响应。
6. 空腔比例应由实际轮廓计算，不是B样条控制多边形面积。
7. 输出的平均值、最大值应基于一致的位置采样和权重定义；样本最大值不是连续位置上的严格最大值。
8. 保留逐位置原始结果。贯穿后的截断深度、求解失败不能当正常连续标签混入。

## 训练与验证设计

- 默认按组留出20%测试集；100个各自独立的形状得到80/20划分。分组时按组数划分，行数未必恰好80/20。
- 剩余开发集做5折分组交叉验证。所有候选方法使用相同开发集、测试集和折。
- 每折分别拟合输入和单个输出的标准化，防止数据泄漏。
- 每个响应按开发集上的折外预测RMSE选择配置，随后只用完整开发集重训。
- **保存的模型没有使用测试集训练**，可复现报告中的测试性能。
- 调参后选中配置的交叉验证分数略乐观；独立测试集用于最终审查。不要看完测试结果不断调参。
- 比较多个方法的测试结果后若继续迭代，新的最终性能主张应使用新的独立验证形状或嵌套验证。
- 100个形状只是起步，不代表40维输入已经充分覆盖；没有固定的“样本数/维数”阈值能保证准确。

### GPR

使用 `StandardScaler + ConstantKernel * Matern + WhiteKernel`，比较Matérn平滑度1.5和2.5。
长度尺度为各输入共享的各向同性参数，避免第一轮就在小样本上拟合40个独立长度尺度。
`alpha=1e-8` 用于数值稳定，WhiteKernel学习残差/噪声项。核参数仍由训练数据优化。

预测给出 `*_gpr_std`，已还原到深度单位；由于包含WhiteKernel，它是模型假设下包含噪声项的预测标准差。
它不是经过校准的真实误差保证，也不是着弹位置引起的响应离散程度。

### 神经网络

采用每个输出一个MLP，比较单隐藏层8/16个神经元及少量L2强度；tanh激活，L-BFGS训练。
每种配置固定3个随机种子，交叉验证和最终预测都取3个网络的平均。
没有在小样本内额外切出早停集；通过小网络、L2和外层验证控制过拟合。

`*_seed_spread` 是3个初始化模型预测的样本标准差，**不是置信区间**，也不完整覆盖模型不确定性。
收敛警告会保存到报告，不应忽略。达到迭代上限不等同于模型已经训练充分。

## 输出文件

- `gpr.joblib`、`mlp.joblib`：开发集训练的模型及输入/输出缩放器。
- `report.json`：数据哈希、环境版本、开发/测试ID、所有候选配置、分折分数、警告与最终测试分数。
- `test_predictions.csv`：独立测试集真实值与两种方法的预测，便于绘制散点和残差图。

每个响应分别报告MAE、RMSE、R²、最大低估量和平均有符号偏差。深度量纲保持原单位；常量真实标签的R²记为null。
同时记录不满足 `max >= mean >= 0` 的预测数量；预测不静默截断或修正，以免掩盖误差。

预测输出的 `outside_training_coordinate_bounds` 只是逐坐标范围检查。False不代表处于已充分采样的形状区域，
True表示至少一维超出了训练坐标范围。两个独立响应模型也不保证物理顺序关系。

**仅加载自己生成或可信来源的joblib模型；反序列化不可信模型可能执行代码。** 预测时要求相同scikit-learn版本。
每次训练应随模型归档当时的 `pyproject.toml`、`uv.lock` 和 `.python-version`，以便恢复对应环境。

## 检验代码

```bash
uv sync --locked
uv run --locked python -m pytest -q
```

测试使用人工数学响应检查数据校验、训练/预测与模型保存链路，不代表真实侵彻预测准确率。
本项目不提供伪造的物理训练数据；模板只有表头，必须填入真实数据。
当前测试结果见 [验证记录](docs/validation.md)；当前依赖锁定见 `uv.lock`。

## 如何决定是否继续增加形状

先比较两个响应各自的验证误差、低估情况与稳定性。增加开发样本并保持独立测试形状不变，观察误差趋势。
若训练误差低而验证误差大，考虑增加覆盖不足区域的独立形状或减小模型复杂度；若两者都高，检查编码与模型偏差。
增加边界离散点不增加形状自由度，也不增加独立样本。增加控制点会改变输入维数，需要重新整理数据并重训。
候选优化结果必须经真实仿真复核，不能直接把代理模型的极小预测当成真实最优值。

参考：
- https://scikit-learn.org/stable/common_pitfalls.html
- https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.GaussianProcessRegressor.html
- https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html
