# 验证记录

- Python：3.13.2；NumPy：2.2.6；SciPy：1.15.3；scikit-learn：1.6.1；joblib：1.5.1。
- 环境管理：uv 0.13.13；根目录的 `.python-version` 固定 Python 3.13.2。
- 当前完整依赖见 `uv.lock`，包含测试工具及传递依赖。
- 2026-12-06：使用 `uv sync --locked` 新建 `.venv`，保留原测试环境全部9项依赖版本。
- 2026-12-06：业务代码整理到 `src/cavity/`，GPR与MLP分别放在 `models/gpr.py` 和 `models/mlp.py`，命令入口改为 `cavity`。
- `uv run --locked --offline python -m pytest -q`：**4 passed in 3.87s**。
- `uv lock --check --offline` 通过；`uv pip check` 通过；`uv run --locked --offline cavity --help` 正常。
- 检查范围：非法标签/重复坐标拦截；GPR输出单位和标准差；GPR/MLP训练、交叉验证、保存与加载；
  分组训练/测试隔离；输入标准化仅使用开发集；CSV与20×2数组接口预测一致；错误点数拦截；
  新命令生成模板及拒绝覆盖已有文件；在项目目录外通过 `python -m cavity` 完成训练和预测。
- 测试用数据为人工数学响应，专门检查程序链路；不是物理仿真数据，也不证明真实代理模型准确率。
- 目前没有收到100个真实形状及对应响应，因此没有训练或交付可用于实际研究的物理模型权重。

重现测试：

```bash
uv sync --locked
uv run --locked python -m pytest -q
```
