# 验证记录

- Python：3.13.2；NumPy：2.2.6；SciPy：1.15.3；scikit-learn：1.6.1；joblib：1.5.1。
- 环境管理：uv 0.13.13；`.python-version` 固定 Python 3.13.2。
- 当前完整依赖见 `uv.lock`，包含测试工具及传递依赖。
- 2026-12-06：使用 `uv sync --locked` 新建 `.venv`，保留原测试环境全部9项依赖版本。
- `uv run --locked --offline python -m pytest -q`：**3 passed in 58.31s**。
- `uv lock --check --offline` 通过；`uv pip check` 通过；`uv run --locked --offline python surrogate.py --help` 正常。
- 检查范围：非法标签/重复坐标拦截；GPR输出单位和标准差；GPR/MLP训练、交叉验证、保存与加载；
  分组训练/测试隔离；输入标准化仅使用开发集；CSV与20×2数组接口预测一致；错误点数拦截。
- 测试用数据为人工数学响应，专门检查程序链路；不是物理仿真数据，也不证明真实代理模型准确率。
- 目前没有收到100个真实形状及对应响应，因此没有训练或交付可用于实际研究的物理模型权重。

重现测试：

```bash
uv sync --locked
uv run --locked python -m pytest -q
```
