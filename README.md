# hcoplib

## 概述

**hcoplib** 是面向 **Mars HTHPCC（hpcc）平台**自研的推理算子库，为 vLLM、SGLang、LMDeploy
等推理框架提供高性能自定义算子内核。算子基于 hpcc 运行时与算子库（hcBLAS、hctlass、hccl 等）
实现，由 `htcc` 工具链与 `cmake_hpcc` 构建，并已在真实 Mars GPU 上完成编译与功能验证。
本分支为对应版本线存档。

> 本仓为 hpcc 平台自研推理算子库（无上游项目与上游链接；许可 Apache-2.0，见 [LICENSE](LICENSE)）。
> **Mars 版本**：`hcoplib0.4.16-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- vLLM 算子内核：`hcoplib._C` / `hcoplib._moe_C`（经 `torch.ops` 注册，稳定 ABI）
- SGLang 算子内核：`hcoplib.sgl_kernel` / `hcoplib.sgl_grouped_gemm_cuda`
  （注册 `torch.ops.sgl_kernel.*` 命名空间）
- LMDeploy 算子内核：`hcoplib.lmdeploy`
- 公共算子：`hcoplib.op`（Python 直接调用，如 `rms_norm`）
- CV 算子：以 deb 包独立分发（不随主 wheel）
- 算子入参调试：`HCOP_DEBUG_*` 运行期环境变量开关（终端打印 / JSON 落盘，无需重编）
- 版本自检（`hcoplib_version`）与构建期 SDK 兼容性校验

**不支持 / 已知限制**：
- 运行算子与单元测试需真实 Mars GPU 加速卡；无卡环境仅可完成编译与导入检查
- `import hcoplib` 额外依赖 `regex`，环境未自带时需手动安装
- 完整环境变量、构建控制开关与常见问题见 [AGENTS.md](AGENTS.md)（与主分支 AGENTS.md）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.4.17 | 当前版本线；见主分支 README 与 AGENTS.md |
| `0.4.16` | 0.4.16 · SGLang 0.5.22 · vLLM 0.32.0 | 版本线存档：支持对应版本 SGLang / vLLM 算子内核 |

## 编译

前置条件：Mars HTHPCC SDK 与 cu-bridge（CUDA 兼容头文件/库与 `cmake_hpcc` 入口）；
匹配栈的 Python 与 PyTorch。完整依赖清单见主分支的 `AGENTS.md`。

在仓库根目录执行：

```bash
source env.sh                              # 构建环境（HPCC_PATH、cu-bridge 等）
pip install -e . --no-build-isolation      # 可编辑安装
python setup.py build_ext --inplace        # 增量编译（扩展生成于 hcoplib/ 下）
python -m build --no-isolation             # 打包 wheel（dist/）
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
pytest unit_test/                          # 算子单元测试（需真实加速卡）
python -c "import hcoplib, hcoplib.op, hcoplib._C, hcoplib._moe_C, hcoplib.sgl_kernel, hcoplib.sgl_grouped_gemm_cuda, hcoplib.lmdeploy; print('import ok')"
```

测试条件：Mars GPU 真卡（编译可在无卡环境完成；运行算子 / 单元测试需真实设备）；
逐项数据见 [AGENTS.md](AGENTS.md)。

## 运行

```python
import torch
import hcoplib
from hcoplib import op as ops

# 1) 公共算子（hcoplib.op）：Python 直接调用
ops.rms_norm(out, hidden_states, weight, epsilon, None, None, False)

# 2) vLLM / SGLang / LMDeploy 算子：导入对应扩展模块后经 torch.ops 调用
import hcoplib._C  # noqa: F401
import hcoplib._moe_C  # noqa: F401
import hcoplib.sgl_kernel as sgl  # noqa: F401
```

- 更多调用示例：`unit_test/` 与 `benchmark/` 目录
- 算子性能基准：`benchmark/` 目录；压测工具：`htbench/`
- 算子说明书与设计文档：`docs/` 目录

## Release 情况

该版本线未单独打 tag，以源码 / 分支发布；见 [Releases](../../releases) 页。
许可：Apache-2.0，见 [LICENSE](LICENSE)。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
