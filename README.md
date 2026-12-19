# hcoplib

## 概述

hcOpLib 是面向 Mars HTHPCC（hpcc）平台**自研**的推理算子库（非开源上游移植）：为 vLLM、SGLang、LMDeploy 等推理框架提供高性能自定义算子内核与一组共享「default」算子。内核基于 hpcc 运行时与算子库（hcBLAS、hctlass、hccl 等）实现，由 `htcc` 工具链与 `cmake_hpcc` 构建，经多个 pybind11/`TORCH_LIBRARY` 扩展模块暴露给 Python，并已在真实 Mars GPU 上完成编译与功能验证。

> 本仓为 hpcc 平台自研算子库（Apache-2.0，见 [LICENSE](LICENSE)）。
> **Mars 版本**：`hcoplib0.4.17-hpcc3.10.2.6` ——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- vLLM 算子模块（`hcoplib._C` / `hcoplib._moe_C`，经 `torch.ops._C` / `torch.ops._moe_C` 调用）
- SGLang 算子模块（`hcoplib.sgl_kernel`、`sgl_grouped_gemm_cuda`、`sgl_moe_fused_w4a16`、`sgl_grouped_gemm_hctlass_int8`）
- LMDeploy 算子模块（`hcoplib.lmdeploy`）
- default 共享算子（`hcoplib.op`，如 rms_norm）与高层封装（`custom_ops`）、Triton 回退内核、量化/融合辅助
- CV 算子独立构建为 deb 包分发（不属主 wheel）
- 运行期调试插桩（`HCOP_DEBUG_*`，默认全部关闭）；构建期与导入期 HPCC SDK 版本兼容校验

**不支持 / 已知限制**：
- 要求较高版本的 hpcc 平台 PyTorch 与 HPCC SDK（最低版本门槛与校验规则见 AGENTS.md）
- CV 算子不随主 wheel 分发（独立 deb，构建方式见 AGENTS.md）
- 多数内核需真实 Mars GPU 硬件运行（编译本身可在无卡环境完成）
- 多架构全量编译耗时与内存显著高于单架构（可用 `CUCC_TARGETS` 收敛）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.4.17 | 当前主线（0.4.17 版本线）：三框架算子模块 + default 算子，真卡验证通过 |
| `0.4.17` | 0.4.17 | 0.4.17 版本分支 |
| `0.4.16` | 0.4.16 | 历史版本线（详见 tags） |
| `0.4.15` | 0.4.15 | 历史版本线（详见 tags） |

## 编译

前置条件：HPCC SDK（含 `cmake_hpcc` 与 cu-bridge 编译器包装）与 hpcc 平台 PyTorch（版本要求见 AGENTS.md）；任何构建/测试前必须先在仓库根目录 source 环境脚本。

```bash
source env.sh                           # 构建环境（HPCC_PATH、cu-bridge 等）
pip install -e . --no-build-isolation   # 可编辑安装
python -m build --no-isolation          # 打包 wheel（dist/）
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
pytest unit_test/test_rms_norm.py       # 单文件算子单测
pytest unit_test/                       # 全量单测（需 Mars 硬件）
hcoplib_version                         # 构建/运行期版本信息自检
```

测试条件：Mars GPU 真卡（多数内核需真实硬件；编译可在无卡环境完成）；算子单测与各扩展模块加载/运行全部通过；逐项测试数据见 [AGENTS.md](AGENTS.md)。

## 运行

安装后按扩展模块调用（default 算子走 Python 导入，框架算子经 `torch.ops` 注册表）：

```python
import hcoplib
from hcoplib.op import rms_norm        # default 算子
import torch
torch.ops._C.paged_attention_v1        # vLLM 算子（torch.ops 注册；_moe_C / sgl_kernel 等同理）
```

- Demo 案例：`unit_test/` 单测即调用示例（70+ 文件）
- 模型：算子库，服务 vLLM / SGLang / LMDeploy 等推理框架；框架级配对版本见 [AGENTS.md](AGENTS.md)
- 算子性能：`benchmark/` 与 `htbench/` 性能/精度基准（htbench 测试框架；指标含 Acc_Pass / Cos_Dist / GPU Time / Elem/s / 带宽利用率）

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）。本仓为自研算子库，无上游出处。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
