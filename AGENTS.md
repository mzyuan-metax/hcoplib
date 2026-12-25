# AGENTS.md — hcoplib

> 面向 AI agent 与开发者：本仓库是什么、构建/验证口径、已知限制。内容零厂商源栈
> 标识，统一 hpcc / mars / ht 口径。

## 1. 仓库概述

- **项目**：hcoplib = HTHPCC（hpcc）平台推理算子库，服务 vLLM / SGLang / LMDeploy
  与 default 四族扩展模块（`hcoplib.op` / `._C` / `._moe_C` / `.sgl_kernel` +
  grouped_gemm 系 / `.lmdeploy`）。
- **构建**：`cmake_hpcc`（htcc 工具链）；`BUILD_*_SUBMODULE` 控制四族子模块；
  `MIN_COMPATIBILITY_HPCC_VERSION` 构建/运行双端版本门控（import 期 check_env）。
- **分支**：main（0.4.17 线）+ 0.4.15 / 0.4.16 版本线。

## 2. 验证状态

- 真卡（omni030-venv，0.4.17+d534fe3）：import + 四族命名空间在位 + default 族
  rms_norm in-place 7 参签名执行实证（2026-12-25 runner）。
- 一键 runner：`bash mars/tests/run_all.sh`（flock + GPU1 + env/opgate 两步；
  `HCOPLIB_PYTHON` 注入 venv）。终验 ALL PASS。
- 数值对拍 = 上游 unit_test/ pytest 套件（源码树在机前提）→ 四态 ⏳ 不计分母。

## 3. 功能测试闭环记录（2026-12-25，§5A）

| 日期 | 场景 | 结论 | 说明与处理 |
|---|---|---|---|
| 2026-12-25 | 一键 runner 入库 + 真机终验 | **ALL PASS** | env（import + 命名空间）+ opgate（rms_norm 执行面）；**venv 代际入档**：hcoplib 安装于 omni/sglang 系 venv（fa-venv 无）；**skip 不污染 RC_ALL 口径入档**（runner 缺陷修复） |
| 2026-12-25 | 四态清单新增 | 在位 | `mars/reports/ops-coverage.md`（实证面 2/2=100%；数值对拍/CV/lmdeploy ⏳）；README 中英双版 + 红线修复（SDK 版本号表行改约束口径） |

## 3A. 目标架构清单（README 泛称口径的技术细节承载）

- `--offload-arch` 四架构：htcore1000 / htcore1008 / htcore1500 / htcore1600；
  验证副本收敛为单架构以缩短耗时（仓库默认配置未修改）。
- `CUCC_TARGETS` 示例口径：mars 目标架构列表（构建期多平台编译）。

## 4. 已知限制 / 边界

- 数值对拍需源码树在机（wheel-only 真机环境仅执行面门禁）。
- CV op 为 deb 独立形态；lmdeploy 族未门禁实证。
- 构建版本门控：运行 SDK 低于 Min_Compatibility 时 import 期 sys.exit(1)。
