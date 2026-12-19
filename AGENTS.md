# AGENTS.md — hcoplib（0.4.15 版本线存档）

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：hcoplib——面向 Mars HTHPCC（hpcc）平台**自研**的推理算子库（无上游项目与上游
- **Mars 版本**：`hcoplib0.4.15-hpcc3.10.2.6`。
  链接），为 vLLM、SGLang、LMDeploy 等推理框架提供高性能自定义算子内核；本分支为
  **0.4.15 版本线存档**（对应 SGLang / vLLM 算子内核基线见 README 分支表）。
- **目标栈**：Mars HTHPCC（hpcc），Mars GPU；`htcc` 工具链 + `cmake_hpcc` 构建。
- **分支**：`main`（基线，当前版本线）+ `0.4.15`（本分支，版本线存档）。

## 2. 说明

- 完整构建环境、依赖、实机注意事项、验证数据与常见问题：见 **主分支** 的 `AGENTS.md`
  ——本存档分支不单独维护这些内容。
- 迁移 / 构建 / 验证工作流固化在本地技能（`mars-hpcc-convert`、`mars-hpcc-offline-build`
  等 `mars-hpcc-*` 系列；技能不随仓推送），本文件不赘列规则明细。
