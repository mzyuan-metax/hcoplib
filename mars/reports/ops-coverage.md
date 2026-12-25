# 算子覆盖清单（ops-coverage）— hcoplib

> 五类覆盖之**算子/内核**类（编译算子底座：vLLM / SGLang / LMDeploy / default 四族）。
> 状态四态：支持 ✅ / 不支持 ❌（原因具体）/ 初判不支持 ⏳（不计分母）/ 转支持 ⬆️。

## 分母口径（头部声明）

分母 = 一键 runner 门禁实证面：四扩展模块命名空间在位（hcoplib.op / ._C /
._moe_C / .sgl_kernel + grouped_gemm 系）+ default 族 rms_norm 真卡执行实证
（in-place 7 参签名，输出有限性 + 非退化）。数值对拍 = 上游 unit_test/ pytest 套件
（需源码树在机；真机仅装 wheel）→ 列 ⏳ 不计分母。CV op（deb 形态）与 lmdeploy 族
同 ⏳。

## 覆盖率结论（2026-12-25 真机 runner 复跑，omni030-venv 0.4.17+d534fe3）

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 2 | — |
| 不支持 ❌ | 0 | — |
| 初判不支持 ⏳ | 3 | — |
| **覆盖率 = 2/(2+0)** | — | **100%**（实证面；⏳ 不计分母） |

## 支持（✅，2 项，runner 实证）

| 项 | 验证结果 |
|---|---|
| 四族扩展命名空间在位 | import hcoplib + torch.ops.sgl_kernel / _C / _moe_C / op 在位（env 步） |
| default 族 rms_norm 真卡执行 | in-place 7 参签名调用 rc=0 + 输出有限 + 非退化（opgate 步） |

## 初判不支持（⏳，待深挖，不计分母）

| 项 | 初判依据 | 调研方向 |
|---|---|---|
| 数值对拍（全 op 族） | 上游 unit_test/ 70+ 文件需源码树在机 | 源码树入机后 pytest 子集门禁 |
| CV op 族 | deb 独立形态（非 wheel） | deb 安装后 C++ kernel 测试 |
| lmdeploy 族 | 未门禁实证 | 同上 pytest 子集 |

## 不支持（❌，0 项）/ 转支持（⬆️）

无。
