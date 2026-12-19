# AGENTS.md — hcoplib

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：hcOpLib——面向 **Mars HTHPCC（hpcc）平台**自研的推理算子库（非开源上游移植）：为 vLLM、SGLang、LMDeploy 等推理框架提供优化算子内核与一组共享「default」算子；内核经 HPCC SDK（`cmake_hpcc`）编译、面向 Mars htcore GPU，通过多个 `pybind11`/`TORCH_LIBRARY` 扩展模块暴露给 Python。
- **Mars 版本**：`hcoplib0.4.17-hpcc3.10.2.6`（本仓发布版本标识；历史 wheel 采用内嵌版本格式 `0.4.17+gd534fe3.hpcc3.10.2.6.torch2.13`，只存量保留、不回填）。
- **版本线**：`0.4.17`（main）；自 0.4.9 起要求 PyTorch ≥ 2.10。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 htcore（默认编译目标 `htcore1000/1008/1500/1600`，可用 `CUCC_TARGETS` 收敛）。
- **分支**：`main`（0.4.17，对应 vLLM 0.33.0 / SGLang 0.5.22）+ 版本分支（`0.4.16`、`0.4.15` 等；版本分支与框架版本的对应关系见各 tag 的 Release 说明）。
- 多数内核需真实 Mars GPU 硬件运行；构建期与导入期均强制最低 HPCC SDK 兼容版本（`setup.py` 的 `MIN_COMPATIBILITY_HPCC_VERSION`，当前 **3.8.2**）。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- 本仓为自研算子库，无上游命名迁移；转换 CLI 与规则表见本地技能 `mars-hpcc-convert`（scan / apply / verify）。
- 离线真机构建与验证流程见 `mars-hpcc-offline-build`。

## 3. 目录结构

- `op/` — 算子源码：公共算子及 `vllm/`、`sglang/`、`lmdeploy/`、`cv/` 子目录（每个框架子目录编译为独立扩展模块）
- `kernel/`、`include/`、`common/` — 内核实现头文件与公共头/工具实现（含入参调试宏；仅存放 **default** 算子的头文件，各框架头文件在各自子目录内）
- `hcoplib/` — Python 包与扩展构建产物（`__init__.py` 导入期版本校验、`version` 构建期生成、`custom_ops.py` 高层封装、Triton 回退内核、量化/融合辅助）
- `unit_test/` — pytest 单测（70+ 文件，需 Mars 硬件）
- `benchmark/`、`htbench/` — 算子性能/精度基准（htbench 测试框架；`benchmark/build_env_local.sh` 自动安装 hcoplib 与 htbench）
- `cmake/`、`CMakeLists.txt`、`setup.py`、`pyproject.toml` — 构建系统（`setup.py` 为入口，`cmake_hpcc` 编译，never plain `cmake`）
- `env.sh` / `env_local.sh` — 构建环境脚本
- `docs/` — 中文架构文档（`code_structure.md`、`build_summary.md`、`op_kernel_classification.md` 及逐算子分析）与算子说明书
- `Skills/` — htbench 算子测试与 CUDA 内核优化参考资料

## 4. 构建指南

### 4.1 前置（SDK / torch / 工具链）

- HPCC SDK ≥ 3.8.2（默认 `/opt/hpcc`，版本见 `/opt/hpcc/Version.txt`）；最低兼容版本由 `setup.py` 的 `MIN_COMPATIBILITY_HPCC_VERSION` 决定（当前 `3.8.2`）。
- Python 3.10~3.12 + hpcc 平台 PyTorch ≥ 2.10.0（安装环境与编译环境一致）。
- 构建依赖：CMake ≥ 3.26.1、Ninja ≥ 1.11.1.4、支持 C++17 的 gcc/g++；cu-bridge（`env.sh` 经 `CUDA_PATH` 引用）；`pybind11>=2.13.1`、`setuptools>=69.5.1,<80.0.0`、`setuptools-scm>=8.0`、`wheel>=0.45.1`（与 `requirements/build.txt`、`pyproject.toml` 一致）。
- 运行依赖：`pyyaml`、`pydantic>=2.10`、`triton>=2.0.0`、`regex`（`hcoplib/__init__.py` 导入，未列依赖时需手动安装）。
- 离线真卡机（Mars X201）；编译可在无卡环境完成，运行算子/单测需真实设备。

### 4.2 环境脚本（任何构建/测试前必须 source）

`cmake_hpcc`、HPCC 工具链与 `HPCC_PATH` 必须在 PATH 上——在**仓库根目录**先 source：

```bash
source env.sh        # CI/在线构建（ENABLE_BUILD_GPTQ_MARLIN_OP=1）
source env_local.sh  # 本地容器构建（ENABLE_BUILD_GPTQ_MARLIN_OP=0）
```

两脚本均设置 `HPCC_PATH`（默认 `/opt/hpcc`）、`CUDA_PATH`（`~/cu-bridge/CUDA_DIR`）、`CUCC_PATH`（`$HPCC_PATH/tools/cu-bridge`）、`CUCC_CMAKE_ENTRY=2`，并追加 `PATH`/`LD_LIBRARY_PATH`（cu-bridge tools、htgpu_llvm、hpcc lib/ompi/ucx）；唯一差异是 `ENABLE_BUILD_GPTQ_MARLIN_OP`。

### 4.3 构建步骤（source env 后在仓库根目录执行）

```bash
pip install -e . --no-build-isolation        # 可编辑安装（无增量编译；-v/-vv/-vvv 详细输出）
python setup.py develop                      # 可编辑安装 + 增量编译
python setup.py build_ext --inplace          # 仅扩展构建（就地）
python -m build --no-isolation               # wheel 打包 → dist/hcoplib-*.whl
```

- `pip install -e . -v` 经管道捕获 stdout，`setup.py` 的 print 只在构建成功/失败后出现；需实时进度用 `python setup.py develop`。
- `WCUDA_DEBUG=1` 在编译期间打印 WCUDA 细节。
- `sccache`/`ccache` 与 `ninja` 存在时自动检测启用。

### 4.4 构建控制环境变量

`BUILD_*_SUBMODULE` 默认全部 `ON`，设 `OFF` 跳过对应子模块内核：

- `BUILD_VLLM_SUBMODULE` — vLLM 算子（`hcoplib._C`、`hcoplib._moe_C`）
- `BUILD_SGLANG_SUBMODULE` — SGLang 算子（`hcoplib.sgl_kernel`、`sgl_grouped_gemm_cuda`、`sgl_moe_fused_w4a16`、`sgl_grouped_gemm_hctlass_int8`）
- `BUILD_LMDEPLOY_SUBMODULE` — LMDeploy 算子（`hcoplib.lmdeploy`）
- `BUILD_DEFAULT_OP_SUBMODULE` — default 算子（`hcoplib.op`）。**必须保持 ON**——其他模块复用这些内核，且 `import hcoplib` 无条件导入 `hcoplib.op`。

其他：

- `ENABLE_BUILD_CUTLASS_OP`（默认 `1`）— 编译 CUTLASS OP API 内核（同时门控 SGLang MoE/cutlass 与 vLLM 量化路径）
- `ENABLE_BUILD_GPTQ_MARLIN_OP` — 由 `env.sh`/`env_local.sh` 设置
- `CUCC_TARGETS="htcore1000, htcore1500"` — 多平台编译收敛（默认对 `htcore1000/1008/1500/1600` 生成代码）
- `MAX_JOBS`、`NVCC_THREADS`（默认 8）— 并行编译任务数
- `FETCHCONTENT_BASE_DIR` — cutlass/依赖下载目录（默认仓库根 `.deps`）

### 4.5 内存/资源提示

`htcc` 单进程默认 8 线程；内存有限时降 `MAX_JOBS`/`NVCC_THREADS` 或 `taskset` 限核。编译时间与内存随目标架构数近似线性增长。

### 4.6 测试与版本校验

```bash
pytest unit_test/test_rms_norm.py     # 单个测试文件
pytest unit_test/ -k "test_name"      # 按名字模式
hcoplib_version                       # 打印构建/运行期 HPCC 版本信息（pyproject.toml entry point）
```

- 测试直接从编译扩展导入（如 `from hcoplib.op import rms_norm`、`torch.ops._C.paged_attention_v1`）；`hcoplib._C`/`_moe_C` 导入失败通常是构建时对应 `BUILD_*_SUBMODULE` 为 OFF。
- `pyproject.toml` 默认 `addopts = "-m 'not full'"` 跳过扩展用例（`-m full` 开启）。
- **CV 算子**独立构建为 deb（不属主 wheel）：`op/cv/` 下 `cmake_hpcc -S . -B build -DCMAKE_BUILD_TYPE=Release` → `cmake_hpcc --build build -j$(nproc)` → `cd build && cpack -G DEB` → `sudo dpkg -i hcoplib_cv-*.deb`（安装到 `/opt/hpcc-ai/hcoplib`）。
- C++ 内核测试（`unit_test/cpp/`，需已安装 hcoplib_cv deb）：`mkdir build && cd build && cmake_hpcc .. && make_hpcc`。
- 导入期校验：`hcoplib/__init__.py` 在导入时对运行 HPCC SDK 做三项检查——构建 vs 运行版本兼容（release 主次版本必须一致；master/日期构建需 30 天内）与最低兼容下限（`Min_Compatibility_Hpcc_Version`，构建期写入 `hcoplib/version`）；不匹配即 `sys.exit(1)`。

### 4.7 运行期调试环境变量（默认全部关闭）

调试插桩分两层独立开关，须 `HCOP_DEBUG_FILTER`（第 2 层：算子过滤，未设 = 什么都不触发）**与**至少一个输出开关（第 1 层，`=1`/`ON`/`on`）同时设置才会生效：

- `HCOP_DEBUG_FILTER=op_name` / `op1,op2`（逗号分隔，自动去空格）/ `all` — 对 C++ 函数名子串匹配
- `HCOP_DEBUG_TRACE=1` — 打印 shape/dtype 到 stderr
- `HCOP_DEBUG_PARAMS_DUMP=1` — 参数 JSON 落盘
- `HCOP_TENSOR_DUMP_SAMPLE_SIZE=20` — 每 tensor 采样前 N+后 N 个元素（默认 20，共 40）；`HCOP_TENSOR_DUMP_FULL=1` 全量 dump

## 5. 已知问题与规避（实机编译总结）

1. **`cmake_hpcc: No such file or directory` / `FileNotFoundError: 'cmake_hpcc'`** → 未 `source env.sh`；另 venv `bin` 须在 `PATH`（`cmake_mock` 找 cmake）。
2. **构建报 `ERROR: HPCC minimum compatibility version mismatch, aborting`** → 运行 HPCC SDK 低于最低兼容版本（当前口径 **3.8.2**，以 `setup.py` 的 `MIN_COMPATIBILITY_HPCC_VERSION` 实际值为准；仅按 major.minor.patch 比较，build/后缀组件（`.38.dsv4`、`.custom`）忽略，master/日期版本（YYYYMMDD）跳过检查）。检查 `/opt/hpcc/Version.txt`。注：旧 CLAUDE.md 曾写 3.7.0，已过时。
3. **setuptools ≥ 80 与部分推理栈冲突** → 降级 79.0.1（构建约束 `setuptools<80`）。
4. **编译 `STD_CUDA_CHECK` 报 `use of undeclared identifier 'torch_c10_cuda_check_msg'`** → torch stable-ABI 的 `STD_CUDA_CHECK` 宏在 PyTorch 2.10 需 `USE_CUDA` 门控 shim 声明：个别编译单元（如 `op/vllm/moe/fused_globalize_align_block_size.cu`、`op/vllm/quantization/hadamard_transform_cuda.cu`）需补 `-DUSE_CUDA`（`CMakeLists.txt` 追加 `add_compile_definitions(USE_CUDA)`）。
5. **`ImportError: undefined symbol: ... c10_cuda_check_implementation`** → 要求 PyTorch ≥ 2.10 且安装环境与编译环境一致。
6. **`cmake: error while loading shared libraries: libssl.so.1.1`** → cmake 与系统 OpenSSL 不匹配，`pip install cmake==3.26.3`。
7. **`python -m build` 报 `No module named build.__main__`** → 环境中 `build` 非 PyPA 官方包，`pip install --force-reinstall build`。
8. **构建后无 `version` 文件 / `hcoplib_version` 不可用** → 构建环境缺 git（`setup.py` 对 branch/commit 回退 `"unknown"` 但仍写版本文件）。
9. **`import hcoplib` 报 `No module named 'regex'`** → `pip install regex`。
10. **导入时提示 `flash_attn` 未安装** → 仅告警，不影响导入与算子使用。
11. **导入期版本校验失败 `sys.exit(1)`** → 见 §4.6 三项检查；调试期可改 `hcoplib/version` 的 `Min_Compatibility_Hpcc_Version` 字段或 `/opt/hpcc/Version.txt` 绕过，但两者均不保证正确生效。
12. **关闭 `BUILD_DEFAULT_OP_SUBMODULE`** → 破坏 `import hcoplib`（default 算子是其他模块的硬依赖）。

## 6. 验证状态（真卡已完成）

- ✅ 单测 **14/14 全 PASS**（`unit_test/`，含 vllm 栈装毕后复跑的 `test_vllm_gptq_gemm` 5 passed）。
- ✅ `op/_C/_moe_C/sgl_kernel/lmdeploy` 全模块 Mars X201 真卡加载 OK。
- ✅ 导入级自检（无卡环境可做）：

  ```bash
  python -c "import hcoplib, hcoplib.op, hcoplib._C, hcoplib._moe_C, hcoplib.sgl_kernel, hcoplib.sgl_grouped_gemm_cuda, hcoplib.lmdeploy; print('import ok')"
  hcoplib_version
  ```

- ✅ 算子单测（需真实加速卡）：`pytest unit_test/test_rms_norm.py`；性能基准见 `benchmark/`，压测工具见 `htbench/`。

## 7. 已知限制 / 边界

- CV（计算机视觉）算子独立于主 wheel，以 deb 包分发（安装到 `/opt/hpcc-ai/hcoplib`，构建方式见 §4.6）。
- 最低兼容 HPCC SDK 3.8.2（`setup.py` 的 `MIN_COMPATIBILITY_HPCC_VERSION`）；PyTorch ≥ 2.10 且安装/编译环境需一致。
- 四架构全量编译耗时与内存显著高于单架构（资源受限用 `CUCC_TARGETS` 收敛）。
- 多数内核需真实 Mars GPU 硬件运行（编译本身可在无卡环境完成）。

## 8. 相关技能

- `mars-hpcc-convert` / `mars-hpcc-offline-build` / `mars-hpcc-github` / `mars-hpcc-dev-libraries`（仅名字，技能不随仓推送）