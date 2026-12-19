# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

hcOpLib is a custom CUDA operator library for Mars GPU (HPCC architecture) LLM inference. It provides optimized kernels for three inference frameworks — vLLM, SGLang, LMDeploy — plus a set of shared "default" operators. Kernels compile via the HPCC SDK (`cmake_hpcc`) targeting Mars htcore GPUs, and are exposed to Python through several `pybind11`/`TORCH_LIBRARY` extension modules.

Most kernels require real Mars GPU hardware to run. The build enforces a minimum HPCC SDK compatibility version (currently `3.7.0`, defined in `setup.py` as `MIN_COMPATIBILITY_HPCC_VERSION`) at both build time and runtime.

## Build & Install

Always source the environment first — `cmake_hpcc`, the HPCC toolchain, and `HPCC_PATH` must be on PATH:

```bash
cd /home/mars/hcoplib/gerrit/hcoplib
source env.sh        # CI/online build (ENABLE_BUILD_GPTQ_MARLIN_OP=1)
source env_local.sh  # local container build (ENABLE_BUILD_GPTQ_MARLIN_OP=0)
```

Both `env.sh` and `env_local.sh` set `HPCC_PATH` (default `/opt/hpcc`), `CUDA_PATH` (`~/cu-bridge/CUDA_DIR`), and `CUCC_PATH`. The only difference is `ENABLE_BUILD_GPTQ_MARLIN_OP`.

Build commands (run from the repo root after sourcing env):

```bash
# Editable install, no incremental compilation; -v/-vv/-vvv for verbose
pip install -e . --no-build-isolation

# Editable install WITH incremental compilation support
python setup.py develop
# Or extension-only build (in-place)
python setup.py build_ext --inplace

# Wheel packaging -> dist/hcoplib-{ver}+hpcc{hpcc_ver}.torch{torch_ver}-{pytag}-{abi}-{platform}.whl
python -m build --no-isolation
```

Note: `pip install -e . -v` captures stdout via a pipe, so `setup.py`'s `print` output only appears after the build fully succeeds or fails. Use `python setup.py develop` if you need live build progress.

`WCUDA_DEBUG=1` prints WCUDA details during compilation.

### Build-control environment variables

All default to `ON`. Set to `OFF` to skip a submodule's kernels:

- `BUILD_VLLM_SUBMODULE` — vLLM ops (`hcoplib._C`, `hcoplib._moe_C`)
- `BUILD_SGLANG_SUBMODULE` — SGLang ops (`hcoplib.sgl_kernel`, `sgl_grouped_gemm_cuda`, `sgl_moe_fused_w4a16`, `sgl_grouped_gemm_hctlass_int8`)
- `BUILD_LMDEPLOY_SUBMODULE` — LMDeploy ops (`hcoplib.lmdeploy`)
- `BUILD_DEFAULT_OP_SUBMODULE` — default ops (`hcoplib.op`). **Must stay ON** — other modules reuse these kernels and `import hcoplib` imports `hcoplib.op` unconditionally.

Additional flags:

- `ENABLE_BUILD_CUTLASS_OP` (default `1`) — compile CUTLASS OP API kernels
- `ENABLE_BUILD_GPTQ_MARLIN_OP` — set by `env.sh`/`env_local.sh`
- `CUCC_TARGETS="htcore1000, htcore1089, htcore1500, htcore1501"` — multi-platform compilation
- `MAX_JOBS` — override parallel compile job count
- `FETCHCONTENT_BASE_DIR` — override cutlass/dependency download dir (default `ROOT/.deps`)

`sccache`/`ccache` and `ninja` are auto-detected and used when available.

## Testing

Python unit tests live in `unit_test/` (70+ files, pytest-based, require Mars hardware):

```bash
cd /home/mars/hcoplib/gerrit/hcoplib
pytest unit_test/test_rms_norm.py          # single test file
pytest unit_test/ -k "test_name"           # by name pattern
```

Tests import directly from compiled extensions, e.g. `from hcoplib.op import rms_norm` or `torch.ops._C.paged_attention_v1`. A failed import of `hcoplib._C`/`hcoplib._moe_C` usually means the corresponding `BUILD_*_SUBMODULE` was off at build time.

### CV op kernels (separate deb package)

CV ops build independently as a deb (not part of the main wheel):

```bash
cd op/cv
cmake_hpcc -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake_hpcc --build build -j$(nproc)
cd build && cpack -G DEB                    # -> hcoplib_cv-*.deb
sudo dpkg -i hcoplib_cv-0.2.0-Linux.deb    # installs to /opt/hpcc-ai/hcoplib
```

### C++ kernel tests (require installed hcoplib_cv deb)

```bash
cd unit_test/cpp
mkdir build && cd build
cmake_hpcc .. && make_hpcc
```

## Version & runtime checks

```bash
hcoplib_version          # print build/runtime HPCC version info (entry point in pyproject.toml)
```

At import time `hcoplib/__init__.py` runs three checks against the running HPCC SDK: build-vs-runtime version compatibility (release major.minor must match; master/date builds must be within 30 days), and the minimum-compatibility floor (`Min_Compatibility_Hpcc_Version` written into `hcoplib/version` at build time). A mismatch calls `sys.exit(1)`. To bypass while debugging, edit `hcoplib/version`'s `Min_Compatibility_Hpcc_Version` field or `/opt/hpcc/Version.txt` — neither is guaranteed to work correctly.

## Debugging operator inputs

Debug instrumentation has two independent layers, all **off by default**:

- **Layer 1 — output format** (independent, `=1`/`ON`/`on` to enable): `HCOP_DEBUG_TRACE` (print shape/dtype to stderr) and `HCOP_DEBUG_PARAMS_DUMP` (write parameter JSON to disk).
- **Layer 2 — operator filter** (off by default; unset = nothing fires): `HCOP_DEBUG_FILTER` (substring match on C++ function name).

```bash
export HCOP_DEBUG_FILTER=op_name            # only this op (substring match on C++ function name)
export HCOP_DEBUG_FILTER=op1,op2            # several ops (comma-separated; surrounding spaces are trimmed)
export HCOP_DEBUG_FILTER=all                # every instrumented op
export HCOP_DEBUG_TRACE=1                   # enable stderr trace
export HCOP_DEBUG_PARAMS_DUMP=1             # enable JSON dump
```

Every switch defaults to off, so you need `HCOP_DEBUG_FILTER` **and** at least one output switch (`=1`) for anything to fire:

```bash
export HCOP_DEBUG_FILTER=all                # layer 2: which ops
export HCOP_DEBUG_TRACE=1                   # layer 1: trace and/or dump
export HCOP_DEBUG_PARAMS_DUMP=1
export HCOP_TENSOR_DUMP_SAMPLE_SIZE=20      # sample first N + last N elements per tensor (default 20, so 40 total)
export HCOP_TENSOR_DUMP_FULL=1              # dump entire tensor contents instead of sampling
```

## Architecture

### Source layout (`op/` is the core)

Operators are organized by target framework. Each framework subdir builds into its own extension module with its own pybind/TORCH_LIBRARY bindings:

| Dir | Extension module | Binding entry | Framework |
|-----|------------------|---------------|-----------|
| `op/*.cu` + `op/pybind.cpp` | `hcoplib.op` | `pybind.cpp` (`PYBIND11_MODULE`) | shared/default ops |
| `op/vllm/torch_bindings.cpp` | `hcoplib._C` | `TORCH_LIBRARY` | vLLM |
| `op/vllm/moe/torch_bindings.cpp` | `hcoplib._moe_C` | `TORCH_LIBRARY` | vLLM MoE |
| `op/sglang/csrc/common_extension.cc` etc. | `hcoplib.sgl_kernel` (+ grouped_gemm, moe_fused_w4a16, grouped_gemm_hctlass_int8) | `TORCH_LIBRARY_FRAGMENT` | SGLang |
| `op/lmdeploy/ops/pybind.cpp` | `hcoplib.lmdeploy` | pybind | LMDeploy |
| `op/cv/` | `libhcoplib_cv.so` (deb, not wheel) | — | CV/vision |

`include/` and `kernel/` hold headers for the **default** ops only; vLLM/SGLang/LMDeploy keep their headers inside their own subdirs (`op/vllm/`, `op/sglang/include/`, `op/lmdeploy/ops/`).

### Build system

`setup.py` is the entry point. It defines `CMakeExtension` subclasses (one per extension module) and a `cmake_build_ext` command that:

1. Reads HPCC version from `$HPCC_PATH/Version.txt`, enforces `MIN_COMPATIBILITY_HPCC_VERSION` (release builds compared by major.minor.patch; master/date builds skip the check).
2. Runs `cmake_hpcc` configure once per extension, passing `HPCC_VERSION_*`, `USE_HPCC=ON`, `EXT_SUFFIX`, and the build-type options above.
3. Builds all configured targets, then `cmake --install` copies the `.so` files into the `hcoplib/` package dir.

Extension ordering in `setup.py` matters: extensions needing `EXT_SUFFIX` (lmdeploy, op, sgl_*) are registered before the `abi3` ones (`_moe_C`, `_C`), and `hcoplib.op` is forced first because `configure()` runs once per `CMakeLists.txt`.

`CMakeLists.txt` orchestrates the actual compilation: it conditionally `add_subdirectory`s each framework block based on `BUILD_*_SUBMODULE`, fetches cutlass via `FetchContent` (into `.deps`), and sets per-target `--offload-arch=htcore1000/htcore1500/htcore1600` compile flags. SGLang MoE/cutlass and vLLM quantization paths are gated by `GLOBAL_ENABLE_BUILD_CUTLASS_OP`.

### Python package (`hcoplib/`)

- `__init__.py` — version parsing + HPCC compatibility checks (runs at import)
- `version` — generated at build time by `setup.py:write_git_info_file` with `Hcoplib_Version`, `Build_Hpcc_Version`, `Min_Compatibility_Hpcc_Version`, `GIT_BRANCH`, `GIT_COMMIT`, framework op versions
- `custom_ops.py` — high-level Python wrappers over `hcoplib.op` kernels
- `triton_fused_moe.py`, `triton_dsv4.py`, `triton_utils/` — Triton fallback/alternative kernels
- `quant_utils.py`, `marlin_*.py`, `fused_*.py` — quantization and fusion helpers

### Calling kernels

Default ops: `from hcoplib.op import rms_norm` / `ops.rms_norm(...)`.

vLLM ops: `torch.ops._C.paged_attention_v1(...)` and `torch.ops._moe_C.<op>`.

SGLang ops: `import hcoplib.sgl_kernel` then `torch.ops.sgl_kernel.<op>` (plus `sgl_grouped_gemm_cuda`, `sgl_moe_fused_w4a16`).

### Benchmarking (`benchmark/`, `htbench/`)

`benchmark/` runs the htbench harness for op performance/accuracy testing. `benchmark/build_env_local.sh` auto-installs both `hcoplib` and `htbench` (use `build_env_local.sh` locally; `build_env.sh` is for Jenkins CI). Output metrics include `Acc_Pass`, `Cos_Dist`, `GPU Time`, `Noise`, `Elem/s`, `GlobalMem BW`, `BWUtil`. See `benchmark/How_To_Add_Op_Benchtest.md` and `benchmark/README.md`.

`Skills/htbench_op_test/` and `Skills/optimized-cuda-kernels/` hold reference material for adding benchmarks and CUDA optimization techniques.

## Common gotchas

- **HPCC version mismatch at build**: `ERROR: HPCC minimum compatibility version mismatch, aborting` — the running HPCC SDK is below `3.7.0`. Compare by major.minor.patch only; build/suffix components (`.38.dsv4`, `.custom`) are ignored. Master/date versions (YYYYMMDD) skip the check.
- **`cmake_hpcc: No such file or directory`**: forgot to `source env.sh`.
- **`libssl.so.1.1: cannot open shared object file`**: cmake too new for the image's openssl. Pin `pip3 install cmake==3.26.3`.
- **Wheel missing version info / no `version` file**: git not installed in the build env (`setup.py` falls back to `"unknown"` for branch/commit but still writes the version file).
- **`python -m build` "No module named build.__main__"**: the `build` package in the env is not PyPA's. `pip install --force-reinstall build`.
- **Disabling `BUILD_DEFAULT_OP_SUBMODULE`** breaks `import hcoplib` — the default ops are a hard dependency for other modules.

## Repo conventions

- Build tool is `cmake_hpcc`, never plain `cmake`.
- Always `source env.sh` (or `env_local.sh`) before any build or test invocation.
- The Python package dir is `hcoplib/`; the operator source dir is `op/`. They share the name `hcoplib.op` (the compiled extension) but live in different trees.
- `docs/` (Chinese) has detailed architecture write-ups: `code_structure.md`, `build_summary.md`, `op_kernel_classification.md`, and per-op analyses (`fused_add_rmsnorm_analysis.md`, `topk_softmax_sigmoid_analysis.md`, `minimax_allreduce_rms_qk_analysis.md`). Consult these before non-trivial kernel work.
