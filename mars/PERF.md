# PERF — hcoplib 性能基线（2026-12-25，队列 #1 首波）

> 方法：`mars/benchmarks/mars_microbench.py`（torch.cuda.Event GPU 时延，10 warmup +
> 50 timed iters 取中位；正确性 guard = 输出 vs torch 参考 rel < 5e-2，bf16 噪声级）。
> 真机：Mars GPU（GPU1 pin，omni030-venv，hcoplib 0.4.17+d534fe3）。
> roofline 参照：带宽 1419 GB/s（mars-hpcc-triton 技能 roofline 台账口径）。

## rms_norm 基线（bf16，plain 路径）

| shape (M×H) | median ms | min ms | max ms | 等效带宽 | 带宽效率 |
|---|---|---|---|---|---|
| 1024×4096 | 0.0374 | 0.0356 | 0.0637 | ~428 GB/s | ~30% |
| 4096×4096 | 0.0983 | 0.0975 | 0.1260 | ~651 GB/s | ~46% |
| 4096×8192 | 0.1426 | 0.1418 | 0.1702 | ~898 GB/s | ~63% |

（带宽 = (read x + write out) / median；小 M 档受 launch/occupancy 开销主导，
M×H 增大趋近带宽 roofline——符合 elementwise-norm 类 kernel 预期。）

## 调用契约探针记录（bring-up 入档）

- pybind 签名：`rms_norm(out, input, weight, eps, Tensor|None, Tensor|None, bool)`；
  **plain 路径 = (out, x, w, eps, None, None, False)**（rel 4.98e-05 = bf16 噪声级）；
  flag True = residual-add 语义（rel 1.15e-01 vs plain 参考，语义不同非误差）。
- unit_test 的 7 参调用形态（after_res bool 置 arg4）与本构建签名不符（arg4/5 为
  Tensor|None）——unit_test 对应另一构建代际；以探针实证契约为准。
- `torch.ops.sgl_kernel` 命名空间存在但**惰性注册**（需 `import hcoplib.sgl_kernel`
  子模块）；微基线走 pybind 面（hcoplib.op）稳定门禁。

## 阻塞与后续

- **nvbench（cuda.bench）真机未装** → 仓内 benchmark/ 套件不可跑；微基线为 torch-Event
  替代口径（已入档方法差异）。全 op 族基线需：nvbench wheel 入机 或 htbench 移植。
- 后续波次：silu_and_mul / fused_gelu / moe gate 族签名探针后并入本表。
