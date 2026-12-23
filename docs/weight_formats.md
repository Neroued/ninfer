# 权重格式与设备布局

## 按硬件选择权重

### NVIDIA SM12x（RTX 5090 / DGX Spark）

- 原生块缩放矩阵乘支持 `NVFP4` 和 `MXFP8`。在批量充足的投影与专家计算中，按块缩放能兼顾矩阵吞吐与数值范围。
- 小批量解码常受权重读取带宽限制。充足的 CUDA 核心可承担解包和反量化，线性层与专家可用 `Q4_G64_FP16`、`Q8_G32_FP16`，查表路径可用 `NF4_G16_E4M3FN`。保留 `Q5_G64_FP16`、`Q6_G64_FP16` 供已有产物使用。
- 对 500B 及以上 MoE，专家常驻容量可能决定能否部署。EXL3 的 2、3、4 位编码用额外的解码计算换取更小的权重占用。专家池接受 `Exl3TileNMajor` 与 `Exl3TileKMajor`，具体布局须匹配矩阵切分方向。

### 无原生块缩放 FP4 MMA 的 FP8/INT8 TCU 独立加速卡

当矩阵计算单元（TCU）相对向量运算单元（VALU）的吞吐比很高时，逐元素解码和细粒度缩放容易限制矩阵吞吐。

- 保留高精度的层用 `BF16`。低精度投影可用逐行缩放的 `FP8_ROW` 或按 128×128 分块的 `FP8_BLOCK128`，后者可沿用源权重的块尺度。
- 四位权重优先选 `FP4_E2M1_G256_FP32`。每 256 个 K 元素共用一个 FP32 乘数，便于分组解码后使用 FP8 矩阵运算。若逐行量化满足精度要求，`INT4_ROW_FP32` 可用更少的缩放操作走 INT8 路径。
- `INT8_ROW_FP32` 适合嵌入查表和 KV 物化。权重编码与 KV 缓存的量化合同各自独立。

## 存储与执行边界

v3 `.ninfer` 只保存硬件无关的编码与布局。`QType` 定义数值解释，`QuantLayout` 定义码字、缩放平面和排列。已分配的编号保持稳定，移除的编号留空。转换器按这两个字段的公开合同写盘。

加载器将权重上传到设备后，在上传流同步前调用 L1 的 [WeightStoragePreparer](../include/ninfer/artifact/materializer.h)。目标实现按算子需要原地重排位、列或面板。重排只作用于设备副本，文件、主机源数据和跨平台接口保持原有布局语义。

## 支持范围

每个目标的 `src/ops/targets/<target>/hw_profile.cpp` 与实际算子池共同定义各类算子的 `(QType, QuantLayout)` 支持范围。转换配方只能为对应用途生成至少一个真实目标算子池可执行的组合。新增格式时同步检查读写几何、加载重排、目标注册和生产算子，避免仅凭枚举或编解码器存在就启用配方。

## 离线权重量化策略与后端契约

数据无关离线权重量化位于 `tools/convert/quantization/`，通过 `tools/convert/methods.py` 接入统一转换流水线，遵循三条经跨模型实证的数值原则：

1. **浮点源网格相位保持（禁止盲目截断或破坏相位）**：
   - `FP8_ROW` 必须直接在解码后的 FP32（或原始 BF16）值上量化，禁止先截断为 BF16 再量化。
   - UE8M0 块缩放源（`MXFP8` / `FP8 Block32 UE8M0`）转 `FP8_ROW` 或 `FP8_BLOCK128` 时默认启用 `pow2_zero_clip`（行/块尺度向上取 2 的整次幂），在常规指数范围内逐元素无损保真（仅当单行动态范围跨 14 个以上八度迫使极小元素落入 E4M3FN 次正规区间时产生约 $10^{-7}$ 级极微小舍入）。
   - `FP8_BLOCK128` 源转 `FP8_ROW` 时默认启用 `src_block_zero_clip`（在源行带各块的 2 的幂倍尺度及纯 2 的幂尺度中零截断选优）。
   - `MXFP4` 转 `NVFP4` 优先走 `mxfp4_to_nvfp4_aligned` 常数时间无损尺度重基（跨度超过 17 个八度时自动回退至 `stored_scale_mse` 穷举搜索）；`BF16` 转 `MXFP8` 默认采用 `ceil_pow2` 零截断编码。
2. **4-bit / 8-bit 截断与离散化平衡（$L_p$ 与非对称符号翻转）**：
   - `FP4_E2M1_G256_FP32`（固定组宽 $m=256$）默认采用 `fp4_g256_lp`（$p=3.0$，并注入源 G32 尺度或局部 8 段 G32 峰值候选），避免 $L_2$ 过度削平分布长尾导致端到端 KL 退化。
   - `INT4_ROW_FP32` 默认采用 `int4_row_lp`：利用 `[-8, 7]` 非对称整型码本与有符号 FP32 行尺度的符号翻转（`asym_flip`），并按行宽 $K$ 自动映射离散三档 $L_p$（$K \le 2048 \to 3.0$、$2048 < K \le 8192 \to 3.5$、$K > 8192 \to 4.0$；若行超额峰均比 $\eta > 2.2$ 自动上调半档封顶 `4.0`）。
   - `INT8_ROW_FP32` 默认采用 `int8_row_maxabs`（零截断 `asym_flip_maxabs`）。
   - `fp4_g256_lp` / `fp4_g256_mse` / `int4_row_lp` 均预留了 `channel_weights` 与 `calibration`（`calibration.json`）参数扩展槽，供后续按需接入激活二阶矩加权。
3. **无 PPL 转换期体检指标**：
   - `lp_quant` 单趟同步汇总每张量的 4 项诊断指标并写入 `.conversion.json`：`eta_p95`（红线 `> 2.2`）、`top01_rel`（黄 `> 0.15` / 红 `> 0.22`）、`top01_mse_share`（黄 `> 0.04` / 红 `> 0.08`）、`peak_chop_p95`（黄 `> 0.35` / 红 `> 0.45`），顶层同时汇总 `quantization_diagnostics`。
4. **跨平台硬件中立纯 C ABI 与插件发现**：
   - `tools/convert/quantization/lp_quant_abi.h` 定义唯一 `extern "C"` ABI（v1），主线内置平台无关 SIMD C++17 OpenMP（`lp_quant.cpp`）与标准 CUDA（`lp_quant.cu`）两个独立 `.so` 后端，经 `ctypes` 加载以隔离 PyTorch C++ ABI 差异。
   - `lp_quant.py` 通过 `tools/convert/quantization/plugins/*/plugin.py`（或环境变量 `NINFER_QUANT_BACKEND_LIB`）自动发现目标平台专用加速插件，保持主线零平台专有代码与符号泄漏。
