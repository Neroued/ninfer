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

[转换方法](../tools/convert/methods.py)把配方的目标格式、输入和数值参数绑定到同一条 `SourceStream`。模型适配器提供惰性 `LogicalSource`。每个专家是一张二维矩阵，`bank_source` 把它们组成 `[E,N,K]`，按逻辑行序跨专家读取，并保留各自的尺度。分组整数格式的磁盘布局使用 `[E*N,K]`，NVFP4 专家则按矩阵独立保存标量。

### 精度与流式转换

[源格式层](../tools/convert/sources/stream.py)在准备阶段逐个检查输入矩阵。所有 `quantize_*` 方法都要求 `target_bits <= source_bits`，比较的是码字位宽。MXFP4 或 NVFP4 转任意 8 位格式、Q6、Q5 都会在写文件前报错。显式 `cast_direct` 可以反量化到 BF16 或 FP32。EXL3 只能原样导入原生平面，不能参与反量化或再量化。

读取线程预取紧凑码字与尺度，计算设备按块解码为 FP32，原始 BF16 输入可直接交给原生算子。写线程按顺序验证和写入输出平面。CUDA 默认按 256 MiB 的 FP32 工作量分块，块格式对齐到 128 行，需要整张矩阵的分支按完整专家分批。二维存储尺度量化先确定全矩阵标量，再复用缓存的块或重新流式读取。

| 配方方法 | 目标与默认行为 |
| --- | --- |
| `cast_direct` | 按指定的 BF16、FP32 或 INT32 格式写入直接值 |
| `import_encoded` | 严格匹配源格式和目标格式，保留码字、尺度及每矩阵标量 |
| `quantize_fp8_row` | E4M3FN 码字和 BF16 行尺度，`phase_mode="auto"` |
| `quantize_fp8_block` | 128×128 E4M3FN 块，按目标保存 BF16 或 FP32 尺度，`phase_mode="auto"` |
| `quantize_mxfp8` | 每 32 个 E4M3FN 码字配一个 UE8M0 尺度，向上取覆盖峰值的 2 的整次幂 |
| `quantize_fp4_g256` | 每 256 个 E2M1 码字配一个 FP32 乘数，默认 `lp=3.0`，`lp=2.0` 选择均方误差目标 |
| `quantize_int4_row` | 有符号四位行量化，默认 `lp=0.0` 自动选择指数 |
| `quantize_int8_row` | 有符号八位行量化，按峰值覆盖全行 |
| `quantize_stored_scale` | NVFP4、NVFP4_MUL 或 NF4，每 16 列搜索可存储的 E4M3FN 尺度，按实际 FP32 除数或乘数计误差 |
| `quantize_grouped` | Q4/Q5/Q6 的 G64 或 Q8 的 G32，搜索有符号 FP16 尺度以最小化均方误差 |

生产转换保留四类源结构。

1. 同格式的 FP8 行、FP8 块、MXFP8 和 NVFP4 两种标量约定可直接复制。FP8 块还允许 BF16 尺度无损扩展到 FP32。FP8 的显式相位设置会强制重新编码。
2. MXFP8 转行或块 FP8 时使用 `pow2_zero_clip`。128 行对齐的块 FP8 转行 FP8 时使用 `src_block_zero_clip`，在原始块尺度的 2 的幂倍及纯 2 的幂尺度中选优。其他输入默认使用 `maxabs`。显式 `src_block` 要求输入由完整的 128×128 块组成。
3. MXFP4 转 FP4 G256 时直接把八个 G32 源尺度加入候选集。其他输入使用八段局部峰值生成候选集。
4. MXFP4 转 NVFP4 时，`mxfp4_to_nvfp4_aligned` 按专家保留 E2M1 码字，以每尺度常数次操作把 G32 重基为 G16。有非零码字的组若跨越超过 17 个八度，仅该矩阵改用原生分支定界搜索。

两种整数行量化默认 `symmetric=False`、`allow_neg_scale=True`，允许选择有符号 FP32 行尺度的方向。INT4 自动模式按行宽 K 选择指数，K 不超过 2048 时取 3.0，2049 至 8192 取 3.5，超过 8192 取 4.0。默认 `heavy_tail_bump=True`，行峰值指标 η 大于 2.2 时上调 0.5，上限为 4.0。FP4 G256 与 INT4 默认 `maxabs_only=False`，可传入 `channel_weights` 或 `calibration` 文件指定每列的正权重。

### 诊断与后端

每个量化张量使用统一的前 0.1% 幅值阈值。原生算子返回重建误差矩和逐单元指标，转换器跨块汇总，计算百分位后释放逐单元数组。`.conversion.json` 按张量保存以下指标，顶层 `quantization_diagnostics` 汇总状态。无损路径的误差为零，信噪比为无穷或未定义时 `sqnr_db` 写为 `null`。

| 指标 | 含义 | 警告阈值 | 告警阈值 |
| --- | --- | --- | --- |
| `eta_p95` | 单元峰值相对分布宽度的比值的第 95 百分位 | 无 | > 2.2 |
| `top01_rel` | 大幅值元素的相对 L2 误差 | > 0.15 | > 0.22 |
| `top01_mse_share` | 大幅值元素占总平方误差的比例 | > 0.04 | > 0.08 |
| `peak_chop_p95` | 单元峰值相对误差的第 95 百分位 | > 0.35 | > 0.45 |

[quant_abi.h](../tools/convert/quantization/quant_abi.h) 定义无版本号的 C ABI。`backend.py` 通过 `ctypes` 加载独立共享库，校验内存空间并按 `ninfer_quant_capabilities()` 位图绑定算子，无需构建 PyTorch C++ 扩展。可通过 `NINFER_QUANT_BACKEND_LIB` 指定库，也可按 `plugins/*/plugin.py` 发现设备插件。

- `quant_cpu.cpp` 使用 C++17 和 OpenMP 实现全部八个原生算子。
- `quant_cuda_lp.cu` 实现 `fp4_g256`、`int4_row`、`int8_row`、`fp8_row`、`fp8_block128`、`mxfp8`。`quant_cuda_bb.cu` 实现 `stored_scale` 与 `grouped_fp16`，两者链接成同一个 CUDA 后端。
- 外部加速器插件通过 `plugins/*/plugin.py` 发现与加载，按 `ninfer_quant_capabilities()` 位图声明本设备原生实现的算子子集；设备库未声明的算子由主机 OpenMP 后端透明回退处理。
