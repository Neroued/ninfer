# ninfer

ninfer 是面向单机、集群和超节点的多硬件 C++20 推理引擎。架构以 v3 `.ninfer` 模型产物为统一入口，由 `ninfer-serve` 承载推理服务，由纯 CPU 的 `ninfer-router` 编排集群请求。

## 目录布局

| 层 | 目录与职责 |
| --- | --- |
| L1 硬件基础 | `src/ops/` 算子、`src/comm/` 通信、`src/eplb/` MoE 专家负载均衡 |
| L2 模型 | `src/models/` 模型实现、`src/artifact/` 模型产物读取、`src/model_contract/` 拓扑与分片契约 |
| L3 上下文存储 | `src/context/` 统一多态上下文存储（Paged / Sliding / Linear / Checkpoint / Tiering） |
| L4 实时引擎 | `src/engine/` 双通道调度、FlightWindow、Recompute 抢占、PD 协调，`src/distributed/` 负责分布式执行与部署 |
| L5 服务与集群 | `src/{net,protocol,frontends,router,serve}/` 异步网络与多路复用、OpenAI/Anthropic 协议、纯文本前端、联合代价路由与服务编排 |

`include/ninfer/` 存放对外公开头文件（零第三方依赖泄露），`src/{core,text,media}/` 提供基础、文本与媒体解码模块，`apps/` 提供服务、路由、工作进程与引擎基准入口，`tools/convert/` 提供模型离线量化与转换工具，`tools/bench/` 提供基准与标定工具，`tests/{unit_cpu,gpu,ops,models}/` 存放 CPU、设备、算子与模型测试。

## CPU 构建与测试

需要 Linux、CMake 3.25+、Ninja、支持 C11 和 C++20 的编译器、pkg-config、hwloc 2.5+、libjpeg、libpng、libcurl 7.85+ 与 FFmpeg（`libavformat`、`libavcodec`、`libavutil`、`libswscale`）开发文件。可选使用 liburing 2.5+ 和 ccache。

```bash
cmake --preset cpu-only-debug
cmake --build --preset cpu-only-debug
ctest --preset cpu-only-debug --output-on-failure
```

CPU 构建在 `build/cpu-only-debug/apps/` 生成 `ninfer-router` 与 `ninfer-worker`。可通过 `cmake --build --preset cpu-only-debug --target ninfer-router` 单独构建路由器。另有 `cpu-only-release`、`cpu-only-asan` 与 `cpu-only-tsan` 预设。

`tests/unit_cpu/` 下的测试由 CTest 分别运行，覆盖基础设施、文本与约束解码、上下文存储、拓扑与分片、实时引擎、HTTP 与 Mux、服务协议、路由和本地环回故障注入。

## 设备构建与启动配置

`ninfer-serve` 和 `ninfer-bench` 需要设备后端。以 RTX 5090 为例，安装 CUDA 工具链并将 `MODEL_PATH` 设为所选 v3 产物路径后，可构建并检查服务配置。

```bash
cmake --preset rtx5090-release
cmake --build --preset rtx5090-release
build/rtx5090-release/apps/ninfer-serve --artifact "$MODEL_PATH" --dry-run \
  --kv-quant fp8 --linear-state-dtype fp32 --ngram-placement auto \
  --graph 1 --warmup 1 --prefix-cache 1 --speculative none
```

用 `--config` 指定 TOML 文件，显式命令行参数覆盖对应配置。布尔开关接受 `0`、`1`、`true`、`false`，TOML 使用原生布尔值。

| 命令行 | TOML | 含义 |
| --- | --- | --- |
| `--host`、`--port` | `[server]` 下的 `host`、`port` | HTTP 监听地址和端口 |
| `--linear-state-dtype` | `[model].linear_state_dtype` | 线性注意力状态精度，取 `fp32` 或 `bf16`，也接受全大写 |
| `--ngram-artifact` | `[model].ngram_artifact` | 可选伴随 n-gram 表替换产物路径（仅显式指定时加载，多节点部署支持 `[node_defaults]`/`[[nodes]]` 覆盖） |
| `--ngram-placement` | `[model].ngram_placement` | 静态查表位置，取 `auto`、`device`、`host` 或 `disk` |
| `--speculative`、`--proposal-head` | `[model]` 下的 `speculative`、`proposal_head` | 投机模式 `none`、`mtp`、`dflash` 与草稿头 `dedicated`、`main` |
| `--graph`、`--warmup`、`--prefix-cache` | `[engine]` 下的 `graph`、`warmup`、`prefix_cache` | 图执行、模型启动预热和前缀缓存 |
| `--device-memory-budget`、`--vision-memory-budget` | `[memory]` 下的 `device_memory_budget`、`vision_memory_budget` | 进程设备内存上限与视觉内存预算 |
| `--rdma-hcas` | `[pd].rdma_hcas` | 命令行用逗号分隔设备名，PD 配置使用字符串数组 |

### MoE 专家并行负载均衡

`ninfer-serve` 和 `ninfer-bench` 默认关闭 EPLB。使用 `--eplb auto` 时，模型在 EP 组大于 1 且未启用 CPU 专家卸载时启动均衡。显式 `--eplb on` 与 `--expert-cache` 卸载互斥，EP 为 1 时仍不启动。每层在各 rank 的主专家权重之外预留副本槽，所有层共享一组传输暂存区。

| 命令行 | TOML `[eplb]` 键 | 取值与默认行为 |
| --- | --- | --- |
| `--eplb` | `mode` | `off`、`auto`、`on` |
| `--eplb-pool` | `pool_mode` | `auto` 跟随启动时的服务角色，也可指定 `unified`、`prefill` 或 `decode` |
| `--eplb-extra-slots` | `extra_slots_per_rank` | 非负整数或 `"auto"`，默认共池和预填充池每层每 rank 预留 2 槽，解码池 0 槽 |
| `--eplb-window`、`--eplb-fast-window` | `slow_window_steps`、`fast_window_steps` | 正整数，默认慢窗 128 步、快窗 64 步 |
| `--eplb-max-moves` | `max_moves_per_layer` | 单层传输预算，默认 8 槽，主专家互换消耗 2 槽，复制消耗 1 槽 |
| `--eplb-roi` | `roi_factor` | 非负迁移收益门槛系数，0 表示自动选择，节点内 2，跨节点 3 |
| `--eplb-calib-cache` | `calib_cache_dir` | 启动标定缓存目录，默认 `~/.cache/ninfer/eplb_calib` |
| `--eplb-no-calib` | `enable_calibration = false` | 跳过启动探测，仅使用显式指定目录内的匹配曲线，缺少曲线的层只观测路由 |

### 部署与基准

部署配置中 `[node_defaults]` 和 `[[nodes]]` 的 `rdma_hcas` 是逗号分隔的字符串。节点显式 `env` 中的 `NINFER_RDMA_HCAS` 优先于该字符串。PD 传输优先使用显式设备列表。

`ninfer-bench` 的 `--warmup-rounds` 设置每个测量点的未计时轮数，`--warmup` 控制模型启动预热。详见[基准工具与统计口径](tools/bench/README.md)。

转换带草稿头的模型时，`indexed` 域需要通过 `--ranking` 指定按词表排列的 int64 频次文件。`full` 域保留全部词表行，无需频次文件。

项目采用 [Apache License 2.0](LICENSE)。
