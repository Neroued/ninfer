# ninfer

ninfer 是面向单机、集群和超节点的多硬件 C++20 推理引擎。架构以 v3 `.ninfer` 模型产物为统一入口，由 `ninfer-serve` 承载推理服务，由纯 CPU 的 `ninfer-router` 编排集群请求。

## 目录布局

| 层 | 目录与职责 |
| --- | --- |
| L1 硬件基础 | `src/ops/` 算子、`src/comm/` 通信 |
| L2 模型 | `src/models/` 模型实现、`src/artifact/` 模型产物读取、`src/model/` 拓扑与分片契约 |
| L3 上下文存储 | `src/context/` 统一多态上下文存储（Paged / Sliding / Linear / Checkpoint / Tiering） |
| L4 实时引擎 | `src/engine/` 双通道调度、FlightWindow、Recompute 抢占、PD 协调与 SHM 控制面 |
| L5 服务与集群 | `src/{net,protocol,frontends,router,serve,router_service}/` 异步网络与多路复用、OpenAI/Anthropic 协议、纯文本前端、联合代价路由与服务编排 |

`include/ninfer/` 存放对外公开头文件（零第三方依赖泄露），`src/{core,text}/` 提供基础与文本模块，`apps/` 提供 `ninfer-serve` 与纯 CPU `ninfer-router` 可执行入口，`tests/` 存放纯 CPU 确定性单测与端到端仿真测试。

## CPU 构建与测试

需要 Linux、CMake 3.25+、Ninja、支持 C11 和 C++20 的编译器、pkg-config 以及 hwloc 2.5+ 的开发文件。可选使用 liburing 2.5+ 和 ccache。

```bash
cmake --preset cpu-only-debug
cmake --build --preset cpu-only-debug
ctest --preset cpu-only-debug --output-on-failure
```

构建输出位于 `build/cpu-only-debug/`，包含 `apps/ninfer-serve`、`apps/ninfer-router` 及测试套件 `unit_cpu`。另有 `cpu-only-release` 与 `cpu-only-asan` 预设。`unit_cpu` 覆盖基础设施、文本/模板/约束解码、多态上下文存储、6 轴拓扑与分片、确定性 L4 引擎与 SHM 控制总线、异步 HTTP/1.1 与 12B Mux、OpenAI/Anthropic 协议、纯 CPU 文本前端、联合代价路由器及本地环回 PD 分离与故障注入端到端测试。

项目采用 [Apache License 2.0](LICENSE)。
