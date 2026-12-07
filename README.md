# ninfer

ninfer 是面向单机、集群和超节点的多硬件 C++20 推理引擎。架构以 v3 `.ninfer` 模型产物为统一入口，由 `ninfer-serve` 承载推理服务，由纯 CPU 的 `ninfer-router` 编排集群请求。

## 目录布局

| 层 | 规划目录与职责 |
| --- | --- |
| L1 硬件基础 | `src/ops/` 算子、`src/comm/` 通信 |
| L2 模型 | `src/models/` 模型实现、`src/artifact/` 模型产物读取 |
| L3 上下文存储 | `src/context/` 统一多态上下文存储 |
| L4 实时引擎 | `src/engine/` 双通道调度和执行 |
| L5 服务与集群 | `src/{net,protocol,router,serve,router_service}/` 网络、协议、路由和服务 |

`include/ninfer/` 存放公开头文件，`src/{core,text,frontends}/` 提供基础、文本和前端模块。`apps/` 存放程序入口，`tests/` 和 `bench/` 分别存放测试与基准，`tools/`、`eval/` 和 `dashboard/` 存放工具、评测和监控界面。

## CPU 构建

需要 Linux、CMake 3.25+、Ninja、支持 C11 和 C++20 的编译器、pkg-config 以及 hwloc 2.5+ 的开发文件。可选使用 liburing 2.5+ 和 ccache。

```bash
cmake --preset cpu-only-debug
cmake --build --preset cpu-only-debug
ctest --preset cpu-only-debug
```

构建输出位于 `build/cpu-only-debug/`。另有 `cpu-only-release` 和 `cpu-only-asan` 预设。CTest 已注册纯 CPU 单元测试套件 `unit_cpu`，覆盖 `ninfer_base`、`ninfer_io`、`ninfer_text`、`ninfer_jinja`、`ninfer_grammar` 和 `ninfer_context`。推理和路由程序尚未接入构建。

项目采用 [Apache License 2.0](LICENSE)。
