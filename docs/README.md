# Documentation

Each document owns one concern so design invariants, configuration rules, and operational workflows remain single-sourced.

## Guides

| Document | Scope |
|---|---|
| [deployment.md](deployment.md) | Build prerequisites, CMake presets, Docker images, launch topologies, HTTP/admin APIs, metrics, and benchmarking |
| [../dashboard/README.md](../dashboard/README.md) | Web dashboard setup, monitoring multiple targets, history retention, and themes |
| [configuration.md](configuration.md) | Precedence, TOML schema and primitives, `--dry-run`, `serve.toml` / `router.toml` / `ninfer-worker`, coupling rules, and environment variables |
| [migration.md](migration.md) | Upgrading from legacy NInfer (`archive/v1`): artifact compatibility, build/binary changes, RTX 5090 config mapping, and serving changes |
| [artifact-format.md](artifact-format.md) | Portable `.ninfer v3` binary framing, directory schema, persistent formats and layouts, sharded loading, and load-time preparation |
| [weight-conversion.md](weight-conversion.md) | Format selection, offline conversion CLI and recipes, empirical quantization principles, diagnostics, and quantizer plugin ABI |
| [../examples/configs/README.md](../examples/configs/README.md) | Target-layered starting-point TOML configurations |
| [performance/methodology.md](performance/methodology.md) | Dual-track serving benchmark methodology, fixed-K step rulers, SLA protocols, and archiving rules |
| [../tools/bench/README.md](../tools/bench/README.md) | Benchmark CLI reference, artifact schemas, and linear cost calibration |

## Architecture

| Document | Topic |
|---|---|
| [architecture/layered-architecture.md](architecture/layered-architecture.md) | Five-layer structure, platform boundary, router isolation, and lifecycles |
| [architecture/context-storage.md](architecture/context-storage.md) | Memory zones, polymorphic context store, prefix caching, and host tiering |
| [architecture/engine-and-scheduling.md](architecture/engine-and-scheduling.md) | Real-time engine, scheduling policies, pipelining, and preemption |
| [architecture/distributed-and-pd.md](architecture/distributed-and-pd.md) | Parallelism, sharding, control plane, communication registries, and P/D disaggregation |
| [architecture/serving-and-router.md](architecture/serving-and-router.md) | Async HTTP/Mux transport, protocol and frontends, serving runtime, and cluster routing |
| [architecture/speculative-decoding.md](architecture/speculative-decoding.md) | Speculative pipeline, draft families, lossless verification, and adaptive budgets |
| [architecture/eplb.md](architecture/eplb.md) | Dynamic expert-parallel load balancing, calibration, planning, and migration |
| [architecture/model-onboarding.md](architecture/model-onboarding.md) | Adding a new model architecture |
| [architecture/op-and-platform-extension.md](architecture/op-and-platform-extension.md) | Adding operators, hardware targets, and backend plugins |

## Performance & Target Notes

| Document | Scope |
|---|---|
| [performance/rtx5090/qwen4-35b-a3b.md](performance/rtx5090/qwen4-35b-a3b.md) | Qwen4-35B-A3B serving benchmark archive on NVIDIA RTX 5090 (Track A) |
| [performance/spark/qwen4-35b-a3b.md](performance/spark/qwen4-35b-a3b.md) | Qwen4-35B-A3B serving benchmark archive on single NVIDIA DGX Spark (Track A) |

Hardware-target delta notes live under `docs/targets/<target>.md` and additional target benchmark archives live under `docs/performance/<target>/` in their corresponding target branches. See [../CONTRIBUTING.md](../CONTRIBUTING.md) before contributing.
