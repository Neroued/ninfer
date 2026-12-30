# NInfer

NInfer is a C++ LLM inference engine built around hardware efficiency and clean system boundaries. It runs the same native runtime from a single GPU to multi-node clusters and disaggregated Prefill/Decode deployments, serving standard OpenAI and Anthropic APIs.

## Core Ideas

- **Native C++ end to end**: HTTP serving, request scheduling, context memory management, distributed coordination, and GPU execution live in one cohesive native codebase with no Python control plane in the runtime path.
- **Portable core, hardware-specific execution**: Model programs and runtime planes stay target-agnostic while each hardware target optimizes its own kernels, memory layouts, and communication backends directly against physical limits.
- **Unified single-node and cluster serving**: `ninfer-serve` handles direct inference and multi-node execution; `ninfer-router` provides a pure-CPU front door for multi-instance routing and disaggregated Prefill/Decode pools.
- **Predictable deployment**: Offline conversion packages models into self-contained `.ninfer` artifacts, and startup validates topology and physical memory budgets (`--dry-run`) before allocating GPUs.

## Supported Targets & Models

| Target (`NINFER_TARGET`) | Hardware / Architecture | Produced Binaries |
|---|---|---|
| `rtx5090` | NVIDIA RTX 5090 (`sm_120a`, `x86_64`) | `ninfer-serve`, `ninfer-worker`, `ninfer-bench`, `ninfer-router` |
| `spark` | NVIDIA DGX Spark / GB10 (`sm_121a`, `aarch64`) | `ninfer-serve`, `ninfer-worker`, `ninfer-bench`, `ninfer-router` |
| `cpu-only` | Any Linux host (`x86_64` / `aarch64`, no GPU toolkit) | `ninfer-router`, `ninfer-worker`, CPU test suite |

Supported open-source model families: **Qwen4** (`Qwen4-35B-A3B`, including companion n-gram tables and DFlash/DFlash2), **Qwen3.5 / 3.6 / 3.8** (dense and MoE, including vision and MTP), **GLM-5.3-Flash** (`glm5next`, including vision and MTP/DFlash2), and **DeepSeek-V4.1-Flash** (`deepseek_v41`, including vision, CSA2/Engram, and DSpark). See [Adding New Models](docs/architecture/model-onboarding.md) and [Operator & Platform Extension](docs/architecture/op-and-platform-extension.md) to extend support to additional architectures or GPU targets.

## Quick Start

Requires Linux, CMake `>= 3.25`, Ninja, a C++20 compiler, and standard system development packages (see [Build & Deployment](docs/deployment.md) for prerequisites, container builds via [Dockerfile](Dockerfile), and pure-CPU builds).

### Build

```bash
# GPU target (rtx5090 or spark)
cmake --preset rtx5090-release
cmake --build --preset rtx5090-release --parallel

# Pure-CPU build and unit test suite
cmake --preset cpu-only-release
cmake --build --preset cpu-only-release --parallel
ctest --preset cpu-only-release --output-on-failure
```

### Convert a Model

Install the Python converter dependencies (`pip install -r tools/convert/requirements.txt`), inspect built-in official recipes with `--list-recipes`, and convert a checkpoint:

```bash
python3 -m tools.convert --list-recipes

python3 -m tools.convert \
  --model /path/to/checkpoint \
  --recipe <official_recipe_or_path.py> \
  --out /path/to/model.ninfer
```

### Validate and Serve

Copy a starting-point configuration from [examples/configs/](examples/configs/README.md), validate it with `--dry-run`, and start serving:

```bash
cp examples/configs/rtx5090/qwen4-35b-a3b.toml serve.local.toml
./build/rtx5090-release/apps/ninfer-serve --config serve.local.toml --dry-run
./build/rtx5090-release/apps/ninfer-serve --config serve.local.toml
```

Query the OpenAI-compatible endpoint:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
```

## Benchmarks

Evaluation covers cold-cache operator microbenchmarks, direct engine sweeps (`ninfer-bench`), and native end-to-end serving suites (`python3 -m tools.bench.serve`). See [docs/performance/methodology.md](docs/performance/methodology.md) and [tools/bench/README.md](tools/bench/README.md) for methodology and CLI usage; target reports with documented clock and power conditions live under `docs/performance/<target>/`.

## Documentation

Full index: **[docs/README.md](docs/README.md)**

- [Build, Deployment & Operations](docs/deployment.md)
- [Web Dashboard](dashboard/README.md)
- [Configuration Reference](docs/configuration.md)
- [Weight Conversion](docs/weight-conversion.md) and [Artifact Format](docs/artifact-format.md)
- [Architecture Overview](docs/architecture/layered-architecture.md)
- [Upgrading from Legacy NInfer (`archive/v1`)](docs/migration.md)

## Contributing & License

Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening an Issue or pull request.

NInfer is licensed under the [Apache License 2.0](LICENSE).
