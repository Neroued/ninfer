# Deployment configurations

These TOML files are starting points for the product CLI and HTTP server. All enable Vision,
FP8 KV, CUDA Graph decode, and speculative decoding (using the optimized proposal head where
supported, and the full head for Inkling-2-Mini DSpark). Use artifacts
with the selected components. Model sampling defaults are retained. Published artifacts are listed
in the [weight table](../../README.md#get-weights). Flash Next and GLM require every storage part.

| Configuration | Hardware | Per-request context limit | Active requests | Speculation |
|---|---|---:|---:|---|
| [Qwen4-35B-A3B](rtx5090-qwen4-35b-a3b.toml) | RTX 5090 | 262,144 | 8 | DFlash2 (7) |
| [Qwen3.6-35B-A3B](rtx5090-qwen3_6-35b-a3b.toml) | RTX 5090 | 262,144 | 8 | MTP3 |
| [Qwen3.8-27B NVFP4](rtx5090-qwen3_8-27b-nvfp4.toml) | RTX 5090 | 240,000 | 2 | MTP3 |
| [Qwen3.8-27B groupwise](rtx5090-qwen3_8-27b-groupwise.toml) | RTX 5090 | 262,144 | 2 | MTP3 |
| [Inkling-2-Mini](rtx5090-inkling2-mini.toml) | RTX 5090 | 131,072 | 4 | DSpark (7) |
| [Qwen4-35B-A3B](spark-qwen4-35b-a3b.toml) | One Spark | 262,144 | 8 | DFlash2 (7) |
| [Flash Next](spark-qwen3_8-flash-next.toml) | One Spark | 262,144 | 8 | MTP3 |
| [Flash Next TP2](spark2-qwen3_8-flash-next.toml) | Two Sparks | 262,144 | 8 | MTP3 |
| [GLM-5.3-Flash TP2/ADP2](spark2-glm5_3-flash.toml) | Two Sparks | 1,048,576 | 8 | MTP3 |
| [GLM-5.3-Flash TP2/ADP2 with DFlash2](spark2-glm5_3-flash-dflash2.toml) | Two Sparks | 1,048,576 | 8 | DFlash2 (7) |

`context_capacity = "auto"` uses the available startup budget for the shared KV/State pool.
The context limit is a logical request ceiling, not a promise that all active requests can reach
it together. Read the startup pool size and token-capacity estimate for the actual deployment.
The listed concurrency values are example settings. Larger resident capacities are supported when
their required working sets fit the deployment.

`ninfer-serve` defaults `speculative.length_policy` to `adaptive`. It can shorten verification
or bypass drafts when expected acceptance drops, so DFlash2 and DSpark can use `draft_tokens = 7`
as a ceiling across mixed workloads. `ninfer` defaults to `fixed` for these examples. Pass
`--spec-length-policy adaptive` to enable the same policy in the CLI.

The Qwen4-35B-A3B examples use `ple_placement = "auto"` (selectable via `auto`, `device`, `host`,
or `disk`). On RTX 5090, `auto` places the 10M-row NF4 PLE n-gram table (~10.7 GiB) in Host RAM
while keeping Text, Vision, and causal DFlash2 (`proposal_head = "full"`, sharing the FP8 Main
head, ~20.2 GiB total) resident in VRAM with zero MoE expert CPU offload. On a single DGX Spark,
unified memory keeps all Text, Vision, DFlash2, and NF4 PLE weights resident in Device memory (with
Disk fallback if constrained; explicit `host` placement is rejected), and the example selects
`proposal_head = "optimized"` (or `"full"` to reuse the FP8 Main head). Optional standalone Q8 or
BF16 n-gram table overrides can be selected explicitly via `model.ngram_table` (or `--ngram-table`,
and per-node `distributed.nodes[].ngram_table` on dual-Spark deployments); there is no automatic
directory discovery, and `--ngram-table ""` clears a file override back to the embedded table.
Native MTP (`backend = "mtp"`, `draft_tokens = 3`, `proposal_head = "optimized"`) is also supported
on both platforms with the same artifact.

The Inkling-2-Mini example uses `swa_kv_dtype = "bf16"` and `proposal_head = "full"`; set
`swa_kv_dtype = "fp8"` when targeting higher concurrency (`C=16..32`) on one RTX 5090.

Both GLM examples can use FP4 Local. Set `model.path` and both node artifact paths to an artifact
with the required components. The DFlash2 example requires the companion weights. Set
`proposal_head = "full"` to use the Main head if the optional Q4 head is absent.
Conversion recipes and component selection are in the
[conversion guide](../../docs/weight-conversion.md#glm-53-flash).

## One device

Copy an example to the repository root and edit `model.path`:

```bash
cp examples/configs/rtx5090-qwen3_8-27b-nvfp4.toml ninfer.local.toml
./build/rtx5090-release/apps/ninfer-serve --config ninfer.local.toml
```

Use `build/dgx-spark-release/apps/` on Spark. For a single CLI request, use the same configuration:

```bash
./build/rtx5090-release/apps/ninfer --config ninfer.local.toml \
  --prompt "Explain speculative decoding." --max-tokens 2048
```

The service listens on loopback by default. Set `server.host = "0.0.0.0"` for LAN access and
configure `server.api_key` when desired. Use the configured `server.model_id` in API requests.
CLI ignores server-only settings. Explicit command-line options override the file.

## Two Sparks

Install NCCL and libibverbs development dependencies and build the same source revision on both
nodes with distributed execution enabled:

```bash
cmake --preset dgx-spark-release -DNINFER_ENABLE_DISTRIBUTED=ON
cmake --build build/dgx-spark-release -j
```

Copy one of the `spark2-*.toml` examples to a personal file. Replace:

- `model.path`: the artifact entry file visible to the coordinator;
- each node's absolute `worker` and `artifact` paths; place all artifact parts on both nodes;
- `control_host`: node 0's address reachable from node 1;
- node 1's `ssh` destination, using noninteractive SSH access;
- optional per-node environment entries selecting the local RDMA HCA for Native communication.

The addresses `192.0.2.10` and `192.0.2.11` are placeholders. The worker's shared libraries must
remain beside its build's `apps/` directory in `lib/`. Nodes use the same artifact contents;
loading selects each rank's shard.

Run once on node 0:

```bash
./build/dgx-spark-release/apps/ninfer-serve --config ninfer.local.toml
```

The coordinator starts one local worker and the remote worker over SSH, assigns their ranks,
and shuts them down with the Engine. Clients use the coordinator's single HTTP endpoint.
Control traffic uses `control_host`. Device communication is selected during preparation;
two-rank Spark groups prefer Native RDMA. The commented `NINFER_COMM_HCA` entries select local
HCAs when automatic discovery is not the intended choice. `NCCL_*` settings apply to NCCL routes;
the [environment reference](../../docs/startup-configuration.md#environment-controls) describes both.

The dual-node examples use expert TP (`ep` defaults to 1). Set `ep = 2` under
`[distributed.parallel]` to use whole-expert EP while retaining the other TP partitions.
Keep `adp = 1` for Flash Next and `adp = 2` for GLM.

The [startup reference](../../docs/startup-configuration.md) describes every setting. The root
[ninfer.example.toml](../../ninfer.example.toml) is the complete field example. Personal TOML files
outside this directory remain ignored by Git. Relative file paths are resolved beside the config;
there is no shell or environment-variable expansion.
