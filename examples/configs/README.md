# Deployment Configuration Templates

Production starting-point TOML configurations for `ninfer-serve` and `ninfer-router`, organized
orthogonally by hardware target (`rtx5090/`, `spark/`) and the target-agnostic CPU orchestration
plane (`router/`).

## Layout

| Directory | Scope | Templates |
|---|---|---|
| [`rtx5090/`](rtx5090/) | Single RTX 5090 (32 GiB VRAM, `sm_120a`) | `qwen4-35b-a3b.toml` (DFlash, default), `qwen4-35b-a3b-mtp.toml`, `qwen3_5-35b-a3b.toml`, `qwen3_5-27b.toml` |
| [`spark/`](spark/) | Single & Dual DGX Spark (128 GiB UMA, `sm_121a`, 200G RoCE) | `qwen4-35b-a3b.toml`, `qwen3_5-flash-next.toml`, `dual-spark-glm5_3-flash-tp2.toml`, `dual-spark-pd-prefill.toml`, `dual-spark-pd-decode.toml` |
| [`router/`](router/) | Pure-CPU `ninfer-router` cluster front door | `unified-ha.toml`, `pd-disaggregated.toml` |

## Usage & Validation

Copy any template to a local file ending in `.local.toml` (ignored by Git), adjust artifact paths
and network addresses, and validate with `--dry-run` before launching:

```bash
cp examples/configs/rtx5090/qwen4-35b-a3b.toml qwen4.local.toml

# Validate schema, memory policy, and effective topology without allocating GPUs
./build/rtx5090-release/apps/ninfer-serve --config qwen4.local.toml --dry-run

# Start serving (explicit CLI flags always override TOML values)
./build/rtx5090-release/apps/ninfer-serve --config qwen4.local.toml --host 0.0.0.0
```

For `ninfer-router`:

```bash
./build/cpu-only-release/apps/ninfer-router \
  --config examples/configs/router/pd-disaggregated.toml --dry-run
```

## Configuration Precedence & Key Conventions

1. **Precedence**: `--config <serve.toml>` < `--deployment <topology.toml>` < explicit CLI flags.
2. **Strict schema**: Unknown keys in any section fail fast during startup and `--dry-run`.
3. **Canonical enum names**:
   - `[model].speculative`: `"none"` | `"mtp"` | `"dflash"` | `"dspark"` (when `"dflash"` is
     selected, the loader automatically dispatches DFlash1 vs causal DFlash2 from the `.ninfer`
     artifact).
   - `[model].proposal_head`: `"dedicated"` | `"main"`.
   - `[model].kv_quant`: `"fp8"` | `"bf16"` | `"int8"` | `"nvfp4"` | `"k8v4"`.
   - `[model].ngram_placement`: `"auto"` | `"device"` | `"host"` | `"disk"`.
   - `[server].role`: `"unified"` | `"prefill"` | `"decode"`.
   - `[eplb].mode`: `"off"` | `"auto"` | `"on"`.
   - `[parallel]`: `etp` defaults to `tp / ep` (`0 = auto`); `vocab_tp` defaults to `tp`
     (`0 = auto`, so `TP > 1` shards `lm_head` automatically while pure `DP > 1` only enables
     cross-replica VTP when `vocab_tp` is set explicitly).
   - `[memory].device_headroom`: `"auto"` uses the platform `DeviceMemoryProfile` (256 MiB device
     headroom on native discrete Linux, 2 GiB on WSL2 WDDM, and 0 device + 2 GiB host headroom +
     512 MiB runtime reserve on unified memory SoC).
   - `[pd].transfer_backends`: keep `["auto"]` unless requiring a specific transport (explicitly
     listing `"rdma_gdr"` enforces strict GDR and fails startup on systems without DMA-BUF/GDR).
4. **Listening defaults**: Templates bind `127.0.0.1:8000` for `ninfer-serve` and `0.0.0.0:8080`
   for `ninfer-router`. Change `[server].host` to `"0.0.0.0"` when exposing `ninfer-serve` on LAN.
