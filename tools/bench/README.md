# NInfer v2 Benchmark Tools

- **SM12x Linear Cost Model Calibration**: `fit_sm12x_linear.py`, `run_sm12x_calibration.py`, `run_sm12x_heldout.py`
- **Serving Benchmarks**: Uses `ninfer-serve`'s native OpenAI HTTP APIs, `GET /v1/system/info`, `GET /stats` (`schema_version: 2`), and optional `X-NInfer-Metrics: 1` per-request telemetry.
