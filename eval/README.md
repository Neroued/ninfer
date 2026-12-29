# Capability Evaluation

`ninfer_eval` is NInfer's in-repo capability evaluation coordinator. It invokes an already-running OpenAI-compatible serving endpoint through a clean backend boundary so dataset loading and scoring (EvalScope or the offline mock backend) stay decoupled from the inference engine.

## Environment

Use Python 3.11+ with the pinned dependencies in [requirements.txt](requirements.txt):

```bash
pip install -r eval/requirements.txt
```

Run commands with `PYTHONPATH=eval` from the repository root. Dependency installation, dataset caches, and serving processes are managed independently; running evaluation never implicitly converts `.ninfer` weights.

## Configuration

Task and suite definitions live under [configs/](configs/), with [capability-suite.yaml](configs/capability-suite.yaml) and [mock-suite.yaml](configs/mock-suite.yaml) as structural examples (field schema is defined in [ninfer_eval/config.py](ninfer_eval/config.py)).

- **Targets & Ports**: Each target declares `base_url`, `model`, optional credential environment variable, timeout, and concurrency limits. The example YAML files default to `http://127.0.0.1:18080/v1`; update `base_url` to match your server (default `http://127.0.0.1:8000/v1` for `ninfer-serve` or `http://127.0.0.1:8080/v1` for `ninfer-router`).
- **Concurrency & Credentials**: Keep combined job concurrency within the target server's real batch and KV-cache capacity (especially for long-output reasoning tasks). API keys are read from environment variables and are never written into saved effective configs.
- **Run Output Directory**: For scratch evaluations, point `runtime.runs_dir` to `.agent-tmp/<task>/runs`.

## Commands

```bash
# Inspect workload plan and check runtime dependencies
PYTHONPATH=eval python3 -m ninfer_eval plan \
  --config eval/configs/capability-suite.yaml --suite reasoning
PYTHONPATH=eval python3 -m ninfer_eval validate \
  --config eval/configs/capability-suite.yaml --suite reasoning

# Execute a suite against a running server
PYTHONPATH=eval python3 -m ninfer_eval run \
  --config .agent-tmp/eval/suite.yaml --suite reasoning
```

`plan --check-runtime` additionally verifies installed backend packages and configured credential environment variables. Start `ninfer-serve` or `ninfer-router` separately with your target configuration (see [docs/deployment.md](../docs/deployment.md)).

```bash
# Monitor, resume, or summarize an existing run
PYTHONPATH=eval python3 -m ninfer_eval status --run .agent-tmp/eval/runs/RUN
PYTHONPATH=eval python3 -m ninfer_eval resume --run .agent-tmp/eval/runs/RUN
PYTHONPATH=eval python3 -m ninfer_eval summarize --run .agent-tmp/eval/runs/RUN
```

`resume` verifies the saved effective config and backend identity, skips completed jobs, and reuses valid prediction caches without silently changing sampling, prompts, or scoring rules.

## Results & Extension

Each run directory preserves the effective config, manifest, state, event log, raw backend artifacts, and summary. Raw responses, truncations, failures, and incomplete jobs are never dropped; partial runs are never reported as complete official scores, and distinct benchmarks are reported individually rather than averaged across unrelated datasets.

Add new datasets through job configs, or integrate additional evaluators by implementing [ninfer_eval/backends/base.py](ninfer_eval/backends/base.py). Coordinator control and resume invariants are verified by [tests/](tests/) against the offline mock backend.
