# VARE

### Auditable Asynchronous RL & Agent Evaluation Infrastructure

VARE is a CPU-first research control plane for post-training and long-horizon agent experiments. It coordinates rollout evidence, freshness checks, group-aware replay, candidate evaluation, promotion, and recovery through explicit interfaces. Model serving, optimizer implementations, and task-specific graders are supplied by external backends and hooks.

> **Research status:** VARE has measured bounded systems and optimizer-correctness properties. No retained real-model update demonstrates independently confirmed improvement on held-out tasks.

## Quick start

Requires Python 3.11 or newer. The core package has no runtime dependencies; the development extra installs pytest.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m vare --help
```

Run a small synthetic environment smoke check:

```bash
PYTHONPATH=src python -m vare.cli env-smoke --output-dir /tmp/vare-env-smoke-new
```

This checks the harness against a fixture baseline and oracle patch. It does not start a model or measure agent capability. For focused tests, optional dependencies, and experiment commands, see the [script index](scripts/README.md). To inspect local prerequisites for the real-model path, run `vare rsi preflight`; it does not assess task assignment, grader independence, or learning outcomes. See the [Japanese runbook](docs/rsi-preflight-ja.md).

## What VARE contains

| Area | Purpose | Code and guide |
| --- | --- | --- |
| Rollout and trajectory runtime | Durable multi-step execution, bounded queues, leases, and freshness-aware admission | [Runtime](src/vare/trajectory_workers.py) · [benchmark](docs/async-trajectory-runtime.md) |
| Training-signal integrity | Preserve complete rollout groups and policy/verifier provenance; recheck freshness at use time | [Replay](src/vare/replay.py) · [lag checks](src/vare/lag.py) |
| Evaluation and promotion | Independently evaluate candidates, bind reports to checkpoints, and recover interrupted publication | [Promotion gate](src/vare/promotion.py) · [recovery](docs/recovery.md) |
| Coding-agent evaluation | Run bounded repository tasks and bind source, diffs, and grader evidence | [Agent evaluation](docs/agent-evaluation.md) · [environment](docs/environment_factory.md) |
| Reproduction and evidence | Versioned protocols, retained results, audits, and recovery records | [Protocols](protocols/) · [evidence ledger](docs/evidence.md) |

These are distinct components and experimental integrations, not one deployed end-to-end training system. See [architecture and ownership](docs/architecture.md) for the boundaries between VARE and its external backends.

## Architecture

The diagram shows the implemented control-plane contract and its external dependencies. It does not represent a single measured deployment: durable trajectory workers, model-training hooks, and historical agent evaluation are separate paths.

```mermaid
flowchart LR
  subgraph EXT[External systems and task definitions]
    T[Tasks and environments]
    B[Model-serving and optimizer backends]
    G[Task-specific graders]
  end
  subgraph VARE[VARE control-plane components]
    R[Rollout and agent-execution contracts]
    V[Verification and freshness checks]
    Q[Group-aware replay]
    C[Candidate training orchestration]
    E[Independent checkpoint evaluation]
    P{Promotion decision}
    J[Checkpoint, evidence, and recovery records]
  end
  T --> R --> V --> Q --> C
  B <--> R
  B <--> C
  C --> E --> P
  G --> E
  P -->|promote| J
  P -->|reject or uncertain| J
  J -. restored state .-> C
```

`CapabilityLoop` and `LoopHooks` define the training-control interface. Model execution and optimizer state remain the hook/backend's responsibility. The [Recursive-Verification-Lag trainer](https://github.com/mitukx/Recursive-Verification-Lag) is an optional external integration, not a bundled distributed trainer.

## Selected evidence

Each result has a different workload and evidence boundary. They should not be compared as if they measured the same outcome.

- **Learner recovery:** 504 logical rounds and 513 candidate optimizer attempts; 18 of 18 learner SIGKILL recoveries matched uninterrupted state and subsequent updates. This used a small GPT-2 checkpoint and synthetic CPU tasks, so it is systems validation rather than capability evidence. [Report](docs/e2e-rl-continuation-v2-report.md) · [protocol](benchmarks/e2e_rl_continuation_v2/protocol.json)
- **Asynchronous trajectories:** 54.53 ± 1.85 versus 36.16 ± 2.68 trajectories/s in a synthetic single-host comparison. Queue-inclusive p95 latency also rose to 44–46 seconds from under 0.3 seconds; no optimizer update or model inference was measured. [Report](docs/async-trajectory-runtime.md) · [protocol](benchmarks/trajectory_runtime_v2/protocol.json)
- **GRPO update arithmetic:** 36 candidate updates were numerically replayed across three CPU seeds on TinyStories-1M. Rewards were synthetic, so this checks update arithmetic and rollback controls, not task success. [Report](docs/grpo-e2e-cpu-report.md) · [protocol](benchmarks/grpo_e2e_cpu_v5/protocol.json)
- **Real-model feasibility:** a 10-step Qwen2.5 0.5B LoRA adapter was saved and reloaded; a small coding-agent cohort did not pass the frozen task-success gate. The available task inventory was below the study minimum, and no held-out success comparison followed the update. [Readiness report](docs/mlsys-actual-model-update-no-go-v1-report.md) · [Apple Silicon measurements](docs/apple-silicon-accelerated-agent-update-v1.md)

The [benchmark guide](docs/benchmarks.md) links protocols, baselines, reproduction commands, raw evidence, and limitations. The [experiment index](docs/experiments.md) and [evidence ledger](docs/evidence.md) preserve negative, inconclusive, and superseded records.

## Scope and limitations

**Implemented:** orchestration contracts, freshness and provenance checks, group-aware replay, checkpoint-bound promotion decisions, durable worker/evaluation records, and repository-agent evidence tooling.

**Measured:** selected CPU tests and retained experiments cover bounded recovery, replay-integrity, and numerical-consistency properties. Model experiments used small models with synthetic tasks or rewards.

**Not established:** independently confirmed held-out task improvement after a real policy update, autonomous recursive capability improvement, production inference throughput, GPU or distributed scaling, or production-scale reliability. Passing a fixture proves only the tested property under its stated assumptions.

For current research gaps and the next independently verifiable milestone, see [current gaps](docs/current-gaps.md) and the [roadmap](docs/roadmap.md). The [coding RL study plan](docs/coding-rl-readiness-and-e2e-plan.md) is a proposal, not an executed model-learning experiment.

## Documentation

| Reader | Start here |
| --- | --- |
| New readers | [Architecture](docs/architecture.md) · [quick start](#quick-start) |
| Systems engineers | [Engineering design and tradeoffs](docs/engineering-depth.md) · [recovery](docs/recovery.md) |
| RL researchers | [Benchmarks](docs/benchmarks.md) · [experiments](docs/experiments.md) · [evidence ledger](docs/evidence.md) |
| Agent researchers | [Agent evaluation](docs/agent-evaluation.md) · [task environment](docs/environment_factory.md) |
| Reproduction and auditing | [Reproduction index](scripts/README.md) · [artifact retention](docs/artifact-retention.md) · [documentation index](docs/README.md) |
| Contributors and maintainers | [Repository layout](docs/repository-layout.md) · [contributor contract](AGENTS.md) · [current roadmap](docs/roadmap.md) |

**License:** [Apache-2.0](LICENSE).
