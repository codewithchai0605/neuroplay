# AGENTS.md — Google Colab CPU Training Integration

## Mission

Make the existing Rust Dude Jump neural network and simulator train seamlessly on Google Colab Free using CPU only. Deliver a complete, tested integration in one implementation pass. Preserve existing local training and deployment compatibility. Python is orchestration only; do not rewrite the simulator, model, learning algorithm, reward system, or inference pipeline.

## 1. Inspect before modifying

- Read repository instructions, workspace manifests, binaries, feature flags, trainer, simulator, model serialization, existing CLI, tests and documentation.
- Identify the actual training algorithm, CPU backend, dependencies, observation/action formats, checkpoint support, and model export format.
- Reuse existing implementations and naming conventions. Do not assume a particular crate, binary name, algorithm, or directory structure.
- Identify Windows-specific dependencies, GUI requirements and native libraries. Make training headless and Linux-compatible without breaking existing platforms.
- Preserve game physics, reward semantics, model architecture and Android inference compatibility. Do not silently change training behavior to improve throughput.

## 2. Deliverables

Create `notebooks/dude_jump_colab.ipynb`, a valid nbformat v4 notebook, plus `docs/COLAB.md`. Add a small bootstrap or training wrapper only if necessary. Adapt paths to the existing repository layout and document them. All notebook cells must use real repository commands and actual supported arguments, not hypothetical commands.

The notebook must support a fresh runtime, first training, interrupted training, resuming, evaluation and downloading the final model. Provide clear cell headings and a single configuration cell.

## 3. Notebook configuration

Expose editable settings for repository URL, Git revision, Drive directory, training duration (default 4 hours), optional step limit, seed, CPU worker count (auto by default), checkpoint interval (300 seconds), evaluation interval (configurable), resume mode (auto/latest/none), and run identifier. Use existing trainer defaults for algorithm-specific hyperparameters. Make optional settings explicit. Never embed credentials or personal paths. Validate configuration and safely pass arguments using subprocess argument lists rather than interpolated shell commands.

## 4. Notebook cell sequence

1. Introduction: choose Runtime > Change runtime type > CPU; explain Free runtime interruptions and storage limitations.
2. Configuration: all user-editable settings in one place.
3. Runtime diagnostics: OS, architecture, CPU model, available CPU affinity/cgroup quota, RAM, disk and Python version. No GPU required.
4. Mount Google Drive with `google.colab.drive.mount`; require user authorization. Verify writable persistent storage and sufficient free space. Fail clearly if persistence is unavailable unless the user explicitly selects ephemeral mode.
5. Clone or reuse the repository under `/content`; support public repositories and documented secure authentication for private ones using Colab Secrets or another supported method. Never print tokens, put tokens in clone URLs, or persist secrets. Pin the requested revision and record the resolved commit. Do not destructively reset a dirty checkout.
6. Install Rust using rustup when absent, respect `rust-toolchain.toml` if present, and install only necessary Linux build dependencies. Use the actual cargo executable path across cells; do not assume shell exports persist.
7. Build the actual training binary in release mode, using `--locked` when a lockfile exists. Keep build artifacts on local disk. Show build failures clearly.
8. Run a short smoke test and optional throughput benchmark; verify finite metrics, model output and checkpoint loading. Use an isolated run directory so tests never overwrite real checkpoints.
9. Resolve the latest compatible checkpoint, display the chosen run and configuration, then start training in a foreground notebook cell with live, flushed output. Do not launch hidden background jobs or use keep-alive scripts.
10. Display metrics and plots from the saved logs, including evaluation score, episode return, loss where applicable, and steps/sec.
11. Evaluate the best/latest model using fixed evaluation seeds and exploration disabled where appropriate. Keep evaluation separate from training.
12. Export the existing deployment-compatible model, show artifact paths and provide a download option using `google.colab.files.download` for reasonably sized files. Preserve a copy in Drive.

## 5. Rust trainer integration

Extend the existing CLI only where required. Prefer existing arguments; otherwise implement equivalent options for duration, max steps, seed, workers, output directory, checkpoint interval, resume path, evaluation interval and headless mode. Document exact usage and precedence. Duration and step limits should stop training when either limit is reached. Use monotonic time for elapsed duration and distinguish current-session duration from cumulative training time.

- Default to CPU and ensure CUDA, Vulkan, GPU-only crates and display servers are not required by the CPU training build. Use existing Cargo features or introduce narrowly scoped features if necessary.
- Handle SIGINT/SIGTERM on Linux and Ctrl+C locally where practical. Stop cooperatively at a consistent training boundary and save a final checkpoint. Do not promise recovery from SIGKILL or VM termination.
- Return meaningful exit codes; do not hide errors or report successful training after a failed checkpoint write.
- Keep existing commands and default local behavior compatible.

## 6. Checkpoint and resume requirements

A deployment model alone is not necessarily a resumable checkpoint. Save all state required by the actual algorithm: model parameters, target network if used, optimizer and scheduler state, replay buffer or rollout state where applicable, exploration schedule, counters, normalization statistics, RNG state where supported, and relevant configuration. Include schema version, algorithm/model identity, observation/action dimensions, Git revision and cumulative steps.

If exact continuation is not possible with the existing backend, implement the best supported resume mechanism and explicitly document missing state and consequences. Never claim exact reproducibility without tests.

- Save every 300 seconds by default and at normal completion.
- Write a consistent checkpoint to a temporary local file or directory, flush it, and atomically rename on the local filesystem. For multi-file checkpoints use a manifest and completion marker.
- Copy completed checkpoints to Drive using unique generation names. Verify size and SHA-256 checksums after copying; publish a completion manifest last. Do not assume Drive mount rename or fsync has local filesystem durability guarantees.
- On resume, validate manifest, checksum, schema and compatibility. Ignore incomplete generations and fall back to the newest valid compatible checkpoint. Fail explicitly when a requested checkpoint cannot be loaded.
- Retain at least the three most recent valid checkpoints plus the best model. Never delete the only valid checkpoint; prune only after verifying the replacement. Keep pruning scoped to the selected run directory.
- Keep best evaluation model separate from latest training checkpoint. Do not overwrite best with a worse score; respect the existing metric direction.
- Avoid blocking the trainer for long Drive transfers. If using a background checkpoint writer, bound its queue, avoid inconsistent snapshots, surface failures and drain it on normal shutdown. Never silently discard the final checkpoint.
- Record the last successfully persisted generation in logs. A hard runtime interruption can lose work since the last successful persistent checkpoint.

Suggested persistent layout (adapt if the project already has one):

```text
MyDrive/DudeJump/runs/<run_id>/
  config.json
  metadata.json
  checkpoints/
  models/
    best/
    latest/
  metrics/
  exports/
```

Use `/content` for compilation, active replay buffers and frequent writes. Do not put Cargo target directories or high-frequency temporary data in Drive. Prevent accidental concurrent writers to the same run; document that one active session per run is required.

## 7. CPU performance

Measure before optimizing. Use release builds and consider LTO, codegen-units=1 and `-C target-cpu=native` only after checking build cost and compatibility. Native binaries are runtime-specific; rebuild them on a different CPU. Do not alter global release profiles unnecessarily or enable panic=abort without justification.

- Detect available parallelism and CPU quotas; default conservatively to the available allocation.
- Benchmark one worker and the available worker count, optionally four workers if useful. Report end-to-end training steps/sec, not merely simulator throughput.
- Avoid oversubscription between simulation threads and BLAS/backend threads. Configure backend thread counts only when relevant.
- Reuse buffers, avoid per-step allocations and unnecessary copies, and disable rendering during training.
- Use parallel simulation or batched inference only if compatible with the existing algorithm. Preserve update-to-data ratio, exploration semantics and training correctness. Do not introduce asynchronous learning changes without documenting and testing them.
- Measure checkpoint overhead, peak RSS and CPU usage. Clearly distinguish percentage of one CPU core from percentage of total allocation.
- Do not promise a particular throughput or learning improvement. Benchmark actual results.

## 8. Metrics and observability

Emit structured JSONL or reuse the existing structured logging format. Include timestamp, run ID, cumulative environment steps, optimizer updates, elapsed seconds, steps/sec, episode count, mean episode return, evaluation score, loss where applicable, exploration rate where applicable, CPU utilization, peak RSS, and checkpoint status. Log individual reward components if already available. Use null or omit unavailable metrics rather than fabricating them. Flush logs periodically and persist them to Drive in batches. Avoid duplicate metric records when resuming; use session IDs and cumulative counters.

Notebook plots should tolerate missing values and partial final records. Show training and evaluation separately. Report whether metrics indicate actual learning, not just high throughput.

## 9. Testing and acceptance criteria

Run formatting, relevant Clippy checks and tests using the existing project conventions. Add targeted tests for checkpoint round-trip, resume counters, compatibility rejection, corrupted/incomplete checkpoint fallback, retention, duration/step limits, and graceful shutdown where practical. Validate deterministic continuation only where supported by the backend.

Validate the notebook with nbformat and check all Python cells for syntax errors. Run a short Linux CPU training smoke test if a Linux environment is available. Otherwise test locally and clearly identify Linux-specific checks that remain outstanding. Simulate interruption and verify that the next run restores a valid checkpoint without overwriting the best model.

Acceptance criteria:
- Existing Rust trainer builds without GPU or GUI dependencies on Linux CPU.
- Notebook is self-contained apart from repository access and user-authorized Drive mounting.
- A fresh run and a resumed run both work with the same notebook configuration.
- Training can run for multiple hours subject to Colab resource limits.
- Checkpoints, metrics and deployment-compatible model artifacts survive runtime deletion when successfully persisted.
- Existing local training and Android model compatibility are preserved.
- No credentials, generated models, checkpoints or large build artifacts are committed to Git.

## 10. Colab restrictions and operational safety

Free runtime availability, CPU allocation and session length are not guaranteed. Do not assume 12 uninterrupted hours or background execution. Do not implement artificial browser activity, anti-idle scripts, reconnect bots, quota evasion, or multi-account workarounds. Design for legitimate manual restart and resume. Do not request paid compute or GPU resources automatically.

## 11. Final handoff

Provide a concise implementation report listing changed files, actual commands, notebook path, how to open it in Colab, any credentials the user must configure, first-run/resume instructions, checkpoint locations, model export instructions, measured benchmark results, tests executed and failures or unverified assumptions. Include a Colab badge/link using the actual repository and notebook path if known. If the remote repository URL or branch is unknown, explain how to construct the link without inventing it.

Do not claim to have run a real Colab session unless you actually did. If interactive Google authorization or repository access prevents end-to-end testing, complete all available local validation and give the user exact remaining verification steps. Do not stop at a plan: implement the integration, run available checks and fix issues within the scope of this task.
