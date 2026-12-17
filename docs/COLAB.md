# Dude Jump on Colab Free

## Start a challenge run

Upload [NeuroPlay-0.5-Colab.ipynb](../notebooks/build/NeuroPlay-0.5-Colab.ipynb) via **File > Upload notebook** in [Colab](https://colab.research.google.com/). Choose a CPU runtime. This generated copy contains the Rust sources and verifies their SHA-256 digest in step 4. It needs no repository login. Recreate it locally with `python scripts/package_colab.py`. It contains code, never recordings, phone policies or checkpoints. Keep the exact notebook for later restarts. Its source digest occupies the revision field in run metadata.

Leave `PRESET = "improved"`, `VARIED = True`, `CHALLENGE = True`, `RUN_ID = "challenge-01"` and `RESUME = "auto"` for a fresh experiment. Run all cells and authorize Drive. Step 8 trains for four hours by default. Steps 9–11 plot training, evaluate on two courses and export the selected model. To run a quick check first, set `MAX_STEPS = 4096` and use a separate run ID. Keep the same preset, course switches, seed and source revision when resuming.

To continue a previous run, reopen its original portable notebook or reuse its pinned Git revision. Store the new challenge run under its own ID.

Challenge mode widens some horizontal gaps at the existing jump heights and places enemies more often near the approach side of platforms. The improved preset makes the viewport-limited landing planner label visited states during Double DQN. This gives the network examples of steering early and choosing another approach when an enemy blocks a lane. It keeps the same reward weights, physics, 46 features and three actions. This is an experimental simulator course. Android capture and tracking are tested separately.

The varied course adds moving, cracked, gold and spring tiles plus coins and jetpacks. In the simulator a cracked platform provides one bounce before disappearing, a centered spring multiplies launch speed by 2.5, and a jetpack powers about four seconds of ascent. A coin adds 0.08 shaped return and a first gold landing adds 0.12. These are training assumptions. Actual point values, frequencies, break behavior and collision rules need further measurement. The planner receives tile hints alongside the unchanged network input. The 46-input network alone cannot distinguish all these objects. The `bonus_return` metric and `course_totals` evaluation counts are separate from stomp points.

The PC trainer defaults to its original course and learner. For the notebook setup use `--preset improved --varied --challenge` with a fresh directory. Resume loads all three choices from the checkpoint. Use `evaluate --course standard` or `--course challenge` to evaluate either layout for a checkpoint. The course selector preserves the checkpoint's varied tile switch. A policy export contains only inference weights and metadata.

## Launch from Git

1. Put the source **including this integration** in a Git repository accessible from Colab. Include the workspace manifests, lockfile, crates, configs, notebook and `scripts/colab.py`. Leave local models, datasets, videos and build products out.
2. Open Colab, choose **File > Upload notebook** and select [dude_jump_colab.ipynb](../notebooks/dude_jump_colab.ipynb). After publishing this version, the GitHub link for the configured remote and branch is [Open in Colab](https://colab.research.google.com/github/codewithchai0605/neuroplay/blob/main/notebooks/dude_jump_colab.ipynb). Replace `main` in the link with the published commit for a pinned copy.
3. Choose **Runtime > Change runtime type > CPU**. Edit the single configuration cell. Set `REPO_URL` to the credential-free HTTPS clone URL and `REVISION` to that commit. Only run trusted source with access to your Drive. Public clones need no secret. For private GitHub, create a fine-grained read-only token limited to that repository's contents. Add it in Colab Secrets as `GITHUB_TOKEN`, allow notebook access and set `PRIVATE_GITHUB = True`. The temporary Git prompt helper reads the fetch subprocess environment. The token is never written to the helper, Git config, URL, logs or run metadata.
4. For the first verification choose a new `RUN_ID`, leave `RESUME = "auto"`, set `MAX_STEPS = 4096` and run all cells. Authorize the Google Drive prompt. Check for a **Persisted** line, the plots, the separate evaluation and a verified JSON download. Rerun the training cell with the same settings. Check for **Restoring** and 8,192 cumulative steps. For a longer session set `MAX_STEPS = None` and rerun configuration and subsequent cells. To test VM loss reconnect to a fresh CPU runtime and rerun from the top with the pinned commit.
5. Keep the training cell in the foreground. Interrupt once and allow it to finish saving. Linux SIGINT and SIGTERM request a stop at a decision boundary. The bridge also maps a notebook interrupt to the trainer's STOP file. Free CPU allocation, runtime availability and session length vary. An abrupt kernel exit, SIGKILL or VM deletion can lose everything since the last verified persistent generation. No unattended execution or reconnection is assumed.

## Session settings

| Setting | Meaning |
| --- | --- |
| `HOURS = 4`, `MAX_STEPS = None` | Additional monotonic session duration and optional additional environment decisions. The first limit reached stops the loop. Setup and final checkpoint transfer take extra time. |
| `SEED = 42`, `RUN_ID = "challenge-01"` | Run identity. Choose a new ID when changing the seed, source, preset or course. |
| `VARIED = True`, `CHALLENGE = True` | Varied enables tile and pickup types. Challenge enables wider lateral jumps and puts enemies near approach lanes. |
| `PRESET = "improved"` | Uses the CPU preset in `configs/improved.json`. Choose `"gentle"` for the original learner or a controlled comparison on the same course. |
| `WORKERS = "auto"`, `BENCHMARK = True` | Compare 1 worker with the affinity and cgroup budget on isolated 8,192-step runs. Auto picks the faster measurement. Without the comparison, auto uses the available budget. An explicit worker count overrides selection. |
| `UNPACED = True` | Skip the PC's duty-cycle and rate sleeps for this invocation. False restores gentle pacing. Neither choice changes the learning schedule. |
| `CHECKPOINT_SECONDS = 300`, `EVAL_SECONDS = 300` | Checkpoint and evaluation timers run independently. Each evaluation also saves a generation. Set evaluation to None for exit only. |
| `DRIVE_DIR = "DudeJump"`, `EPHEMERAL = False` | Directory relative to MyDrive. Authorization, a writable mount and 512 MiB of reported free space are required by default. Drive quota reporting can lag. Explicit ephemeral mode stores all data on the temporary VM. |
| `RESUME` | `auto` starts fresh if there are no completed generations, otherwise restores the newest compatible one. `latest` requires a valid checkpoint. `none` refuses an existing completed run. Invalid completed generations alone cause an error. |
| `MODEL = "best"`, `DOWNLOAD = True` | Choose best or latest for evaluation and export. Disable download to keep the verified export in storage only. |

Local checkout, compilation and per-session working files are under `/content/dude-jump-src` and `/content/dude-work`. The checkout uses a shallow fetch and detached commit. A dirty checkout or different origin stops setup. Preserve changes before switching runtimes. The notebook installs rustup if needed, honors a repository toolchain and uses stable otherwise. A system C linker is sufficient. Training requires no GUI, FFmpeg, Android SDK, Vulkan or CUDA.

## Recovery and artifacts

Use **one active session per run**. The default root is `MyDrive/DudeJump/runs/<RUN_ID>/`.

| Path below that root | Contents |
| --- | --- |
| `ACTIVE/<session>` | Advisory writer guard. Drive mounts cannot guarantee distributed locking. If the VM died, verify the old session is stopped before manually removing only the stale ACTIVE directory. |
| `session-<id>.json` | Resolved Git commit, session parameters and selected predecessor. |
| `checkpoints/<generation>/` | Latest training generations. Each contains full `state.json` and a final `complete.json` manifest with size, SHA-256, schema and trainer metadata. |
| `models/best/<generation>/` | Independent full checkpoints ranked by greedy mean return. The best is never replaced on a tie or decline. |
| `metrics/<generation>.jsonl` | Flushed metric batches with session IDs, sequence numbers and last persisted generation. |
| `exports/*-policy.json` | Verified Android inference policy. Import via **NeuroPlay > Lab settings > Import model**. |

The trainer serializes to a temporary local file, flushes, syncs and atomically replaces the local checkpoint. A local hard link pins that immutable version. One transfer can run concurrently with learning. If it falls behind, the next snapshot waits for the previous transfer. Errors propagate to the cell and the final transfer is drained. The bridge verifies size and SHA-256 by reading back the mounted copy, then publishes the completion manifest last. A successful read-back cannot guarantee a cloud provider has finished remote replication.

Restore checks the manifest, copied bytes and Rust loader, including run, seed, commit, dimensions, algorithm, profile, physics, preset and course settings. A bad or incomplete generation is skipped in favor of an earlier valid one. If the best copy was interrupted, an evaluated latest generation can repair it. After verified replacement the bridge retains the three newest valid training generations and up to two top best generations. Invalid folders are left for inspection. A partial metrics line is ignored. The phone export has no replay or optimizer state.

The full state retains online and target networks, optimizer configuration and any Adam moments, replay ring and expert labels, simulator including delayed actions, both RNGs, exploration and expert-mix positions, update counters, returns, episode in progress and cumulative seconds through the snapshot boundary. Normalization is fixed. Legacy schema-1 local checkpoints still load. Missing historical episode and timing counters start at zero. Legacy state without run identity cannot be restored automatically from Drive. The same-build split-run test compares learner, replay, RNG and environment state exactly. Results may differ across hardware or compiler versions.

## Learning and performance

The Rust trainer uses 46 features, hidden layers of 128 and 64 and left, neutral and right actions. Both notebook presets imitate landing demonstrations for 2,000 decisions, then use replay-based Double DQN with minibatches of 32 and one update per four decisions. The improved preset uses Adam, soft target updates, and a margin loss on states labelled by the visible planner. The initial mix of planner actions decays to zero over 150,000 additional decisions. Only independent minibatch forward passes run in parallel. Sampling, gradient accumulation and simulator evolution stay ordered. The notebook uses the regular release profile without GPU, GUI or BLAS dependencies.

Read `updates` as Double DQN optimizer updates and `imitation_updates` separately. Epsilon and loss can be absent during warmup. The log reports cumulative reward components in progress, landing, stomp and failure order. The return plot averages completed training episodes, including demonstrations. Best maximizes greedy mean return over 300 decisions on development seeds 100–115 for challenge mode and 100–102 otherwise. The notebook reports greedy and assisted evaluations separately on held-out seeds 32000–32063 with 1,200 decisions and viewport-limited observations. Compare mean climb, falls and enemy deaths together. Assisted scores include the existing landing planner. Simulated observations bypass screen capture, so compare real-phone edge handling using an app built with the updated detector.

In one Windows comparison, both presets trained for 131,072 decisions on the same varied challenge course with seed 42. These are the 64 held-out challenge episodes.

| Preset and controller | Mean climb in screens | Falls | Enemy deaths | Reached the step limit |
| --- | ---: | ---: | ---: | ---: |
| Gentle, greedy | 0.36 | 31 | 15 | 18 |
| Improved, greedy | 0.65 | 16 | 48 | 0 |
| Gentle, assisted | 10.08 | 0 | 37 | 27 |
| Improved, assisted | 10.91 | 0 | 34 | 30 |

The improved greedy policy climbed farther and fell less often, while enemy deaths increased. The assisted comparison showed a small improvement on this batch. Results from one training seed leave standalone enemy avoidance unresolved. In offline phone recording replay, the revised detector recovered a previously missed player box at the right wall. The detector and Android association tests also cover clipped players at both walls.

Ubuntu under WSL release measurements below are medians of three fresh 24,576-decision sessions per setting with the improved preset, seed 42 and unpaced training. They include evaluation and local saves. CPU is process time divided by elapsed time, so 100% is one logical core. Divide by the allocated CPU count for the allocation percentage. RSS is sampled. The local save column includes the first best copy.

| Workers | Decisions/s | CPU, one core | Peak RSS MiB | Local save s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,666 | 91.1% | 12.38 | 0.193 |
| 12 | 2,749 | 263.4% | 12.38 | 0.199 |

Both settings completed 5,644 Double DQN updates and reported −0.236 development return. One worker was faster here. Colab allocation and Drive transfer time vary, so the notebook measures throughput on the running VM and logs transfer time for each persisted checkpoint.

## Equivalent commands and checks

From the repository root on Linux, use a new local directory. The notebook adds a unique session ID, resolved Git revision and the internal `--stream-checkpoints` handshake. Omit that handshake outside the bridge.

```sh
cargo build --release --locked -p neuro-trainer --no-default-features --features parallel
T=target/release/neuro-trainer
D=models/colab-check
"$T" train --preset improved --varied --challenge --backend cpu --dir "$D" --seed 42 --workers 1 --unpaced --duration-seconds 14400 --steps 4096 --checkpoint-interval-seconds 300 --eval-interval-seconds 300 --run-id colab-check
"$T" inspect --checkpoint "$D/latest.json"
"$T" resume --dir "$D" --checkpoint "$D/latest.json" --workers 1 --unpaced --duration-seconds 14400 --steps 4096 --eval-interval-seconds 300
"$T" evaluate --checkpoint "$D/best.json" --course challenge --first-seed 32000 --episodes 64 --decisions 1200 --visible-only
"$T" export --checkpoint "$D/best.json" --output "$D/policy.json"
"$T" verify-phone-policy "$D/policy.json"
```

Training is always headless. Without `--no-default-features` the PC build retains Vulkan and auto benchmarking. For a fresh session the preset is followed by the config file and explicit backend. Resume loads the explicit checkpoint or `DIR/latest.json`, then applies optional resource settings. Use a fresh output directory for a checkpoint from another location. Explicit duration overrides session minutes. The checkpoint interval overrides the loaded setting and is saved. Workers, duration, step limit, evaluation interval and unpaced mode apply to one invocation. For PC training without these controls the previous defaults apply.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo clippy --locked -p neuro-trainer --no-default-features --features parallel --all-targets -- -D warnings
cargo test --locked -p neuro-trainer --no-default-features --features parallel
python -m unittest discover -s tests -v
```

Run the CPU release build first for Python integration tests. Use Python 3.10+ with nbformat installed for full validation. The build cell validates the standard source notebook with nbformat in the build cell. The Python suite also exercises real Linux signals when run on Linux. For local Android checks see [validation](validation.md).
