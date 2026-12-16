# Dude Jump on Colab Free

## Start the varied course now

Upload [NeuroPlay-0.5-Colab.ipynb](../notebooks/build/NeuroPlay-0.5-Colab.ipynb) via **File > Upload notebook** in [Colab](https://colab.research.google.com/). Choose a CPU runtime. This generated copy contains the Rust sources and verifies their SHA-256 digest in step 4. It needs no repository login. Recreate it locally with `python scripts/package_colab.py`. It contains code, never recordings, phone policies or checkpoints. Keep the exact notebook for later restarts. Its source digest occupies the revision field in run metadata.

Leave `VARIED = True`, `RUN_ID = "varied-01"` and `RESUME = "auto"` to start a new course. The old course and weights remain available separately. Run all cells and authorize Drive. Step 8 trains for the configured session, four hours by default. Steps 9-11 plot, evaluate and export the selected model. Prefer best for the initial comparison. In a short run the later checkpoint had lower development return. Compare held-out results and practice runs before replacing a good phone policy.

The varied course adds moving, cracked, gold and spring tiles plus coins and jetpacks. In the simulator a cracked platform provides one bounce before disappearing, a centered spring multiplies launch speed by 2.5, and a jetpack powers about four seconds of ascent. A coin adds 0.08 shaped return and a first gold landing adds 0.12. These are training assumptions. Actual point values, frequencies, break behavior and collision rules need further measurement. The planner receives tile hints alongside the unchanged network input. The 46-input network alone cannot distinguish all these objects. The `bonus_return` metric and `course_totals` evaluation counts are separate from stomp points.

The PC trainer keeps classic mode by default. Add `--varied` to the fresh train command to use this course. Resume and evaluation recover the mode from the checkpoint. Keep run IDs separate for each source and course. A policy is an inference export and cannot restore replay and optimizer state.

## Launch from Git

1. Put the source **including this integration** in a Git repository accessible from Colab. Include the workspace manifests, lockfile, crates, configs, notebook and `scripts/colab.py`. Leave local models, datasets, videos and build products out.
2. Open [Colab](https://colab.research.google.com/), choose **File > Upload notebook** and select [dude_jump_colab.ipynb](../notebooks/dude_jump_colab.ipynb). For a GitHub repository, replace the three uppercase placeholders in `https://colab.research.google.com/github/OWNER/REPO/blob/REVISION/notebooks/dude_jump_colab.ipynb`. A full commit hash avoids branch drift.
3. Choose **Runtime > Change runtime type > CPU**. Edit the single configuration cell. Set `REPO_URL` to the credential-free HTTPS clone URL and `REVISION` to that commit. Only run trusted source with access to your Drive. Public clones need no secret. For private GitHub, create a fine-grained read-only token limited to that repository's contents. Add it in Colab Secrets as `GITHUB_TOKEN`, allow notebook access and set `PRIVATE_GITHUB = True`. The temporary Git prompt helper reads the fetch subprocess environment. The token is never written to the helper, Git config, URL, logs or run metadata.
4. For the first verification choose a new `RUN_ID`, leave `RESUME = "auto"`, set `MAX_STEPS = 4096` and run all cells. Authorize the Google Drive prompt. Check for a **Persisted** line, the plots, the separate evaluation and a verified JSON download. Rerun the training cell with the same settings. Check for **Restoring** and 8,192 cumulative steps. For a longer session set `MAX_STEPS = None` and rerun configuration and subsequent cells. To test VM loss reconnect to a fresh CPU runtime and rerun from the top with the pinned commit.
5. Keep the training cell in the foreground. Interrupt once and allow it to finish saving. Linux SIGINT and SIGTERM request a stop at a decision boundary. The bridge also maps a notebook interrupt to the trainer's STOP file. Free CPU allocation, runtime availability and session length vary. An abrupt kernel exit, SIGKILL or VM deletion can lose everything since the last verified persistent generation. No unattended execution or reconnection is assumed.

## Session settings

| Setting | Meaning |
| --- | --- |
| `HOURS = 4`, `MAX_STEPS = None` | Additional monotonic session duration and optional additional environment decisions. The first limit reached stops the loop. Setup and final checkpoint transfer take extra time. |
| `SEED = 42`, `RUN_ID = "varied-01"` | Run identity. Choose a new ID when changing the seed or commit. |
| `VARIED = True` | Use the experimental varied course. False selects classic training for a separate run. |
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

Restore checks the manifest, copied bytes and Rust loader, including run, seed, commit, dimensions, algorithm, profile, physics and gentle CPU configuration. A bad or incomplete generation is skipped in favor of an earlier valid one. If the best copy was interrupted, an evaluated latest generation can repair it. After verified replacement the bridge retains the three newest valid training generations and up to two top best generations. Invalid folders are left for inspection. A partial metrics line is ignored. The phone export has no replay or optimizer state.

The full state retains online and target networks, SGD rate and discount, replay ring, simulator including delayed actions, both RNGs, warmup/exploration position, update counters, returns, episode in progress and cumulative seconds through the snapshot boundary. Normalization is fixed. There is no momentum, adaptive optimizer, mutable normalization or separate scheduler. Legacy schema-1 local checkpoints still load. Missing historical episode and timing counters start at zero. They lack the identity required for automatic Drive restore. Tested same-build continuation does not guarantee bitwise equality across hardware or compiler versions.

## Learning and performance

The Rust trainer uses 46 features, hidden layers of 128 and 64 and left, neutral and right actions. Gentle training imitates landing demonstrations for 2,000 decisions, then uses replay-based Double DQN with minibatches of 32 and one update per four decisions. Only independent minibatch forward passes run in parallel. Sampling, gradient accumulation and simulator evolution stay ordered. There is no BLAS thread pool. The notebook uses the regular release profile.

Read `updates` as Double DQN optimizer updates and `imitation_updates` separately. Epsilon and Huber loss can be absent during warmup. The log reports cumulative reward components in progress, landing, stomp and failure order. The return plot averages completed training episodes, including demonstrations. A changing exploration rate can move this mean without improving a greedy policy. The existing `best.json` criterion maximizes greedy mean return on seeds 100-102 over 300 decisions. This differs from the local assisted `--resources` practice ranking, which remains available. Evaluate survival and climb on seeds 32000-32063 with 1,200 decisions and viewport-limited observations. Assistance can mask weak network performance.

Windows release measurements below are medians of three fresh 24,576-decision sessions per setting, seed 42, unpaced, including evaluation and local saves. They exclude Drive. CPU is process time divided by elapsed time, so 100% is one logical core. Divide by the allocated CPU count for the allocation percentage. RSS is sampled. The local save column includes the first best copy.

| Workers | Decisions/s | CPU, one core | Peak RSS MiB | Local save s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,069 | 96.4% | 13.64 | 0.167 |
| 12 | 5,647 | 302.7% | 14.11 | 0.220 |

Both settings completed 5,644 Double DQN updates and reported 0.488 development return. Shorter comparisons varied in which worker count won. Measure on each VM. A separate 8,192-step smoke model reached the held-out limit on 7/64 greedy and 64/64 assisted runs. This is insufficient evidence of sustained learning or phone performance.

## Equivalent commands and checks

From the repository root on Linux, use a new local directory. The notebook adds a unique session ID, resolved Git revision and the internal `--stream-checkpoints` handshake. Omit that handshake outside the bridge.

```sh
cargo build --release --locked -p neuro-trainer --no-default-features --features parallel
T=target/release/neuro-trainer
D=models/colab-check
"$T" train --backend cpu --dir "$D" --seed 42 --workers 1 --unpaced --duration-seconds 14400 --steps 4096 --checkpoint-interval-seconds 300 --eval-interval-seconds 300 --run-id colab-check
"$T" inspect --checkpoint "$D/latest.json"
"$T" resume --dir "$D" --checkpoint "$D/latest.json" --workers 1 --unpaced --duration-seconds 14400 --steps 4096 --eval-interval-seconds 300
"$T" evaluate --checkpoint "$D/best.json" --first-seed 32000 --episodes 64 --decisions 1200 --visible-only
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
