# NeuroPlay

## Version 0.5 for local practice

Install the [ARM64 release APK for local testing](android/app/build/outputs/apk/release/NeuroPlay-0.5-release-local.apk) on Android 11 or newer. This release variant uses the local Android debug signing key and has a separate application ID. Turn off the old service first. Complete calibration and import your existing policy in the new app. The included model is the existing bundled model. Check **Last tracked run** for mean and maximum time from receiving a frame to producing a decision.

Use the [portable training notebook](notebooks/build/NeuroPlay-0.5-Colab.ipynb) to start a separate varied run with no Git upload. Regenerate it with `python scripts/package_colab.py` if needed. See the [Colab guide](docs/COLAB.md) and [recording results](docs/validation.md#version-05-recording-replay).

## Debug build

Install the [NeuroPlay debug APK](android/app/build/outputs/apk/debug/app-debug.apk) on a 64-bit ARM phone running Android 11 or later. The trained model is inside the APK. You can play a permitted offline practice round with the PC disconnected.

## Play on your phone

1. Open **NeuroPlay → Choose practice game**. Select the app that contains Dude Jump. If prompted, open **Accessibility settings**, enable **NeuroPlay**, and return.
2. Confirm permission for this offline session. Tap **Start and open game**, allow notifications if you want a Stop action there, and approve full-screen sharing. NeuroPlay opens the selected app. Enter the practice round yourself.
3. **First time only**, tap the floating **⚙**. Tap the top-left and bottom-right corners of the playable area, then the left and right movement positions. The guide receives those four taps. It saves the positions for that game and display configuration.
4. Tap **▶** to start steering. If the button changes to **…**, leave it alone. NeuroPlay suspends new presses and can recover automatically when two consecutive frame pairs confirm movement within 450 ms. If the button returns to **▶**, the session is disarmed. Wait until the player and platforms are visible before tapping again. Tap **Ⅱ** to take over, or hold the floating button to end capture.

If **Start and open game** is disabled, check the selected game, the permission checkbox, and the accessibility service. If the game is hosted inside another app, select that host. If the touch points are wrong, stop the session and use **Lab settings → Reset saved touch positions**. A black or protected game screen cannot supply tracking data.

## How it plays

The Android capture service reads the visible round. Rust detects the player, platforms and enemy candidates. Two consecutive frames give the controller an estimate of movement and scrolling. On confirmed frames, the neural network chooses left, neutral or right. A landing check can correct steering toward a reachable surface or away from a predicted head collision. The enabled accessibility service sends a bounded press to the movement position you marked.

The APK runs inference locally. Its controller looks one bounce beyond the landing and favors positions with room to clear an enemy overhead. Training happens separately on the PC. New gentle runs learn their first 2,000 decisions from the landing planner using objects within the simulator viewport, then use Double DQN. Version 0.3 bundles the checkpoint that performed best with assistance on the development levels. If you previously imported a model, **Lab settings → Use bundled model** selects the updated weights.

On 64 held-out simulated levels with a 1,200-decision limit, version 0.3 survived 63 full runs, climbed 10.36 screen heights on average and earned 6.38 simulated stomp points per run. Version 0.2 survived 31, climbed 7.84 screens and earned 4.33 stomp points. Physical-device performance still needs measurement. [Measurements and reproduction commands](docs/validation.md)

## Improve performance on your phone

Start a few rounds in the same permitted practice mode with the bundled model. **Last tracked run** shows applied decisions, tracked seconds, estimated peak climb, recovered tracking gaps and the stop reason. Brief gaps that recover automatically belong to the same run. Read the actual score from Dude Jump and compare several rounds since layouts vary.

If the stop reason mentions player or platform tracking, check the four setup taps and open the capture preview in Lab settings. If tracking is steady but presses consistently land short or long, use **Open game for touch calibration** with the phone stationary, then save the calibration CSV and device profile. The calibration guide covers fitting the measurements on the PC. Changing the simulator reward weights does not change the points awarded by Dude Jump. [Calibration steps](docs/validation.md#observations-and-calibration)

## Optional Android build

The prebuilt APK is ready to install. To rebuild it on Windows, use JDK 17, Gradle 8.9, Android SDK 35, NDK 28.2.13676358, Rust stable with the aarch64-linux-android target, and cargo-ndk. The build produces an arm64 debug APK with the local debug signing key.

```powershell
.\scripts\Prerequisites.ps1
.\scripts\Build-Android.ps1
```

Use `-Offline` with populated caches. The tested Windows link path is available with `-DirectLink`. For physical-device discovery run `adb devices -l` and `.\scripts\Device.ps1 -Serial YOUR_SERIAL`. For an optional install, pass the same explicitly selected serial to the build script. The Android system installer also works without USB debugging.

## CPU training on Google Colab Free

Open the [Colab notebook](notebooks/dude_jump_colab.ipynb) and follow the [launch and recovery guide](docs/COLAB.md). It runs the Rust trainer on CPU, saves verified checkpoints to Google Drive, and exports an Android policy. Set the HTTPS repository URL and pin the revision before starting.

## Optional training on the PC

### Three-hour training session and release APK

To try the completed short run now, import [verified-practice-policy.json](models/phone-practice/verified-practice-policy.json). It finished 64/64 viewport-limited simulator runs at 1,200 decisions, averaging 10.42 screens climbed. The faster configuration measured 276 training decisions/s during 4,096 additional steps with 24.4 MiB peak sampled process memory. Physical-device performance is pending. The observations on both enemy types and pickups are in the [recording analysis](docs/validation.md#december-16-recordings).

Run these steps in order from PowerShell. This checkout has a trained checkpoint in `models/phone-practice`. The faster session continues its weights, optimizer, replay and exploration schedule. Its limits are 320 decisions/s, 60% compute duty cycle, 768 MiB soft process memory and 180 minutes per invocation. The gentle default for new experiments remains available.

**1. Build the trainer and resume for up to three hours.** Ctrl+C during training saves progress. Run the resume line again to continue another day. Every five minutes and at session end, the trainer compares a candidate with the incumbent on the same 32 simulated development levels. It ranks completed runs first, mean peak height second and mean survival time third. The selected checkpoint is `practice-best.json`.

```powershell
Set-Location "$env:USERPROFILE\Desktop\coding\dude-jump-neural-network"
cargo build --release --locked -j 2 -p neuro-trainer
.\target\release\neuro-trainer.exe resume --dir models/phone-practice --resources configs/fast-session.json
```

**2. Check the winner against the bundled model and export it.** Compare the assisted completion count, height and decisions on the same 64 levels. Training duration alone cannot predict a higher game score.

```powershell
$trainer = '.\target\release\neuro-trainer.exe'
& $trainer evaluate --checkpoint models/guided-smoke/best.json --first-seed 32000 --episodes 64 --decisions 1200 --visible-only
& $trainer evaluate --checkpoint models/phone-practice/practice-best.json --first-seed 32000 --episodes 64 --decisions 1200 --visible-only
& $trainer export --checkpoint models/phone-practice/practice-best.json --output models/phone-practice/policy.json
& $trainer verify-phone-policy models/phone-practice/policy.json
```

**3. Import on your phone.** Copy **`models/phone-practice/policy.json`** to the phone's Downloads folder. Stop capture, open **NeuroPlay → Lab settings → Import model**, choose that file and look for **Model imported**. This is enough to use it in the existing app. Keep the checkpoint files on the PC for continued training. The importer checks the checksum, observation schema, profile, calibration and network outputs.

**4. To bundle the same file in a release APK**, run the build after export. It stages the selected policy for the release variant and compiles the ARM64 native library. The release uses application ID `lab.neuroplay.release` so it can be installed alongside the existing debug app. It requires its own initial setup and Accessibility permission. Enable the service for the copy you intend to use.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\Build-Android.ps1 -Release -DirectLink -Policy models/phone-practice/policy.json
```

**5. Sign before installing.** Use your own release keystore and alias. If this is your first release and you want to create a personal key, run the following once and answer the prompts. Back up the key for future updates. An existing release requires its original signing key.

```powershell
$key = "$env:USERPROFILE\neuroplay-release.p12"
if (!(Test-Path -LiteralPath $key)) { keytool -genkeypair -storetype PKCS12 -keystore $key -alias neuroplay -keyalg RSA -keysize 3072 -validity 10000 }
```

From the same PowerShell window, sign and verify. If using an existing keystore, set `$key` and `--ks-key-alias` to your own values. The signer prompts for the password.

```powershell
$sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { $env:ANDROID_SDK_ROOT }
$signer = Join-Path $sdk 'build-tools\35.0.0\apksigner.bat'
$out = 'android/app/build/outputs/apk/release'
& $signer sign --ks $key --ks-key-alias neuroplay --out "$out/NeuroPlay-release.apk" "$out/app-release-unsigned.apk"
if ($LASTEXITCODE -ne 0) { throw 'Signing failed' }
& $signer verify --verbose "$out/NeuroPlay-release.apk"
```

Install `NeuroPlay-release.apk` after verification succeeds. When updating an existing release that has an imported policy, select **Lab settings → Use bundled model** to switch to the new APK's weights.

Versions 0.3 and 0.4 use the weights from `models/guided-smoke/best.json`. Playing rounds on Android runs the installed model. Learning happens in the PC simulator.

To continue those weights on this PC, use the prepared `models/phone-practice` directory. It contains the full checkpoint after a 4,096-step continuation from the bundled model. From the repository root, the following commands resume for another 25,000 decisions, evaluate the result and export it for optional import in **Lab settings → Import model**.

```powershell
.\target\release\neuro-trainer.exe resume --dir models/phone-practice --steps 25000
.\target\release\neuro-trainer.exe evaluate --checkpoint models/phone-practice/latest.json --first-seed 32000 --episodes 64 --decisions 1200 --visible-only
.\target\release\neuro-trainer.exe export --checkpoint models/phone-practice/latest.json --output models/phone-practice/candidate.json
```

At the observed 93 decisions per second, allow about five minutes including backend selection. This estimates compute time. Check whether survival and height improve across the same levels and then on the phone. Use `train` with a fresh directory for a separate experiment.

### 1. Build once

Open PowerShell in the repository. On this PC the following builds both the trainer and the optional viewer using two compiler jobs.

```powershell
Set-Location "$env:USERPROFILE\Desktop\coding\dude-jump-neural-network"
cargo build --release --locked -j 2 -p neuro-trainer -p neuro-desktop
.\target\release\neuro-trainer.exe train --help
```

The verified build used stable Rust 1.100 with the Windows MSVC toolchain. On a fresh Windows installation, install Rust stable and Visual Studio C++ Build Tools with the Windows SDK. Cargo needs the locked crate dependencies on the first build. This checkout can use its existing cache by adding `--offline`. Desktop training needs neither the Android SDK nor FFmpeg. FFmpeg and ffprobe are needed for recording analysis.

### 2. Start a fresh run

Run this command **once** for a new experiment. It starts one gentle session of up to 60 minutes after backend selection.

```powershell
.\target\release\neuro-trainer.exe train --preset gentle --config configs/gentle.json --dir models/guided --seed 42
```

For a shorter first session, append `--steps 10000` to that same command. This is enough to pass the default 2,000-step warmup and exercise real updates. You can resume that run tomorrow. For a different experiment, choose another directory.

The trainer starts at BelowNormal process priority on Windows. Auto mode warms up and measures CPU and the physical integrated Vulkan GPU sequentially for 15 seconds each, checks numerical parity, then prints the selected backend. Expect a quiet console during training. The training loop replaces `latest.json` periodically and prints a resource and evaluation summary at session end.

| Gentle setting | Value |
|---|---:|
| Workers / environments / GPU batches in flight | 1 / 1 / 1 |
| Batch size / replay capacity | 32 / 20,000 transitions |
| Optimizer cadence after warmup | Every 4 simulator decisions |
| Step-rate ceiling | 100 decisions/s |
| Compute duty cycle | 0.25 |
| Checkpoint interval | 5 minutes |
| Process memory budget | 512 MiB soft limit |
| Session duration | 60 minutes |

The duty cycle paces work with sleeps. Actual CPU and GPU utilization depend on the backend. The memory guard samples process working set, which gives an incomplete picture of shared GPU memory. Thermal telemetry was unavailable on this PC. At the rate ceiling, a million decisions require at least 2 hours 47 minutes of training. The actual duration and policy quality vary.

### Backend result on this PC

Both backends trained the same 46 → 128 → 64 → 3 network on the Core i5-13420H / Intel UHD system. Auto selected **CPU**.

| Backend | Decisions/s | Process CPU, % of one core | Peak sampled process working set |
|---|---:|---:|---:|
| CPU | 95.89 | 2.60% | 5.70 MiB |
| Intel UHD, Vulkan | 83.03 | 5.31% | 38.45 MiB |

The checked CPU/GPU updates differed by at most 5.96 × 10⁻⁸. These figures cover short trials. A full replay buffer and checkpoint writes change memory usage. This checkout implements a Rust CPU optimizer and a direct Vulkan compute backend. Burn, WGPU and DX12 integration remain outstanding.

Auto mode repeats the benchmark on resume. To skip it across sessions on this machine, append `--backend cpu` to the **initial** train command. To benchmark separately, run `.\target\release\neuro-trainer.exe benchmark`. Its results go into `benchmarks/local/benchmark.json`.

### 3. Pause, stop and continue another day

**To finish for today**, press **Ctrl+C once** in the trainer window during training. Wait for the trainer to save, evaluate, print its report and return to the prompt before closing the terminal or shutting down. The 60-minute session limit also triggers a clean save. A forced process exit or power loss can cost work since the last completed checkpoint.

**To continue**, run this command from the repository root. Each invocation starts another bounded session.

```powershell
.\target\release\neuro-trainer.exe resume --dir models/guided
```

Resume restores the online and target networks, SGD settings, replay buffer, simulator, RNG and counters. Exploration continues from the restored step count. To add at most 25,000 decisions this time, append `--steps 25000`. Changes to `configs/gentle.json` affect fresh runs. Resume uses the saved configuration.

For a temporary pause, use a **second PowerShell window in the repository root**. Run these lines individually at the indicated times.

```powershell
# Pause and checkpoint.
New-Item -ItemType File -Path .\models\guided\PAUSE -Force

# Continue the same running process.
Remove-Item -LiteralPath .\models\guided\PAUSE
```

Paused time counts toward the session limit. For a clean stop from the second terminal, create `STOP` in the same directory. Before the next session, clear any control files you created.

```powershell
# Request a stop.
New-Item -ItemType File -Path .\models\guided\STOP -Force

# After the trainer exits, clear the stop request.
Remove-Item -LiteralPath .\models\guided\STOP
```

### Files to keep

| File in `models/guided/` | Purpose |
|---|---|
| `latest.json` | Complete restart state. Resume reads this file. |
| `best.json` | Complete checkpoint with the highest end-of-session evaluation so far. |
| `session.json` | Most recent session’s steps, updates, speed, CPU, memory, reward components and evaluation. |
| `benchmark.json` | Most recent automatic backend comparison. |
| `policy.json` | Portable inference artifact created by the export command below. |

For a backup, copy the run directory after the trainer exits. Keep `latest.json` even after exporting the policy. To keep a history of session reports, copy `session.json` to a dated filename between sessions.

### 4. Evaluate and watch the policy

```powershell
.\target\release\neuro-trainer.exe evaluate --checkpoint models/guided/best.json
.\target\release\neuro-trainer.exe export --checkpoint models/guided/best.json --output models/guided/policy.json
.\target\release\neuro-desktop.exe --profile configs/recording.json --model models/guided/policy.json --assist --seed 123
```

Evaluation reports shaped return, peak height, stomp points, decisions taken, runs reaching the limit, falls and fatal enemy contacts. For a new checkpoint, compare its assisted result with the bundled checkpoint on the same seeds. Use `--decisions 1200 --first-seed 5000 --episodes 32 --visible-only` for development, then repeat on fresh seeds before importing a candidate. The decision limit changes only the simulator evaluation horizon.

In the viewer, press **P** to enable policy playback. Use **Space** to pause, **N** to advance one decision while paused, **R** to replay the seed, and **+ / −** to change speed. Left and right arrow keys steer in manual mode. For a windowless playback check, append `--headless-steps 500` to the viewer command.

## Adjust the experiment

- **If the PC feels busy**, stop cleanly. For a new run, copy `configs/gentle.json` and lower `compute_duty_cycle` to 0.15 and `max_steps_per_second` to 50. Pass the copy with `--config` and choose a fresh run directory. Use a plain UTF-8 JSON file.
- **If training reports an existing checkpoint**, use `resume --dir models/guided`. The directory lock permits one writer per run.
- **If a resumed session immediately pauses or ends**, inspect the run directory for `PAUSE` and `STOP`, then check the console for a memory-budget message.
- **To use measured physics**, copy `configs/physics.provisional.json`, edit only the parameters supported by your measurements, and pass `--physics PATH` when starting a fresh run. Use the same physics file for playback. A profile or calibration mismatch causes model import to fail.
- **To revisit the recordings**, `neuro-trainer analyze VIDEO` writes timestamped detection tracks as CSV. In Windows PowerShell, pipe it to `Set-Content -Encoding ascii datasets/tracks.csv`. Run `neuro-trainer fit-recording datasets/tracks.csv` for camera-corrected gravity and held-out trajectory errors. Standalone commands here use the executable under `target/release/`.
- **For Android follow-up**, keep the exported policy, the matching profile and any custom physics. The arm64 debug APK is at `android/app/build/outputs/apk/debug/app-debug.apk`. Its build and host JNI checks passed. A physical phone was unavailable for inference timing, capture, touch and gameplay validation. Deployment needs a measured device profile and a permitted offline practice session.
