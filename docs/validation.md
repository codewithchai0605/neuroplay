# NeuroPlay validation

## Version 0.5 recording replay

The new December 16 recordings are 720 by 1576. Analysis used the 720 by 1363 recording viewport and FFmpeg at 12 Hz. We inspected each clip, then passed the detector CSV through the compiled Android player, camera and enemy association code. The earlier source detector is the comparison point. These are offline measurements, not a replay of exact capture timing or controls from the older installed debug APK.

| Recording | Gameplay interval | Frames | Unmatched enemy boxes before | After |
| --- | --- | ---: | ---: | ---: |
| 11-07-57, manual | 0 to 52.4 s | 629 | 17 | 12 |
| 11-09-13, manual | 0 to 33.8 s | 406 | 6 | 5 |
| 11-10-13, AI with manual restarts | 9 to 75.9 s | 803 | 28 | 21 |

Both detectors passed the current player and scroll checks on every tested pair in these intervals. A newly appearing enemy naturally has no previous box. Counts include legitimate new arrivals, so they cannot be read as false positive or pause counts. The current controller uses its measured position with provisional zero world velocity. Steering still requires confirmed player and camera tracks. Interrupted tracks retain the 450 ms recovery limit.

- The first manual clip shows gold and spring platforms, including a launch near 52 s.
- In the second manual clip an orange rocket appears above a tile at 6.1 s. Between approximately 6.5 and 10.5 s, platform displacement during powered flight settled near 108 px per 1/12 s, about 1,300 px/s. The old detector reported the orange banner at 12 s as a 308 by 56 platform. The new detector rejected it and kept the gold tile. Around 30 s the arrow tiles translate horizontally.
- In the AI clip an unmatched enemy message appears around 12 s in a view with a spring and coin. That does not establish the trigger. At 35.25 s the previous detector split a dome into two 24 by 28 boxes. The updated detector returned one 68 by 44 box. The cracked tile at 63 s was classified as fragile. Heuristics depend on color, contrast, geometry and motion, and can fail with other skins, effects or cropping.

The Windows release detector averaged 0.41 to 0.49 ms per sampled frame across the three clips excluding decoding, tracking and inference. The capture service now accepts frames at least 30 ms apart, down from 50 ms. The app reports local receive-to-decision time. This excludes capture before receipt, input delivery and game response. Device latency and steering success remain unmeasured.

A local CPU check ran 4,096 steps and resumed to 8,192 with seed 42, retaining the earlier best. Over 64 held-out varied levels from seed 32000 with a 1,200-decision limit, the assisted policy finished 56, the greedy policy finished 33 and the baseline finished 64. Mean climb was 16.98, 0.30 and 14.13 screens respectively. These results show why survival alone is insufficient. The smoke policy is separate from the APK's bundled policy.

Reproduce the video analysis with `neuro-trainer analyze VIDEO` and save plain ASCII CSV. Compile `tests/jni/Replay.java` with Java 17. Run `lab.neuroplay.Replay CSV START_SECONDS END_SECONDS` with the compiled class directory, `android/app/build/tmp/kotlin-classes/release` and Kotlin stdlib on the classpath.

The local 0.5 release build excluded the three Gradle release lint tasks because the offline cache lacked the lint artifacts. The normal build script still runs lint. Debug and release JVM tests, APK signature, alignment, bundled policy and ARM64 library identity were checked. Use a private release key for distribution.

## What the APK runs

The Compose activity in `android/app/src/main/java/lab/neuroplay/Lab.kt` starts an explicit session. `Capture.kt` owns the screen-sharing grant, foreground notification, ImageReader and a latest-frame worker. The worker borrows the image plane through a direct buffer until the Rust segmenter returns. `Practice.kt` checks the active package, screen lock, geometry, frame age, player continuity and platform agreement before dispatch. Normal play uses individual bounded 50 ms strokes. Pausing stops new presses. A press already in flight can finish. The experimental continued-stroke option in Lab settings still requires device validation.

The projection receives the full display. During a selected-game session, processing is gated on foreground identity. The service ends sharing after the selected game leaves the foreground. Android requests a fresh screen-sharing grant for each session. The app has no network permission. Regular play keeps frames in memory. Optional calibration writes a private CSV with timestamps, positions and requested actions. Publishing an accessibility-based game controller would require a separate distribution-policy review. [Android screen-sharing requirements](https://developer.android.com/media/grow/media-projection)

## Version 0.4 tracking and training check

The player tracker uses elapsed capture time and viewport dimensions when checking displacement. A regression test covers the second recording at 13.750–13.833 s, when the player moved upward by 256 pixels. Scroll estimation requires a common displacement supported by distinct platform matches. Enemy association subtracts camera movement before matching. In practice mode a brief disagreement suspends new gestures. Two consecutive valid frame pairs restore steering within a 450 ms recovery window. A timeout disarms the controller and records the last reason.

Replaying the same platform detections sampled at 12 Hz from the two local recordings yielded scroll agreement on 461/461 and 931/931 adjacent frame pairs. The previous estimator returned a shift on 445/461 and 891/931 pairs. These counts measure how often each estimator returned a shift. Ground-truth scroll errors, enemy tracking accuracy and scores with 0.4 on the phone remain unmeasured. Eleven Android unit tests passed, including ambiguous and missing track cases.

A short gentle run resumed the bundled 2,304-step checkpoint for 4,096 further decisions in a separate directory. Backend selection measured 94.30 decisions/s on CPU and 77.84 on Intel UHD Vulkan. The selected CPU completed the continuation in 43.89 s at 93.32 decisions/s, averaging 4.20% of one CPU core with 14.55 MiB peak sampled process RSS. Temperature telemetry was unavailable.

On the same 64 viewport-limited simulated levels (seeds 32000–32063), both checkpoints finished 63/64 rounds. The bundled model averaged 1,191.77 decisions and 10.362 screens climbed. The continuation averaged 1,181.77 decisions and 10.395 screens. Version 0.4 keeps the bundled weights so an on-device comparison can isolate the tracking change.

## Controller comparison

All controllers start on the same seeded levels. Episodes end at death or the requested decision limit. At the default 50 ms interval, 1,200 decisions cover up to 60 simulated seconds. Mean peak height measures upward progress from spawn. Stomp points are the simulator's provisional enemy bonus. The game's precise bonus and total scoring formula remain unmeasured.

Version 0.2 terminated early on 16 of 32 development levels at the 1,200-decision limit. All 16 deaths were enemy contacts. Version 0.3 evaluates a landing and the following bounce from the 46 policy inputs. It considers different landing positions, moving enemy surfaces, stomp removal, and the time needed to steer clear after landing. The search is limited to two flights, six platforms and two enemies. The neural action breaks ties between similarly valued choices.

On 32 development seeds starting at 5000 with viewport-limited observations, the guided-smoke checkpoint survived 32/32, climbed 10.38 screens on average and earned 7.00 stomp points. The older practice checkpoint survived 31/32 and climbed 10.33 screens. The new 2,304-step landing-demonstration experiment survived 31/32 and climbed 10.12. We selected guided-smoke for the APK before evaluating the following 64 levels.

| Controller, seeds 32000–32063 | Finished 1,200 | Mean decisions | Mean peak height (screens) | Mean stomp points | Mean shaped return |
|---|---:|---:|---:|---:|---:|
| Version 0.2 | 31/64 | 877.14 | 7.84 | 4.33 | 19.20 |
| Version 0.3 | 63/64 | 1,191.77 | 10.36 | 6.38 | 26.65 |
| Simulator lookahead baseline | 64/64 | 1,200.00 | 9.18 | 2.20 | 23.13 |

The paired comparison uses the same original simulator observation rules for both APK versions. In a separate test, restricting version 0.3 to objects intersecting the viewport yielded 63/64 completions, 10.36 screens and 6.39 stomp points. This test still supplies idealized boxes. It does not measure Android capture, tracking or actuation delays. On the earlier 300-decision benchmark (seeds 8100–8163), completions improved from 49/64 to 64/64.

```powershell
.\target\release\neuro-trainer.exe evaluate --checkpoint models/guided-smoke/best.json --first-seed 32000 --episodes 64 --decisions 1200
.\target\release\neuro-trainer.exe evaluate --checkpoint models/guided-smoke/best.json --first-seed 32000 --episodes 64 --decisions 1200 --visible-only
.\target\release\neuro-desktop.exe --model android/app/src/main/assets/practice-policy.json --assist --seed 32000
```

On the phone, each accepted neutral decision or dispatched directional press counts once. Frames received while a gesture is pending can contribute motion measurements. Peak climb uses accumulated platform scroll minus player screen displacement, divided by viewport height. The summary covers the tracked interval until pause or stop. A tracking stop can end a segment before the game ends. No game score is inferred from this summary. The bundled recording profile and provisional calibration enable landing assistance. Custom model/calibration pairs currently use their imported network directly.

## Training and resource measurements

Fresh gentle runs with landing_demonstrations enabled collect viewport-limited demonstrations from the two-flight planner, imitate sampled actions with a margin loss, synchronize the target network, then optimize Double DQN with replay, Huber loss, clipped gradients and periodic target copies. The original exploration schedule is restored for existing checkpoints. The short run used seed 42, 2,304 environment decisions, 2,000 warmup decisions and 76 Double DQN updates. It averaged 94.57 decisions/s and 8.14% of one CPU core. Peak sampled working set was 12.18 MiB. No long session was started.

| Bounded backend trial | Decisions/s | Process CPU as % of one core | Peak sampled working set |
|---|---:|---:|---:|
| CPU | 95.89 | 2.60% | 5.70 MiB |
| Intel UHD Vulkan | 83.03 | 5.31% | 38.45 MiB |

Auto selected CPU. The maximum CPU/GPU difference in the optimization parity probe was 5.96 × 10⁻⁸. The available trainer uses Rust CPU and Vulkan implementations. Burn/NdArray, WGPU and DX12 remain outstanding. Burn was absent from the local registry cache and the build environment could not reach crates.io. GPU utilization, shared GPU allocation and temperature telemetry were unavailable.

```powershell
.\target\release\neuro-trainer.exe benchmark --dir benchmarks/local
.\target\release\neuro-trainer.exe train --preset gentle --config configs/gentle.json --seed 42 --steps 2304 --dir models/reproduce-smoke
```

## Observations and calibration

### December 16 recordings

Clip A is the 33.83-second file starting at 00-25-12. Clip B is the 55.45-second file starting at 00-25-53. Both are 720 × 1576 at approximately 60 frames/s. Times below are seconds from the beginning of each file. We sampled both clips with FFmpeg, inspected contact sequences at higher frequency, and ran the existing Rust detector at 12 Hz with the recording profile.

| Object | Evidence |
|---|---|
| Dark dome enemy | A at 10.8 s shows a wingless dark dome with a red central mark overlapping a platform. The detector splits that single sprite into two enemy boxes at 10.833 s. Its collision boundary and bonus still need independent measurement. |
| Winged enemy | B at 12.2 s shows a black oval, two red eyes and light-blue wings. At 46.8–46.9 s the player descends onto one, the enemy disappears and the player rises. The score moves from 793 to 893 and a +100 appears while a coin remains visible. This supports a 100-point stomp in that instance. |
| Coin | A gold disc floats above a platform in B at 46–49 s. The final panels in B each report one coin. The value per coin is still unverified. |
| Spring | A at 18.2–18.6 s shows the player land on a platform with a dark coil, the coil extend and a rapid ascent follow. The final panel at 27.8 s reports three springs. |
| Shield | In B at about 24 s the player reaches a cyan pickup and acquires a pale ring. The game announces a 15-second shield. The winged enemy approaches and the game displays “Shield blocked!” near 25.5 s. The ring disappears and play continues. |
| Jetpack | A rocket icon with an AD label occupies a fixed position in the right-hand controls. Neither clip clearly demonstrates in-world jetpack pickup or powered flight. Duration, flight speed and activation remain unmeasured. |

A ends its first round at 970 points and 486 m after a missed landing. B shows 1,486 points and 735 m (one coin, four springs, zero defeated), then 968 points and 372 m (one coin, zero springs, one defeated). These are the recorded game's results. The clips do not establish which controller supplied the inputs.

At B 26.083 s the detector reports a 284 × 56 platform at viewport position (220,296), corresponding to the orange shield notification. This can give the landing planner a fictitious target. The current 46 inputs describe generic enemies and platforms. They cannot distinguish the two enemy types, a spring launch, a coin, a shield charge or jetpack flight. Longer simulator training alone cannot teach those missing signals. The priority for a future detector revision is to suppress the notification and keep the dome in one track, then distinguish spring platforms and shield state. The rocket and shield AD controls are outside the practice action set. Recorded score panels display “Score submitted!” so use offline simulator evaluation or a permitted non-submitting practice mode.

Feature schema 1 has 46 values. Positions use the top-left of each box and positive Y points down. X and horizontal velocity use viewport width as divisor. Y and vertical velocity use height. Velocities are per second. All features are clipped to [−2, 2].

| Zero-based indices | Contents |
|---|---|
| 0–7 | Player viewport X, Y, world VX, signed world VY, width, height, previous signed action, assumed actuation delay in seconds |
| 8–31 | Six platform slots of relative X, relative Y, width, validity |
| 32–45 | Two enemy slots of relative X, relative Y, relative VX, relative VY, width, height, validity |

Relative quantities use the player as origin. Slots are sorted by absolute normalized vertical displacement plus 0.4 times absolute normalized horizontal displacement. Missing slots are zero-filled, including the validity flag. The MLP has layers of 46, 128, 64 and 3 units. Output order is left, neutral, right.

Both local recordings are 720 × 1576 pixels. Their measured playable rectangle is (0, 180, 720, 1363). The user marks the actual rectangle on the phone. After setup, **Lab settings → Save last measured device profile** exports that geometry for `neuro-desktop --profile` or `neuro-trainer train --profile`. The export records the current logical display and its rotation. Physical panel size and system override size require device discovery.

At the existing labeled 5-second frame in each video, the revised detector matched 2/2 players with center errors of 0.71 and 0.50 pixels. It matched 10 of 12 labeled platforms among 13 predictions at an intersection-over-union threshold of 0.5. These are two development fixtures. Neither has a labeled enemy. Enemy detection accuracy and hitbox error remain unmeasured.

The recordings show scrolling, blue and orange platforms, the yellow-green player and black enemies. Gold coins can pass the original yellow color threshold. The revised segmenter distinguishes their red/green balance and ignores detached feet as player candidates. The user confirmed fatal head contact from underneath and a bounce, removal and bonus after a successful stomp. Side contacts, score increment, enemy motion and exact bounce velocity still require measurement.

| Recording | Gravity estimate (px/s²) | Arc interquartile range | Training / held-out arcs | Median held-out vertical RMSE |
|---|---:|---:|---:|---:|
| First, 41.5 s | 3035 | 2588–3097 | 24 / 8 | 24.4 px |
| Second, 80.7 s | 3047 | 2807–3098 | 58 / 19 | 12.3 px |

These fits use camera-corrected player tracks and a 12 Hz resampling of the recordings. The bundled model trained at 1800 px/s². Its real-game flight predictions require validation. The existing recordings do not establish press duration, horizontal acceleration or touch latency.

```powershell
$videos = @(Get-ChildItem -Filter *.mp4 | Sort-Object Name)
.\target\release\neuro-trainer.exe score-frames $videos[0].FullName --recording 1
.\target\release\neuro-trainer.exe analyze $videos[0].FullName | Set-Content -Encoding ascii datasets/observations.csv
.\target\release\neuro-trainer.exe fit-recording datasets/observations.csv
```

For synchronized touch measurements, choose **Lab settings → Open game for touch calibration**, enter a permitted offline round, keep the phone still, and tap **◎**. Each batch lasts up to two minutes. It starts with neutral observation, then requests bounded left/right trials between 25 and 500 ms away from the edges. After stopping, choose **Save latest calibration CSV**. The fitting command compares candidate response models on held-out, synchronized trajectories. An insufficient-samples message means the available trials could not support a fit.

```powershell
.\target\release\neuro-trainer.exe fit-controls datasets/neuroplay-controls.csv --profile recordings-720-v1
```

## Checks and remaining device work

Workspace tests cover coordinate mapping, swept enemy and platform contact, deterministic replay, checkpoint restoration across guided warmup, model parity, detection and camera-corrected fits. The JVM JNI harness exercises the exported model, fixed observations, assisted decisions and direct-buffer bounds. Android unit tests exercise the training latency convention and camera tracking. APK assembly targets arm64-v8a and uses the local debug key.

```powershell
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked --offline -j 2 -- -D warnings
cargo test --workspace --locked --offline -j 2
cargo build --release --locked --offline -j 2 -p neuro-android
javac -d .local tests/jni/Native.java
java -cp .local lab.neuroplay.Native target/release/neuro_android.dll android/app/src/main/assets/practice-policy.json
.\scripts\Build-Android.ps1 -Offline -DirectLink
apksigner verify --verbose android/app/build/outputs/apk/debug/app-debug.apk
```

Formatting, Clippy, all 14 Rust unit tests, the JNI harness, APK assembly and all 4 Android JVM unit tests passed. The build used Gradle 8.9 tasks `:app:assembleDebug` and `:app:testDebugUnitTest`.

No authorized physical device appeared in `adb devices -l`. Live gesture delivery, behavior when interrupted, sustained touch, viewport mapping, inference latency and actual Dude Jump results remain unverified. Diagnostic preview currently shows detected boxes and processing time. Reliable score/game-over recognition, live trajectory overlays and a real-game performance benchmark remain outstanding.
