#[cfg(feature = "vulkan")]
mod gpu;
#[cfg(not(feature = "vulkan"))]
mod gpu {
    pub enum Gpu {}
}
mod labels;
mod progress;
mod recording;
mod response;
use clap::{Parser, Subcommand};
use neuro_core::{Action, Profile, Seed};
use neuro_ml::{Learner, Transition};
use neuro_simulator::{Env, Physics};
use progress::{Options, Progress};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}
#[derive(Subcommand)]
enum Cmd {
    ScoreFrames {
        video: PathBuf,
        #[arg(long, value_parser=clap::value_parser!(u32).range(1..=2))]
        recording: u32,
    },
    FitControls {
        samples: PathBuf,
        #[arg(long)]
        profile: String,
    },
    FitRecording {
        tracks: PathBuf,
        #[arg(long, default_value = "recordings-720-v1")]
        profile: String,
    },
    Benchmark {
        #[arg(long, default_value = "benchmarks/local")]
        dir: PathBuf,
    },
    /// Validate a checkpoint with the same loader used for resume.
    Inspect {
        #[arg(long)]
        checkpoint: PathBuf,
    },
    Train {
        /// Include wider horizontal gaps and enemies near approach lanes.
        #[arg(long)]
        challenge: bool,
        /// Opt in to procedurally varied platforms and pickups.
        #[arg(long)]
        varied: bool,
        #[command(flatten)]
        options: Options,
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long)]
        physics: Option<PathBuf>,
        #[arg(long)]
        backend: Option<String>,
        #[arg(long, default_value = "gentle")]
        preset: String,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        steps: Option<u64>,
        #[arg(long, default_value = "models")]
        dir: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    Resume {
        #[command(flatten)]
        options: Options,
        /// Explicit source. Defaults to DIR/latest.json.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        #[arg(long, default_value = "models")]
        dir: PathBuf,
        #[arg(long)]
        steps: Option<u64>,
        /// Apply pacing limits to this checkpoint and track the best simulated practice policy.
        #[arg(long)]
        resources: Option<PathBuf>,
    },
    Smoke {
        #[arg(long, default_value = "models/smoke")]
        dir: PathBuf,
    },
    Evaluate {
        /// Use the trained course or override its challenge switch for comparison.
        #[arg(long, value_enum, default_value_t = EvaluationCourse::Training)]
        course: EvaluationCourse,
        #[arg(long, default_value = "models/latest.json")]
        checkpoint: PathBuf,
        #[arg(long, default_value_t = 100)]
        first_seed: u64,
        #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..=1000))]
        episodes: u32,
        #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u32).range(1..=10000))]
        decisions: u32,
        /// Limit neural and assisted observations to objects intersecting the viewport.
        #[arg(long)]
        visible_only: bool,
    },
    Export {
        #[arg(long, default_value = "models/best.json")]
        checkpoint: PathBuf,
        #[arg(long, default_value = "models/policy.json")]
        output: PathBuf,
    },
    /// Verify a bundled policy using the Android importer's default profile and calibration.
    VerifyPhonePolicy { policy: PathBuf },
    Calibrate {
        arcs: PathBuf,
        #[arg(long)]
        profile: String,
    },
    Analyze {
        video: PathBuf,
        #[arg(long, default_value = "configs/recording.json")]
        profile: PathBuf,
    },
}
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    version: u32,
    // Absent in older checkpoints, which resume their original exploration schedule.
    #[serde(default)]
    guided_warmup: bool,
    #[serde(default)]
    landing_demonstrations: bool,
    // Everything below is opt-in. Absent or zero reproduces the original learner.
    /// Adam instead of plain SGD. CPU backend only.
    #[serde(default)]
    adam: bool,
    /// Learning rate. Zero keeps the original 0.001.
    #[serde(default)]
    learning_rate: f32,
    /// Polyak target coefficient. Zero keeps the hard copy every 100 updates.
    #[serde(default)]
    target_tau: f32,
    /// Label every visited state with the lookahead controller's action (DAgger).
    #[serde(default)]
    expert_labels: bool,
    /// Weight of the large-margin loss on labelled states during Q-learning (DQfD).
    #[serde(default)]
    expert_weight: f32,
    /// Probability of executing the expert action right after warmup. Decays linearly to
    /// zero over `expert_mix_steps`.
    #[serde(default)]
    expert_mix: f32,
    #[serde(default)]
    expert_mix_steps: u64,
    /// Starting epsilon after warmup. Zero keeps the original 0.25.
    #[serde(default)]
    epsilon_start: f32,
    /// Train through the same landing assist the phone runs: the environment executes
    /// `guide(observation, proposal)` and the replay stores the network's proposal.
    #[serde(default)]
    shielded: bool,
    /// Multi-step return length. Zero or one keeps the one-step target.
    #[serde(default)]
    n_step: u32,
    backend: String,
    batch_size: usize,
    replay_capacity: usize,
    warmup_steps: u64,
    train_every_steps: u64,
    max_steps_per_second: u32,
    compute_duty_cycle: f64,
    checkpoint_interval_seconds: u64,
    session_minutes: u32,
    memory_budget_mb: u64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResourceLimits {
    max_steps_per_second: u32,
    compute_duty_cycle: f64,
    checkpoint_interval_seconds: u64,
    session_minutes: u32,
    memory_budget_mb: u64,
}
impl Settings {
    fn extended(&self) -> bool {
        self.adam || self.target_tau > 0. || self.expert_weight > 0. || self.n_step > 1
    }
    fn gentle() -> Self {
        serde_json::from_str(include_str!("../../../configs/gentle.json")).unwrap()
    }
    fn improved() -> Self {
        serde_json::from_str(include_str!("../../../configs/improved.json")).unwrap()
    }
    fn check(&self) -> Result<()> {
        if self.version != 1
            || !matches!(self.backend.as_str(), "auto" | "cpu" | "vulkan")
            || self.batch_size == 0
            || self.batch_size > 1024
            || self.replay_capacity < self.batch_size
            || self.replay_capacity > 1_000_000
            || self.train_every_steps == 0
            || self.max_steps_per_second == 0
            || !(0.001..=1.).contains(&self.compute_duty_cycle)
            || self.session_minutes == 0
            || self.memory_budget_mb == 0
            || self.checkpoint_interval_seconds == 0
            || !(0.0..=0.1).contains(&self.learning_rate)
            || !(0.0..=1.).contains(&self.target_tau)
            || !(0.0..=100.).contains(&self.expert_weight)
            || !(0.0..=1.).contains(&self.expert_mix)
            || !(0.0..=1.).contains(&self.epsilon_start)
            || (self.expert_weight > 0. || self.expert_mix > 0.) && !self.expert_labels
            || self.expert_mix > 0. && self.expert_mix_steps == 0
            || self.n_step > 16
            || self.extended() && self.backend == "vulkan"
        {
            return Err(
                "invalid configuration or unavailable backend (backends: auto, cpu, vulkan)".into(),
            );
        }
        Ok(())
    }
}
#[derive(Serialize, Deserialize)]
struct State {
    #[serde(default)]
    progress: Progress,
    #[serde(skip)]
    batch: neuro_ml::Batch,
    #[serde(default)]
    reward_totals: [f64; 4],
    schema: u32,
    cfg: Settings,
    profile: Profile,
    net: Learner,
    rng: Seed,
    env: Env,
    replay: Vec<Transition>,
    steps: u64,
    best: Option<f32>,
}
impl State {
    fn new(cfg: Settings, seed: u64) -> Self {
        let mut rng = Seed(seed);
        let profile = Profile::recording();
        let env = Env::new(&profile, Physics::default(), rng.draw());
        let mut net = Learner::new(&mut rng);
        if cfg.learning_rate > 0. {
            net.rate = cfg.learning_rate;
        }
        net.tau = cfg.target_tau;
        net.expert_weight = cfg.expert_weight;
        net.adam = cfg.adam.then(Default::default);
        net.nstep = cfg.n_step as usize;
        Self {
            progress: Progress::new(seed, net.extended()),
            batch: Default::default(),
            reward_totals: [0.; 4],
            schema: 1,
            cfg,
            profile,
            net,
            rng,
            env,
            replay: vec![],
            steps: 0,
            best: None,
        }
    }
    fn epsilon(&self) -> f32 {
        if self.cfg.guided_warmup {
            let since_warmup = self.steps.saturating_sub(self.cfg.warmup_steps);
            let start = if self.cfg.epsilon_start > 0. {
                self.cfg.epsilon_start
            } else {
                0.25
            };
            (start - since_warmup as f32 / 100_000.).max(0.05)
        } else {
            (1. - self.steps as f32 / 100_000.).max(0.05)
        }
    }
    /// Probability of executing the expert action instead of the network's.
    fn expert_mix(&self) -> f32 {
        if !self.cfg.expert_labels || self.cfg.expert_mix_steps == 0 {
            return 0.;
        }
        let since = self.steps.saturating_sub(self.cfg.warmup_steps) as f32;
        (self.cfg.expert_mix * (1. - since / self.cfg.expert_mix_steps as f32)).max(0.)
    }
    fn advance(&mut self, gpu: Option<&mut gpu::Gpu>) -> Result<Option<f32>> {
        let x = self.env.observe(self.cfg.landing_demonstrations);
        let teaching = self.cfg.guided_warmup && self.steps < self.cfg.warmup_steps;
        let epsilon = self.epsilon();
        let teacher = || {
            if self.cfg.landing_demonstrations {
                self.env.guide(&x, Action::Neutral)
            } else {
                self.env.baseline()
            }
        };
        let expert = self.cfg.expert_labels.then(teacher);
        let mix = self.expert_mix();
        let action = if let (true, Some(e)) = (teaching, expert) {
            e
        } else if teaching {
            teacher()
        } else if let (Some(e), true) = (expert, mix > 0. && self.rng.unit() < mix) {
            e
        } else if self.rng.unit() < epsilon {
            Action::ALL[(self.rng.draw() % 3) as usize]
        } else {
            self.net.online.action(&x)
        };
        let executed = if self.cfg.shielded && !teaching {
            self.env.guide(&x, action)
        } else {
            action
        };
        let reward = self.env.step(executed);
        for (sum, v) in self.reward_totals.iter_mut().zip([
            reward.progress,
            reward.landing,
            reward.stomp,
            reward.failure,
        ]) {
            *sum += v as f64
        }
        // Short demonstrations cover more independent platform layouts during warmup.
        let limit = if teaching {
            96 * u64::from(self.env.physics.ticks)
        } else {
            7200
        };
        let truncated = self.env.elapsed >= limit && !self.env.done;
        let next = self.env.observe(self.cfg.landing_demonstrations);
        self.progress.bonus += reward.bonus as f64;
        self.progress.episode_return += reward.total() as f64;
        if self.replay.len() < self.cfg.replay_capacity {
            self.replay.push(Transition {
                x: x.to_vec(),
                next: next.to_vec(),
                action,
                reward: reward.total(),
                terminal: self.env.done,
                truncated,
                expert,
            });
        } else {
            let slot = &mut self.replay[(self.steps % self.cfg.replay_capacity as u64) as usize];
            slot.x.copy_from_slice(&x);
            slot.next.copy_from_slice(&next);
            slot.action = action;
            slot.reward = reward.total();
            slot.terminal = self.env.done;
            slot.truncated = truncated;
            slot.expert = expert;
        }
        self.steps += 1;
        if self.env.done || truncated {
            self.progress.episodes += 1;
            self.progress.completed_return += std::mem::take(&mut self.progress.episode_return);
            self.env = Env::with_challenge(
                &self.profile,
                self.env.physics.clone(),
                self.rng.draw(),
                self.env.course.is_some(),
                self.env.challenge(),
            )
        }
        if teaching {
            if self.replay.len() >= self.cfg.batch_size {
                self.progress.imitation_updates += 1;
                self.net
                    .online
                    .imitate(&self.replay, self.cfg.batch_size, &mut self.rng);
            }
            if self.steps == self.cfg.warmup_steps {
                self.net.target = self.net.online.clone();
            }
            return Ok(None);
        }
        if self.steps >= self.cfg.warmup_steps
            && self.replay.len() >= self.cfg.batch_size
            && self.steps.is_multiple_of(self.cfg.train_every_steps)
        {
            return Ok(Some(match gpu {
                #[cfg(not(feature = "vulkan"))]
                Some(g) => match *g {},
                #[cfg(feature = "vulkan")]
                Some(g) => g.optimize(&mut self.net, &self.replay, &mut self.rng)?,
                None => {
                    self.batch.head = (self.steps % self.cfg.replay_capacity as u64) as usize;
                    self.net.optimize_batch(
                        &self.replay,
                        self.cfg.batch_size,
                        &mut self.rng,
                        &mut self.batch,
                    )
                }
            }));
        }
        Ok(None)
    }
}
fn load(path: &Path) -> Result<State> {
    let s: State = serde_json::from_reader(BufReader::new(fs::File::open(path)?))?;
    s.cfg.check()?;
    if s.schema != 1
        || !s.progress.compatible(s.net.extended())
        || !s.net.optimizer_valid()
        || s.cfg.adam != s.net.adam.is_some()
        || s.cfg.n_step as usize != s.net.nstep
        || s.cfg.target_tau != s.net.tau
        || s.cfg.expert_weight != s.net.expert_weight
        || !s.profile.valid()
        || !s.env.physics.valid()
        || s.env.platforms.is_empty()
        || !s.net.online.valid()
        || !s.net.target.valid()
        || s.replay.len() as u64 != s.steps.min(s.cfg.replay_capacity as u64)
        || s.replay
            .iter()
            .any(|r| r.x.len() != neuro_core::FEATURES || r.next.len() != neuro_core::FEATURES)
    {
        return Err("incompatible checkpoint".into());
    }
    Ok(s)
}
fn atomic(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<&mut fs::File>) -> Result<()>,
) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
    {
        let mut w = BufWriter::new(tmp.as_file_mut());
        write(&mut w)?;
        w.flush()?
    }
    tmp.as_file().sync_all()?;
    tmp.persist(path)?;
    Ok(())
}
fn save(s: &State, path: &Path) -> Result<()> {
    atomic(path, |w| Ok(serde_json::to_writer(w, s)?))
}
#[derive(Copy, Clone)]
enum Controller {
    Network,
    Assisted,
    Baseline,
}
#[derive(Clone, Copy, clap::ValueEnum)]
enum EvaluationCourse {
    Training,
    Standard,
    Challenge,
}
#[derive(Default, Serialize)]
struct Evaluation {
    mean_return: f32,
    mean_upward_viewports: f32,
    mean_decisions: f32,
    mean_stomp_points: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    course_totals: Option<neuro_simulator::Course>,
    survived_to_limit: u32,
    falls: u32,
    enemy_deaths: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    survived_300_decisions: Option<u32>,
    /// Network controller only: share of decisions that match the lookahead controller
    /// on the states the network itself visits.
    #[serde(skip_serializing_if = "Option::is_none")]
    agreement_with_baseline: Option<f32>,
}
fn evaluation(s: &State, controller: Controller, options: EvalOptions) -> Evaluation {
    let EvalOptions {
        first_seed,
        episodes,
        decisions,
        visible_only,
        challenge,
    } = options;
    let mut result = Evaluation::default();
    let mut actions = 0u64;
    let mut agreed = 0u64;
    for offset in 0..episodes {
        let seed = first_seed.wrapping_add(offset as u64);
        let mut env = Env::with_challenge(
            &s.profile,
            s.env.physics.clone(),
            seed,
            s.env.course.is_some(),
            challenge,
        );
        let start_y = env.player.y;
        let mut highest = start_y;
        for _ in 0..decisions {
            let action = match controller {
                Controller::Baseline => env.baseline(),
                Controller::Network => {
                    let action = s.net.online.action(&env.observe(visible_only));
                    agreed += u64::from(action == env.baseline());
                    action
                }
                Controller::Assisted => {
                    let observation = env.observe(visible_only);
                    env.guide(&observation, s.net.online.action(&observation))
                }
            };
            let reward = env.step(action);
            result.mean_return += reward.total();
            actions += 1;
            highest = highest.min(env.player.y);
            if let Some(reason) = reward.termination {
                match reason {
                    neuro_simulator::Termination::Fall => result.falls += 1,
                    neuro_simulator::Termination::Enemy => result.enemy_deaths += 1,
                }
                break;
            }
        }
        result.mean_upward_viewports += (start_y - highest) / env.height;
        result.survived_to_limit += u32::from(!env.done);
        result.mean_stomp_points += env.score as f32;
        if let Some(c) = env.course {
            let totals = result.course_totals.get_or_insert_default();
            totals.coins += c.coins;
            totals.springs += c.springs;
            totals.jetpacks += c.jetpacks;
            totals.gold += c.gold;
            totals.broken += c.broken;
        }
    }
    result.mean_upward_viewports /= episodes as f32;
    result.mean_return /= episodes as f32;
    result.mean_decisions = actions as f32 / episodes as f32;
    result.mean_stomp_points /= episodes as f32;
    result.survived_300_decisions = (decisions == 300).then_some(result.survived_to_limit);
    result.agreement_with_baseline =
        matches!(controller, Controller::Network).then(|| agreed as f32 / actions.max(1) as f32);
    result
}
#[derive(Clone, Copy)]
struct EvalOptions {
    first_seed: u64,
    episodes: u32,
    decisions: u32,
    visible_only: bool,
    challenge: bool,
}
static STOP: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
mod os {
    use super::*;
    #[repr(C)]
    #[derive(Default)]
    struct Mem {
        size: u32,
        faults: u32,
        peak: usize,
        rss: usize,
        other: [usize; 6],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn SetPriorityClass(p: isize, class: u32) -> i32;
        fn SetConsoleCtrlHandler(f: extern "system" fn(u32) -> i32, add: i32) -> i32;
        fn GetProcessTimes(p: isize, c: *mut u64, e: *mut u64, k: *mut u64, u: *mut u64) -> i32;
        fn K32GetProcessMemoryInfo(p: isize, m: *mut Mem, n: u32) -> i32;
    }
    extern "system" fn ctrl(code: u32) -> i32 {
        if code <= 1 {
            STOP.store(true, Ordering::SeqCst);
            1
        } else {
            0
        }
    }
    pub fn setup() {
        unsafe {
            SetPriorityClass(GetCurrentProcess(), 0x4000);
            SetConsoleCtrlHandler(ctrl, 1);
        }
    }
    pub fn usage() -> (u64, f64) {
        let mut m = Mem {
            size: std::mem::size_of::<Mem>() as u32,
            ..Default::default()
        };
        let (mut c, mut e, mut k, mut u) = (0, 0, 0, 0);
        unsafe {
            let p = GetCurrentProcess();
            K32GetProcessMemoryInfo(p, &mut m, m.size);
            GetProcessTimes(p, &mut c, &mut e, &mut k, &mut u)
        };
        (m.rss as u64, (k + u) as f64 / 1e7)
    }
}
#[cfg(not(windows))]
mod os {
    #[cfg(target_os = "linux")]
    pub fn setup() {
        extern "C" fn stop(_: libc::c_int) {
            super::STOP.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        for sig in [libc::SIGINT, libc::SIGTERM] {
            // The handler only sets a flag. Serialization happens in the session loop.
            let old = unsafe { libc::signal(sig, stop as *const () as libc::sighandler_t) };
            assert_ne!(old, libc::SIG_ERR, "unable to register signal handler");
        }
    }
    #[cfg(not(target_os = "linux"))]
    pub fn setup() {}
    pub fn usage() -> (u64, f64) {
        let rss = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmRSS:"))
                    .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
            })
            .unwrap_or(0)
            * 1024;
        #[cfg(target_os = "linux")]
        {
            let mut ts = std::mem::MaybeUninit::uninit();
            if unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, ts.as_mut_ptr()) } == 0
            {
                let ts = unsafe { ts.assume_init() };
                return (rss, ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9);
            }
        }
        (rss, f64::NAN)
    }
}
// Fixed development seeds. Keep the separate 32000-series seeds for final evaluation.
fn practice_rank(s: &State) -> (u32, f32, f32) {
    let controller =
        if s.profile.id == Profile::recording().id && s.env.physics == Physics::default() {
            Controller::Assisted
        } else {
            Controller::Network
        };
    let e = evaluation(
        s,
        controller,
        EvalOptions {
            first_seed: 5000,
            episodes: 32,
            decisions: 1200,
            visible_only: true,
            challenge: s.env.challenge(),
        },
    );
    (
        e.survived_to_limit,
        e.mean_upward_viewports,
        e.mean_decisions,
    )
}
fn consider_practice(s: &State, path: &Path, best: &mut Option<(u32, f32, f32)>) -> Result<()> {
    let rank = practice_rank(s);
    if best.is_none_or(|previous| rank > previous) {
        save(s, path)?;
        *best = Some(rank);
    }
    Ok(())
}
fn session(
    dir: PathBuf,
    new: Option<State>,
    steps: Option<u64>,
    resources: Option<PathBuf>,
    checkpoint: Option<PathBuf>,
    options: Options,
) -> Result<()> {
    fs::create_dir_all(&dir)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join("session.lock"))?;
    lock.try_lock()?;
    let latest = dir.join("latest.json");
    if new.is_some() && latest.exists() {
        return Err("existing checkpoint: use resume or another directory".into());
    }
    if let Some(source) = &checkpoint {
        if latest.exists() && latest.canonicalize()? != source.canonicalize()? {
            return Err(
                "explicit checkpoint requires a fresh output directory or its own latest.json"
                    .into(),
            );
        }
    }
    let mut s = match new {
        Some(s) => s,
        None => load(checkpoint.as_deref().unwrap_or(&latest))?,
    };
    let select_practice = resources.is_some();
    if let Some(path) = resources {
        let limits: ResourceLimits = serde_json::from_slice(&fs::read(path)?)?;
        s.cfg.max_steps_per_second = limits.max_steps_per_second;
        s.cfg.compute_duty_cycle = limits.compute_duty_cycle;
        s.cfg.checkpoint_interval_seconds = limits.checkpoint_interval_seconds;
        s.cfg.session_minutes = limits.session_minutes;
        s.cfg.memory_budget_mb = limits.memory_budget_mb;
    }
    options.apply(&mut s)?;
    s.cfg.check()?;
    os::setup();
    // Adam, Polyak targets and the margin loss exist only in the CPU learner.
    let mut gpu = match s.cfg.backend.as_str() {
        _ if s.net.extended() => None,
        #[cfg(feature = "vulkan")]
        "auto" => benchmark(&s.cfg, &dir)?,
        #[cfg(not(feature = "vulkan"))]
        "vulkan" => return Err("rebuild with the vulkan feature".into()),
        #[cfg(feature = "vulkan")]
        "vulkan" => Some(gpu::Gpu::new(s.cfg.batch_size, s.net.gamma, s.net.rate)?),
        _ => None,
    };
    let backend = if gpu.is_some() { "vulkan" } else { "cpu" };
    eprintln!("Selected {backend}");
    if !latest.exists() {
        save(&s, &latest)?
    }
    let practice_path = dir.join("practice-best.json");
    let mut best_rank = None;
    if select_practice {
        if practice_path.exists() {
            best_rank = Some(practice_rank(&load(&practice_path)?));
        } else if dir.join("best.json").exists() {
            consider_practice(
                &load(&dir.join("best.json"))?,
                &practice_path,
                &mut best_rank,
            )?;
        }
        consider_practice(&s, &practice_path, &mut best_rank)?;
    }
    let duration = options
        .duration_seconds
        .unwrap_or(s.cfg.session_minutes as u64 * 60);
    let mut log = progress::Log::open(&dir, &s, options)?;
    let mut saved = log.start;
    let mut evaluated = log.start;
    let start = log.start;
    let initial = s.steps;
    let mut peak = 0;
    let cpu = os::usage().1;
    let mut loss = None;
    let stop_file = dir.join("STOP");
    let pause_file = dir.join("PAUSE");
    while !STOP.load(Ordering::SeqCst)
        && !stop_file.exists()
        && steps.is_none_or(|n| s.steps - initial < n)
        && start.elapsed().as_secs() < duration
    {
        let t = Instant::now();
        let (rss, _) = os::usage();
        peak = peak.max(rss);
        if rss > s.cfg.memory_budget_mb * 1024 * 1024 {
            eprintln!("Memory budget reached");
            break;
        }
        if pause_file.exists() {
            log.record(&mut s, loss, peak, "pause", false)?;
            while pause_file.exists()
                && !stop_file.exists()
                && !STOP.load(Ordering::Relaxed)
                && start.elapsed().as_secs() < duration
            {
                std::thread::sleep(Duration::from_millis(250))
            }
            continue;
        }
        if let Some(v) = s.advance(gpu.as_mut()).map_err(|e| {
            format!("optimization stopped; resume from the last completed checkpoint: {e}")
        })? {
            loss = Some(v)
        }
        let evaluate = log
            .options
            .eval_interval_seconds
            .is_some_and(|n| evaluated.elapsed().as_secs() >= n);
        let checkpoint_due = saved.elapsed().as_secs() >= s.cfg.checkpoint_interval_seconds;
        if checkpoint_due || evaluate {
            log.record(&mut s, loss, peak, "periodic", evaluate)?;
            if evaluate {
                evaluated = Instant::now();
            }
            if checkpoint_due {
                if select_practice {
                    consider_practice(&s, &practice_path, &mut best_rank)?;
                }
                saved = Instant::now();
            }
        } else if log.due() {
            log.record(&mut s, loss, peak, "progress", false)?;
        }
        if !log.options.unpaced {
            let work = t.elapsed();
            let period = (work.as_secs_f64() / s.cfg.compute_duty_cycle)
                .max(1. / s.cfg.max_steps_per_second as f64);
            std::thread::sleep(Duration::from_secs_f64(period).saturating_sub(work));
        }
    }
    let eval = log.record(&mut s, loss, peak, "final", true)?;
    let elapsed = start.elapsed().as_secs_f64();
    let pct = 100. * (os::usage().1 - cpu) / elapsed;
    if select_practice {
        consider_practice(&s, &practice_path, &mut best_rank)?;
    }
    let report = serde_json::json!({"reward_totals_progress_landing_stomp_failure":s.reward_totals,"backend":backend,"updates_total":s.net.updates,"steps":s.steps-initial,"seconds":elapsed,"steps_per_second":(s.steps-initial) as f64/elapsed,"peak_sampled_rss_mb":peak as f64/1048576.,"cpu_percent_one_core":pct,"last_loss":loss,"last_huber":if s.cfg.expert_weight > 0. {None} else {loss},"evaluation":eval,"temperature_c":null});
    println!("{report}");
    fs::write(dir.join("session.json"), report.to_string())?;
    Ok(())
}
fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::ScoreFrames { video, recording } => labels::score(video, recording as usize),
        Cmd::FitControls { samples, profile } => response::fit(samples, profile),
        Cmd::FitRecording { tracks, profile } => recording::calibrate(tracks, profile),
        Cmd::Benchmark { dir } => {
            fs::create_dir_all(&dir)?;
            os::setup();
            benchmark(&Settings::gentle(), &dir)?;
            Ok(())
        }
        Cmd::Inspect { checkpoint } => {
            let state = load(&checkpoint)?;
            println!("{}", progress::describe(&state));
            Ok(())
        }
        Cmd::Train {
            challenge,
            varied,
            options,
            profile,
            physics,
            backend,
            preset,
            config,
            steps,
            dir,
            seed,
        } => {
            let mut c = Settings::gentle();
            match preset.as_str() {
                "gentle" => (),
                "improved" => c = Settings::improved(),
                "balanced" => {
                    c.compute_duty_cycle = 0.4;
                    c.max_steps_per_second = 150
                }
                "custom" if config.is_some() => (),
                _ => return Err("unknown preset or missing custom config".into()),
            }
            if let Some(p) = config {
                c = serde_json::from_slice(&fs::read(p)?)?
            }
            if let Some(b) = backend {
                c.backend = b
            }
            c.check()?;
            let mut state = State::new(c, seed);
            if profile.is_some() || physics.is_some() {
                let p = match profile {
                    Some(p) => serde_json::from_slice(&fs::read(p)?)?,
                    None => state.profile.clone(),
                };
                let ph = match physics {
                    Some(p) => serde_json::from_slice(&fs::read(p)?)?,
                    None => Physics::default(),
                };
                if !p.valid() || !ph.valid() || p.viewport[2] < 64 || p.viewport[3] < 128 {
                    return Err("invalid profile or physics".into());
                }
                state.env = Env::new(&p, ph, state.rng.draw());
                state.profile = p
            }
            if varied || challenge {
                state.env = Env::with_challenge(
                    &state.profile,
                    state.env.physics.clone(),
                    state.rng.draw(),
                    varied,
                    challenge,
                );
            }
            session(dir, Some(state), steps, None, None, options)
        }
        Cmd::Resume {
            options,
            checkpoint,
            dir,
            steps,
            resources,
        } => session(dir, None, steps, resources, checkpoint, options),
        Cmd::Smoke { dir } => {
            let mut c = Settings::gentle();
            c.warmup_steps = 32;
            session(
                dir,
                Some(State::new(c, 42)),
                Some(96),
                None,
                None,
                Options::default(),
            )
        }
        Cmd::Evaluate {
            course,
            checkpoint,
            first_seed,
            episodes,
            decisions,
            visible_only,
        } => {
            let s = load(&checkpoint)?;
            let challenge = match course {
                EvaluationCourse::Training => s.env.challenge(),
                EvaluationCourse::Standard => false,
                EvaluationCourse::Challenge => true,
            };
            let options = EvalOptions {
                first_seed,
                episodes,
                decisions,
                visible_only,
                challenge,
            };
            let report = serde_json::json!({
                "first_seed": first_seed, "episodes": episodes,
                "decision_limit":decisions,
                "visible_only":visible_only,
                "challenge":challenge,
                "network": evaluation(&s, Controller::Network, options),
                "assisted": evaluation(&s, Controller::Assisted, options),
                "baseline": evaluation(&s, Controller::Baseline, EvalOptions { visible_only: false, ..options })
            });
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Cmd::VerifyPhonePolicy { policy } => {
            if fs::metadata(&policy)?.len() > 1_000_000
                || neuro_ml::import(&fs::read_to_string(policy)?, &Profile::recording().id)
                    .is_none()
            {
                return Err(
                    "expected an exported policy compatible with the bundled Android profile"
                        .into(),
                );
            }
            Ok(())
        }
        Cmd::Export { checkpoint, output } => {
            let s = load(&checkpoint)?;
            let calibration = serde_json::to_string(&s.env.physics)?;
            let id = if calibration == serde_json::to_string(&Physics::default())? {
                "provisional-v1"
            } else {
                &calibration
            };
            let artifact = neuro_ml::export_calibrated(&s.net.online, &s.profile.id, id)?;
            atomic(&output, |w| Ok(w.write_all(artifact.as_bytes())?))
        }
        Cmd::Calibrate { arcs, profile } => {
            let data = serde_json::from_slice::<Vec<Vec<neuro_physics::Point>>>(&fs::read(arcs)?)?;
            let fit = neuro_physics::fit(&data, profile)
                .ok_or("need four independent arcs with >=5 increasing timestamps each")?;
            println!("{}", serde_json::to_string_pretty(&fit)?);
            Ok(())
        }
        Cmd::Analyze { video, profile } => analyze(video, profile),
    }
}
fn analyze(video: PathBuf, profile: PathBuf) -> Result<()> {
    use neuro_vision::*;
    use std::process::{Command, Stdio};
    let p: Profile = serde_json::from_slice(&fs::read(profile)?)?;
    if !p.valid() {
        return Err("invalid profile".into());
    }
    let [w, h] = p.capture.map(|v| v as usize);
    let dims = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
        ])
        .arg(&video)
        .output()?;
    if String::from_utf8(dims.stdout)?.trim() != format!("{w},{h}") {
        return Err("capture dimensions differ from profile".into());
    }
    let mut child = Command::new("ffmpeg")
        .args(["-loglevel", "error", "-threads", "1", "-i"])
        .arg(video)
        .args([
            "-vf", "fps=12", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ])
        .stdout(Stdio::piped())
        .spawn()?;
    let mut pipe = child.stdout.take().unwrap();
    let mut bytes = vec![0; w * h * 3];
    let mut vision = Segmenter::default();
    let mut tracker = Tracker::default();
    let mut i = 0;
    let mut detection_time = Duration::ZERO;
    println!("seconds,id,class,x,y,width,height,vx,vy,observations");
    while pipe.read_exact(&mut bytes).is_ok() {
        let t = i as f64 / 12.;
        let before = Instant::now();
        let objects = vision
            .process(Frame {
                bytes: &bytes,
                width: w,
                height: h,
                row: w * 3,
                pixel: 3,
                crop: p.viewport.map(|v| v as usize),
            })
            .ok_or("invalid frame")?;
        detection_time += before.elapsed();
        tracker.update(objects, t, w as f64);
        for b in tracker.tracks.iter().filter(|b| b.last == t) {
            println!(
                "{t:.4},{},{:?},{},{},{},{},{:.1},{:.1},{}",
                b.id,
                b.kind,
                b.rect[0],
                b.rect[1],
                b.rect[2],
                b.rect[3],
                b.velocity[0],
                b.velocity[1],
                b.seen
            )
        }
        i += 1
    }
    if i > 0 {
        eprintln!(
            "{i} frames, {:.3} ms/frame in detector",
            detection_time.as_secs_f64() * 1000. / i as f64
        );
    }
    if !child.wait()?.success() {
        return Err("ffmpeg failed".into());
    }
    Ok(())
}

#[derive(Serialize)]
struct Timing {
    steps: u64,
    steps_per_second: f64,
    cpu_percent_one_core: f64,
    peak_sampled_rss_mb: f64,
}
fn trial(cfg: &Settings, mut device: Option<&mut gpu::Gpu>) -> Result<Timing> {
    let mut c = cfg.clone();
    c.guided_warmup = false;
    c.warmup_steps = c.batch_size as u64;
    let mut s = State::new(c, 633);
    let mut start = Instant::now();
    let mut cpu = os::usage().1;
    let mut peak = 0;
    let warm = cfg.batch_size as u64 + 8;
    let mut n = 0;
    while s.steps < warm || start.elapsed().as_secs() < 15 {
        if STOP.load(Ordering::SeqCst) {
            return Err("benchmark interrupted".into());
        }
        let t = Instant::now();
        s.advance(device.as_deref_mut())?;
        let (rss, _) = os::usage();
        if rss > cfg.memory_budget_mb * 1048576 {
            return Err("benchmark exceeded memory limit".into());
        }
        peak = peak.max(rss);
        let work = t.elapsed();
        let period =
            (work.as_secs_f64() / cfg.compute_duty_cycle).max(1. / cfg.max_steps_per_second as f64);
        std::thread::sleep(Duration::from_secs_f64(period).saturating_sub(work));
        if s.steps == warm {
            start = Instant::now();
            cpu = os::usage().1
        } else if s.steps > warm {
            n += 1
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    Ok(Timing {
        steps: n,
        steps_per_second: n as f64 / elapsed,
        cpu_percent_one_core: 100. * (os::usage().1 - cpu) / elapsed,
        peak_sampled_rss_mb: peak as f64 / 1048576.,
    })
}
#[cfg(feature = "vulkan")]
fn parity(g: &mut gpu::Gpu, batch: usize) -> Result<f32> {
    let mut cfg = Settings::gentle();
    cfg.guided_warmup = false;
    cfg.batch_size = batch;
    cfg.warmup_steps = u64::MAX;
    let mut s = State::new(cfg, 17);
    for _ in 0..batch * 2 {
        s.advance(None)?;
    }
    let mut cpu = Learner::new(&mut Seed(72));
    let mut gpu = Learner::new(&mut Seed(72));
    let mut a = Seed(555);
    let mut b = a;
    let mut err = 0f32;
    for _ in 0..4 {
        let l = cpu.optimize(&s.replay, batch, &mut a);
        let r = g.optimize(&mut gpu, &s.replay, &mut b)?;
        err = err.max((l - r).abs());
    }
    for (a, b) in cpu.online.weights.iter().zip(&gpu.online.weights) {
        err = err.max((a - b).abs())
    }
    if err > 0.0001 || !err.is_finite() {
        return Err(format!("CPU/GPU parity error {err}").into());
    }
    Ok(err)
}
#[cfg(not(feature = "vulkan"))]
fn benchmark(cfg: &Settings, dir: &Path) -> Result<Option<gpu::Gpu>> {
    let report = serde_json::json!({"cpu":trial(cfg,None)?, "selected":"cpu"});
    println!("{report}");
    atomic(&dir.join("benchmark.json"), |w| {
        Ok(serde_json::to_writer_pretty(w, &report)?)
    })?;
    Ok(None)
}
#[cfg(feature = "vulkan")]
fn benchmark(cfg: &Settings, dir: &Path) -> Result<Option<gpu::Gpu>> {
    let cpu = trial(cfg, None)?;
    let mut gpu = None;
    let mut gpu_stats = None;
    let mut adapter = None;
    let mut error = None;
    let mut parity_error = None;
    match (|| -> Result<_> {
        let mut device = gpu::Gpu::new(cfg.batch_size, 0.99, 0.001)?;
        adapter = Some(device.name.clone());
        parity_error = Some(parity(&mut device, cfg.batch_size)?);
        let timing = trial(cfg, Some(&mut device))?;
        Ok((device, timing))
    })() {
        Ok((device, timing)) => {
            if timing.steps_per_second > cpu.steps_per_second * 1.05
                || (timing.steps_per_second >= cpu.steps_per_second * 0.98
                    && timing.cpu_percent_one_core < cpu.cpu_percent_one_core * 0.8)
            {
                gpu = Some(device)
            }
            gpu_stats = Some(timing)
        }
        Err(e) => error = Some(e.to_string()),
    }
    let report = serde_json::json!({"cpu":cpu,"vulkan":gpu_stats,"adapter":adapter,"max_parity_error":parity_error,"gpu_error":error,"selected":if gpu.is_some(){"vulkan"}else{"cpu"},"temperature_c":null});
    println!("{report}");
    atomic(&dir.join("benchmark.json"), |w| {
        Ok(serde_json::to_writer_pretty(w, &report)?)
    })?;
    Ok(gpu)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resumed_optimizer_replays_identically() {
        let mut cfg = Settings::gentle();
        cfg.batch_size = 4;
        cfg.warmup_steps = 16;
        let mut s = State::new(cfg, 4);
        for _ in 0..12 {
            s.advance(None).unwrap();
        }
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("latest.json");
        save(&s, &file).unwrap();
        let mut loaded = load(&file).unwrap();
        for _ in 0..13 {
            s.advance(None).unwrap();
            loaded.advance(None).unwrap();
        }
        assert_eq!(
            serde_json::to_vec(&s).unwrap(),
            serde_json::to_vec(&loaded).unwrap()
        );
    }

    #[test]
    fn extended_learner_resumes_identically_and_stays_off_vulkan() {
        let mut cfg: Settings =
            serde_json::from_str(include_str!("../../../configs/improved.json")).unwrap();
        cfg.batch_size = 4;
        cfg.warmup_steps = 16;
        cfg.n_step = 3;
        cfg.expert_labels = true;
        cfg.expert_weight = 1.;
        cfg.expert_mix = 0.5;
        cfg.expert_mix_steps = 40;
        cfg.shielded = true;
        cfg.check().unwrap();
        let mut s = State::new(cfg.clone(), 9);
        assert!(s.net.extended() && s.net.adam.is_some());
        for _ in 0..40 {
            s.advance(None).unwrap();
        }
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("latest.json");
        save(&s, &file).unwrap();
        let mut loaded = load(&file).unwrap();
        for _ in 0..30 {
            s.advance(None).unwrap();
            loaded.advance(None).unwrap();
        }
        // Adam moments, labels and targets all survive the round trip.
        assert_eq!(
            serde_json::to_vec(&s).unwrap(),
            serde_json::to_vec(&loaded).unwrap()
        );
        assert!(s.net.adam.as_ref().is_some_and(|a| a.steps() > 0));
        assert!(s.replay.iter().all(|t| t.expert.is_some()));
        cfg.backend = "vulkan".into();
        assert!(cfg.check().is_err());
        cfg.backend = "cpu".into();
        cfg.expert_weight = 0.;
        cfg.expert_labels = false;
        assert!(cfg.check().is_err(), "expert_mix needs expert_labels");
    }

    #[test]
    fn rejects_incompatible_state_but_reads_legacy_metadata() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("test.json");
        let mut state = serde_json::to_value(State::new(Settings::gentle(), 42)).unwrap();
        state["progress"]["identity"]["dimensions"][0] = 99.into();
        fs::write(&path, state.to_string()).unwrap();
        assert!(load(&path).is_err());
        state.as_object_mut().unwrap().remove("progress");
        fs::write(&path, state.to_string()).unwrap();
        assert!(load(&path).is_ok());
        state["schema"] = 2.into();
        fs::write(&path, state.to_string()).unwrap();
        assert!(load(&path).is_err());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_batches_preserve_scalar_state_through_replay_wrap() {
        let mut cfg = Settings::gentle();
        cfg.batch_size = 4;
        cfg.warmup_steps = 8;
        cfg.replay_capacity = 12;
        let mut serial = State::new(cfg.clone(), 42);
        let mut parallel = State::new(cfg, 42);
        parallel.batch.workers(2).unwrap();
        for _ in 0..48 {
            assert_eq!(
                serial.advance(None).unwrap(),
                parallel.advance(None).unwrap()
            );
        }
        assert_eq!(
            serde_json::to_vec(&serial).unwrap(),
            serde_json::to_vec(&parallel).unwrap()
        );
    }

    #[test]
    fn session_limits_and_cooperative_stop_save_the_right_counter() {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Settings::gentle();
        cfg.backend = "cpu".into();
        let latest = dir.path().join("latest.json");
        let run = |state, seconds| {
            let mut opts = Options::default();
            opts.duration_seconds = Some(seconds);
            session(dir.path().into(), state, Some(4), None, None, opts).unwrap();
            load(&latest).unwrap().steps
        };
        assert_eq!(run(Some(State::new(cfg, 42)), 0), 0);
        assert_eq!(run(None, 30), 4);
        fs::write(dir.path().join("STOP"), "").unwrap();
        assert_eq!(run(None, 30), 4);
        assert!(dir.path().join("best.json").is_file());
    }
}
