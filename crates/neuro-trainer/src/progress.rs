//! Session controls, restart metadata and the foreground checkpoint protocol.
use super::*;
use serde_json::json;
use std::time::{SystemTime, UNIX_EPOCH};

const ALGORITHM: &str = "neuroplay-double-dqn-sgd-v1";
const EXTENDED_ALGORITHM: &str = "neuroplay-double-dqn-extended-v1";

fn algorithm(extended: bool) -> &'static str {
    if extended {
        EXTENDED_ALGORITHM
    } else {
        ALGORITHM
    }
}

#[derive(Default, clap::Args)]
pub(super) struct Options {
    /// Wall-clock limit for this invocation, overriding session_minutes.
    #[arg(long)]
    pub duration_seconds: Option<u64>,
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    checkpoint_interval_seconds: Option<u64>,
    /// Also evaluate and save at this interval. Always evaluate at exit.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub eval_interval_seconds: Option<u64>,
    /// CPU minibatch forward workers. More than one requires the parallel feature.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=256))]
    workers: Option<u32>,
    /// Skip local duty and rate sleeps for this invocation only.
    #[arg(long)]
    pub unpaced: bool,
    #[arg(long)]
    run_id: Option<String>,
    #[arg(long)]
    session_id: Option<String>,
    #[arg(long)]
    git_revision: Option<String>,
    /// Colab bridge only. Publish immutable snapshots and wait for "queued" on stdin.
    #[arg(long)]
    stream_checkpoints: bool,
}
#[derive(Default, Serialize, Deserialize)]
pub(super) struct Progress {
    identity: Option<Identity>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub bonus: f64,
    pub episodes: u64,
    pub completed_return: f64,
    pub episode_return: f64,
    pub imitation_updates: u64,
    seconds: f64,
    evaluation: Option<f32>,
}
#[derive(Serialize, Deserialize)]
struct Identity {
    algorithm: String,
    dimensions: [usize; 4],
    observation_schema: u32,
    seed: u64,
    run_id: String,
    git_revision: Option<String>,
}
fn is_zero(x: &f64) -> bool {
    *x == 0.
}
impl Progress {
    pub fn new(seed: u64, extended: bool) -> Self {
        Self {
            identity: Some(Identity {
                algorithm: algorithm(extended).into(),
                dimensions: neuro_ml::DIMS,
                observation_schema: neuro_core::SCHEMA,
                seed,
                run_id: "local".into(),
                git_revision: None,
            }),
            ..Default::default()
        }
    }
    pub fn compatible(&self, extended: bool) -> bool {
        self.identity.as_ref().is_none_or(|id| {
            (id.algorithm == algorithm(extended) || id.algorithm == ALGORITHM && extended)
                && id.dimensions == neuro_ml::DIMS
                && id.observation_schema == neuro_core::SCHEMA
        }) && self.seconds >= 0.
    }
}
pub(super) fn describe(s: &State) -> serde_json::Value {
    let matches = |mut expected: Settings| {
        expected.backend = "cpu".into();
        expected.checkpoint_interval_seconds = s.cfg.checkpoint_interval_seconds;
        let rate = if expected.learning_rate == 0. {
            0.001
        } else {
            expected.learning_rate
        };
        s.cfg == expected && s.net.rate == rate && s.net.gamma == 0.99
    };
    let mut info = json!({"gentle_cpu":matches(Settings::gentle()),
        "schema":s.schema, "steps":s.steps,"updates":s.net.updates,
        "progress":s.progress, "config":s.cfg, "best":s.best,
        "recording_defaults":s.profile == Profile::recording() && s.env.physics == Physics::default(),
        "rate":s.net.rate, "gamma":s.net.gamma});
    if s.env.course.is_some() {
        info["varied"] = true.into();
    }
    if matches(Settings::improved()) {
        info["improved_cpu"] = true.into();
    }
    if s.env.challenge() {
        info["challenge"] = true.into();
    }
    info
}
impl Options {
    pub fn apply(&self, s: &mut State) -> Result<()> {
        if let Some(interval) = self.checkpoint_interval_seconds {
            s.cfg.checkpoint_interval_seconds = interval;
        }
        if let Some(run) = &self.run_id {
            let id = s
                .progress
                .identity
                .as_mut()
                .ok_or("legacy checkpoint has no run identity")?;
            if s.steps > 0 && id.run_id != *run {
                return Err("wrong run ID".into());
            }
            id.run_id.clone_from(run);
        }
        if let Some(revision) = &self.git_revision {
            let identity = s.progress.identity.as_mut().ok_or("missing identity")?;
            if s.steps > 0
                && identity
                    .git_revision
                    .as_ref()
                    .is_some_and(|saved| saved != revision)
            {
                return Err("wrong Git revision".into());
            }
            identity.git_revision = Some(revision.clone());
        }
        if self.workers.is_some() && s.cfg.backend != "cpu" && cfg!(feature = "vulkan") {
            return Err("choose --backend cpu for CPU workers".into());
        }
        s.batch.workers(self.workers.unwrap_or(1) as usize)?;
        Ok(())
    }
}
fn timestamp() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

pub(super) struct Log<'a> {
    dir: &'a Path,
    file: fs::File,
    pub options: Options,
    pub start: Instant,
    last: Instant,
    initial_steps: u64,
    initial_time: f64,
    initial_cpu: f64,
    session_id: String,
    sequence: u64,
}
impl<'a> Log<'a> {
    pub fn open(dir: &'a Path, state: &State, options: Options) -> Result<Self> {
        let file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("metrics.jsonl"))?;
        let session_id = options
            .session_id
            .clone()
            .unwrap_or_else(|| format!("{}-{}", timestamp(), std::process::id()));
        let start = Instant::now();
        Ok(Self {
            dir,
            file,
            options,
            start,
            last: start,
            initial_steps: state.steps,
            initial_time: state.progress.seconds,
            initial_cpu: os::usage().1,
            session_id,
            sequence: 0,
        })
    }
    pub fn due(&self) -> bool {
        self.last.elapsed() >= Duration::from_secs(10)
    }
    pub fn record(
        &mut self,
        s: &mut State,
        loss: Option<f32>,
        peak: u64,
        status: &str,
        evaluate: bool,
    ) -> Result<Option<f32>> {
        let checkpoint = status != "progress";
        let evaluation = evaluate.then(|| {
            evaluation(
                s,
                Controller::Network,
                EvalOptions {
                    first_seed: 100,
                    episodes: if s.env.challenge() { 16 } else { 3 },
                    decisions: 300,
                    visible_only: s.cfg.landing_demonstrations,
                    challenge: s.env.challenge(),
                },
            )
        });
        let score = evaluation.as_ref().map(|e| e.mean_return);
        if loss.is_some_and(|x| !x.is_finite()) || score.is_some_and(|x| !x.is_finite()) {
            return Err("non-finite training metric".into());
        }
        let improved = score.is_some_and(|v| s.best.is_none_or(|b| v > b));
        let seconds = self.start.elapsed().as_secs_f64();
        s.progress.seconds = self.initial_time + seconds;
        s.progress.evaluation = score;
        self.sequence += 1;
        let mut snapshot = None;
        let mut save_seconds = None;
        if checkpoint {
            let begin = Instant::now();
            if !s.net.online.valid() || !s.net.target.valid() || !s.net.optimizer_valid() {
                return Err("invalid learner state".into());
            }
            if improved {
                s.best = score;
                save(s, &self.dir.join("best.json"))?;
            }
            let latest = self.dir.join("latest.json");
            save(s, &latest)?;
            if self.options.stream_checkpoints {
                let name = format!("snapshot-{}.json", self.sequence);
                fs::hard_link(latest, self.dir.join(&name))?;
                snapshot = Some(name);
            }
            save_seconds = Some(begin.elapsed().as_secs_f64());
        }
        let elapsed = self.start.elapsed().as_secs_f64();
        let (rss, cpu) = os::usage();
        let p = &s.progress;
        let row = json!({
            "timestamp_ms":timestamp(), "run_id":p.identity.as_ref().map(|i| &i.run_id),
            "session_id":self.session_id, "sequence":self.sequence,
            "steps":s.steps, "updates":s.net.updates, "imitation_updates":p.imitation_updates,
            "elapsed_seconds":elapsed,"cumulative_seconds":p.seconds,
            "steps_per_second":(s.steps-self.initial_steps) as f64/elapsed,
            "episodes":p.episodes,"mean_episode_return":(p.episodes>0).then(||p.completed_return/p.episodes as f64),
            "evaluation":score,"evaluation_details":evaluation,"loss":loss,
            "epsilon":(!(s.cfg.guided_warmup && s.steps<s.cfg.warmup_steps)).then(||s.epsilon()),
            "expert_mix":(s.cfg.expert_mix > 0. && s.steps >= s.cfg.warmup_steps).then(||s.expert_mix()),
            "reward_totals_progress_landing_stomp_failure":s.reward_totals,
            "bonus_return":p.bonus,"varied":s.env.course.is_some(),"challenge":s.env.challenge(),
            "cpu_percent_one_core":100.*(cpu-self.initial_cpu)/elapsed,
            "peak_sampled_rss_mb":peak.max(rss) as f64/1048576.,
            "checkpoint":status, "save_seconds":save_seconds,"snapshot":snapshot,
            "improved":improved, "workers":self.options.workers.unwrap_or(1)
        });
        writeln!(self.file, "{row}")?;
        self.file.flush()?;
        if self.options.stream_checkpoints || self.options.run_id.is_some() {
            println!("{row}");
            std::io::stdout().flush()?;
        }
        if snapshot.is_some() {
            let mut ack = String::new();
            std::io::stdin().read_line(&mut ack)?;
            if ack.trim() != "queued" {
                return Err("checkpoint bridge disconnected".into());
            }
        }
        self.last = Instant::now();
        Ok(score)
    }
}
