use neuro_core::{Action, Seed, FEATURES, SCHEMA};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const DIMS: [usize; 4] = [46, 128, 64, 3];
pub const PARAMETERS: usize = 14467;
const OFF: [usize; 3] = [0, 47 * 128, 47 * 128 + 129 * 64];
#[derive(Clone, Serialize, Deserialize)]
pub struct Net {
    pub weights: Vec<f32>,
}
impl Net {
    pub fn new(seed: &mut Seed) -> Self {
        let mut weights = Vec::with_capacity(PARAMETERS);
        for layer in DIMS.windows(2) {
            let scale = (6. / layer[0] as f32).sqrt();
            for _ in 0..layer[1] {
                weights.extend((0..layer[0]).map(|_| (2. * seed.unit() - 1.) * scale));
                weights.push(0.)
            }
        }
        Self { weights }
    }
    fn layer(&self, i: usize, x: &[f32], out: &mut [f32]) {
        for (row, y) in self.weights[OFF[i]..].chunks_exact(x.len() + 1).zip(out) {
            let v = x
                .iter()
                .zip(row)
                .fold(row[x.len()], |sum, (a, b)| sum + a * b);
            *y = if i == 2 { v } else { v.max(0.) }
        }
    }
    fn forward(&self, x: &[f32], a: &mut [f32; 128], b: &mut [f32; 64]) -> [f32; 3] {
        let mut q = [0.; 3];
        self.layer(0, x, a);
        self.layer(1, a, b);
        self.layer(2, b, &mut q);
        q
    }
    fn backward(&self, x: &[f32], a: &[f32; 128], b: &[f32; 64], dq: [f32; 3], grad: &mut [f32]) {
        let mut db = [0.; 64];
        for (act, d) in dq.into_iter().enumerate().filter(|(_, d)| *d != 0.) {
            let row = OFF[2] + act * 65;
            grad[row + 64] += d;
            for j in 0..64 {
                grad[row + j] += d * b[j];
                db[j] += d * self.weights[row + j];
            }
        }
        let mut da = [0.; 128];
        for j in 0..64 {
            if b[j] > 0. {
                let row = OFF[1] + j * 129;
                grad[row + 128] += db[j];
                for i in 0..128 {
                    grad[row + i] += db[j] * a[i];
                    da[i] += db[j] * self.weights[row + i];
                }
            }
        }
        for i in 0..128 {
            if a[i] > 0. {
                let row = i * 47;
                grad[row + 46] += da[i];
                for (j, v) in x.iter().enumerate() {
                    grad[row + j] += da[i] * v;
                }
            }
        }
    }
    fn apply_gradient(&mut self, grad: &[f32], batch: usize, rate: f32) {
        let norm = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
        let scale = rate / (batch as f32).max(norm / 10.);
        for (w, g) in self.weights.iter_mut().zip(grad) {
            *w -= scale * g;
        }
    }
    fn apply_adam(&mut self, grad: &[f32], batch: usize, rate: f32, state: &mut Adam) {
        if state.m.len() != PARAMETERS {
            state.m = vec![0.; PARAMETERS];
            state.v = vec![0.; PARAMETERS];
        }
        // Same global-norm clip as SGD: the mean gradient never exceeds norm 10.
        let norm = grad.iter().map(|g| g * g).sum::<f32>().sqrt();
        let scale = 1. / (batch as f32).max(norm / 10.);
        state.t += 1;
        let (b1, b2) = (0.9f32, 0.999f32);
        let c1 = 1. - b1.powf(state.t as f32);
        let c2 = 1. - b2.powf(state.t as f32);
        for (((w, g), m), v) in self
            .weights
            .iter_mut()
            .zip(grad)
            .zip(&mut state.m)
            .zip(&mut state.v)
        {
            let g = g * scale;
            *m = b1 * *m + (1. - b1) * g;
            *v = b2 * *v + (1. - b2) * g * g;
            *w -= rate * (*m / c1) / ((*v / c2).sqrt() + 1e-8);
        }
    }
    /// Large-margin imitation from the simulator controller's warmup transitions.
    pub fn imitate(&mut self, demonstrations: &[Transition], batch: usize, seed: &mut Seed) {
        let mut grad = vec![0.; PARAMETERS];
        for _ in 0..batch {
            let demo = &demonstrations[(seed.draw() % demonstrations.len() as u64) as usize];
            let (mut a, mut b) = ([0.; 128], [0.; 64]);
            let q = self.forward(&demo.x, &mut a, &mut b);
            let expert = demo.action as usize;
            let mut competitors = q;
            competitors[expert] = f32::NEG_INFINITY;
            let rival = argmax(competitors);
            if q[expert] < q[rival] + 0.25 {
                let mut dq = [0.; 3];
                dq[expert] = -1.;
                dq[rival] = 1.;
                self.backward(&demo.x, &a, &b, dq, &mut grad);
            }
        }
        self.apply_gradient(&grad, batch, 0.025);
    }
    pub fn q(&self, x: &[f32; FEATURES]) -> [f32; 3] {
        self.forward(x, &mut [0.; 128], &mut [0.; 64])
    }
    pub fn action(&self, x: &[f32; FEATURES]) -> Action {
        Action::ALL[argmax(self.q(x))]
    }
    pub fn valid(&self) -> bool {
        self.weights.len() == PARAMETERS && self.weights.iter().all(|x| x.is_finite())
    }
}
fn argmax(q: [f32; 3]) -> usize {
    let mut i = 0;
    for j in 1..3 {
        if q[j] > q[i] {
            i = j
        }
    }
    i
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Transition {
    pub x: Vec<f32>,
    pub next: Vec<f32>,
    pub action: Action,
    pub reward: f32,
    pub terminal: bool,
    pub truncated: bool,
    /// Controller action for this state. Absent in older checkpoints.
    #[serde(default)]
    pub expert: Option<Action>,
}
/// Adam moments and update counter stored beside the network weights.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: u64,
}
impl Adam {
    /// Number of optimizer steps taken.
    pub fn steps(&self) -> u64 {
        self.t
    }
}
/// Large-margin imitation margin, in Q units.
const MARGIN: f32 = 0.25;
#[derive(Serialize, Deserialize)]
pub struct Learner {
    pub online: Net,
    pub target: Net,
    pub updates: u64,
    pub rate: f32,
    pub gamma: f32,
    /// Polyak coefficient. Zero keeps the legacy hard copy every 100 updates.
    #[serde(default)]
    pub tau: f32,
    /// Weight of the large-margin loss on transitions that carry an expert label.
    #[serde(default)]
    pub expert_weight: f32,
    /// Multi-step return length. Zero or one keeps the legacy one-step target.
    #[serde(default)]
    pub nstep: usize,
    /// Present when the Adam optimizer is selected. Absent means plain SGD.
    #[serde(default)]
    pub adam: Option<Adam>,
}
struct Sample {
    index: usize,
    a: [f32; 128],
    b: [f32; 64],
    q: [f32; 3],
    error: f32,
}
impl Default for Sample {
    fn default() -> Self {
        Self {
            index: 0,
            a: [0.; 128],
            b: [0.; 64],
            q: [0.; 3],
            error: 0.,
        }
    }
}
/// Transient CPU workspace. It contains no optimizer history.
#[derive(Default)]
pub struct Batch {
    /// Index of the replay slot written next (`steps % capacity`). Only multi-step
    /// returns read it, to stop at the newest transition of the chronological ring.
    pub head: usize,
    gradient: Vec<f32>,
    samples: Vec<Sample>,
    #[cfg(feature = "parallel")]
    pool: Option<rayon::ThreadPool>,
}
impl Batch {
    pub fn workers(&mut self, count: usize) -> Result<(), String> {
        if count == 0 {
            return Err("expected positive worker count".into());
        }
        #[cfg(feature = "parallel")]
        {
            self.pool = if count == 1 {
                None
            } else {
                Some(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(count)
                        .build()
                        .map_err(|e| e.to_string())?,
                )
            };
        }
        #[cfg(not(feature = "parallel"))]
        if count > 1 {
            return Err("multiple workers require --features parallel".into());
        }
        Ok(())
    }
}
impl Learner {
    pub fn new(seed: &mut Seed) -> Self {
        let online = Net::new(seed);
        Self {
            target: online.clone(),
            online,
            updates: 0,
            rate: 0.001,
            gamma: 0.99,
            tau: 0.,
            expert_weight: 0.,
            nstep: 0,
            adam: None,
        }
    }
    /// True when any option beyond the legacy SGD/hard-target learner is selected.
    /// The Vulkan backend implements only the legacy learner.
    pub fn extended(&self) -> bool {
        self.adam.is_some() || self.tau > 0. || self.expert_weight > 0. || self.nstep > 1
    }
    pub fn optimizer_valid(&self) -> bool {
        self.rate.is_finite()
            && (0. ..=1.).contains(&self.gamma)
            && self.adam.as_ref().is_none_or(|state| {
                state.t == self.updates
                    && if state.t == 0 {
                        state.m.is_empty() && state.v.is_empty()
                    } else {
                        state.m.len() == PARAMETERS
                            && state.v.len() == PARAMETERS
                            && state.m.iter().all(|m| m.is_finite())
                            && state.v.iter().all(|v| v.is_finite() && *v >= 0.)
                    }
            })
    }
    /// Discounted return over up to `nstep` consecutive transitions of the ring buffer.
    /// Returns (return, index of the last transition used, discount for the bootstrap,
    /// whether the sequence ended in a terminal state).
    fn n_step(&self, replay: &[Transition], first: usize, head: usize) -> (f32, usize, f32, bool) {
        let n = replay.len();
        let (mut ret, mut discount, mut j) = (0., 1., first);
        for k in 1..=self.nstep.max(1) {
            let t = &replay[j];
            ret += discount * t.reward;
            discount *= self.gamma;
            let next = (j + 1) % n;
            if t.terminal {
                return (ret, j, discount, true);
            }
            // An episode boundary or the newest transition: nothing further is chained.
            if t.truncated || k == self.nstep.max(1) || next == head % n {
                return (ret, j, discount, false);
            }
            j = next;
        }
        unreachable!()
    }
    pub fn optimize(&mut self, replay: &[Transition], batch: usize, seed: &mut Seed) -> f32 {
        self.optimize_batch(replay, batch, seed, &mut Batch::default())
    }
    pub fn optimize_batch(
        &mut self,
        replay: &[Transition],
        batch: usize,
        seed: &mut Seed,
        scratch: &mut Batch,
    ) -> f32 {
        scratch.gradient.resize(PARAMETERS, 0.);
        scratch.gradient.fill(0.);
        scratch.samples.resize_with(batch, Sample::default);
        // Draw serially. Only independent forward passes may run in parallel.
        for sample in &mut scratch.samples {
            sample.index = (seed.draw() % replay.len() as u64) as usize;
        }
        let head = scratch.head;
        let forward = |sample: &mut Sample| {
            let t = &replay[sample.index];
            let y = if self.nstep > 1 {
                let (ret, last, discount, terminal) = self.n_step(replay, sample.index, head);
                let next: &[f32; 46] = replay[last].next.as_slice().try_into().expect("schema");
                ret + if terminal {
                    0.
                } else {
                    discount * self.target.q(next)[argmax(self.online.q(next))]
                }
            } else {
                let next: &[f32; 46] = t.next.as_slice().try_into().expect("schema");
                t.reward
                    + if t.terminal {
                        0.
                    } else {
                        self.gamma * self.target.q(next)[argmax(self.online.q(next))]
                    }
            };
            sample.q = self.online.forward(&t.x, &mut sample.a, &mut sample.b);
            sample.error = sample.q[t.action as usize] - y;
        };
        #[cfg(feature = "parallel")]
        if let Some(pool) = &scratch.pool {
            use rayon::prelude::*;
            pool.install(|| scratch.samples.par_iter_mut().for_each(forward));
        } else {
            scratch.samples.iter_mut().for_each(forward);
        }
        #[cfg(not(feature = "parallel"))]
        scratch.samples.iter_mut().for_each(forward);
        let mut loss = 0.;
        let grad = &mut scratch.gradient;
        // Preserve the scalar reduction order, including rounding of each add.
        for sample in &scratch.samples {
            let t = &replay[sample.index];
            let act = t.action as usize;
            let error = sample.error;
            let d = error.clamp(-1., 1.);
            loss += if error.abs() < 1. {
                0.5 * error * error
            } else {
                error.abs() - 0.5
            };
            let mut dq = [0.; 3];
            dq[act] = d;
            if let (Some(expert), true) = (t.expert, self.expert_weight > 0.) {
                // DQfD: the expert action must beat every other action by MARGIN.
                let e = expert as usize;
                let rival = (0..3)
                    .filter(|a| *a != e)
                    .max_by(|a, b| sample.q[*a].total_cmp(&sample.q[*b]))
                    .unwrap_or(e);
                let violation = sample.q[rival] + MARGIN - sample.q[e];
                if violation > 0. {
                    dq[e] -= self.expert_weight;
                    dq[rival] += self.expert_weight;
                    loss += self.expert_weight * violation;
                }
            }
            self.online.backward(&t.x, &sample.a, &sample.b, dq, grad);
        }
        match &mut self.adam {
            Some(state) => self.online.apply_adam(grad, batch, self.rate, state),
            None => self.online.apply_gradient(grad, batch, self.rate),
        }
        self.updates += 1;
        if self.tau > 0. {
            for (t, o) in self.target.weights.iter_mut().zip(&self.online.weights) {
                *t += self.tau * (*o - *t);
            }
        } else if self.updates.is_multiple_of(100) {
            self.target = self.online.clone()
        }
        loss / batch as f32
    }
}
const NORMALIZATION:&str="xy top-left; x,width,vx / viewport width; y,height,vy / viewport height; signed previous action; latency seconds; clip [-2,2]; zero padding";
#[derive(Serialize, Deserialize)]
pub struct Model {
    reference_q: [[f32; 3]; 3],
    version: u32,
    schema: u32,
    dimensions: [usize; 4],
    actions: [String; 3],
    profile: String,
    calibration: String,
    normalization: String,
    net: Net,
}
#[derive(Serialize, Deserialize)]
struct Envelope {
    sha256: String,
    payload: String,
}
fn probes() -> [[f32; 46]; 3] {
    [
        [0.; 46],
        [0.25; 46],
        std::array::from_fn(|i| (i as f32 - 23.) / 23.),
    ]
}
pub fn export(net: &Net, profile: &str) -> Result<String, String> {
    export_calibrated(net, profile, "provisional-v1")
}
pub fn export_calibrated(net: &Net, profile: &str, calibration: &str) -> Result<String, String> {
    if !net.valid() {
        return Err("invalid weights".into());
    }
    let model = Model {
        version: 2,
        reference_q: probes().map(|x| net.q(&x)),
        schema: SCHEMA,
        dimensions: DIMS,
        actions: ["left".into(), "neutral".into(), "right".into()],
        profile: profile.into(),
        calibration: calibration.into(),
        normalization: NORMALIZATION.into(),
        net: net.clone(),
    };
    let payload = serde_json::to_string(&model).map_err(|e| e.to_string())?;
    serde_json::to_string(&Envelope {
        sha256: format!("{:x}", Sha256::digest(payload.as_bytes())),
        payload,
    })
    .map_err(|e| e.to_string())
}
pub fn import(data: &str, profile: &str) -> Option<Net> {
    import_calibrated(data, profile, "provisional-v1")
}
pub fn import_calibrated(data: &str, profile: &str, calibration: &str) -> Option<Net> {
    if data.len() > 1_000_000 {
        return None;
    }
    let e: Envelope = serde_json::from_str(data).ok()?;
    if e.sha256 != format!("{:x}", Sha256::digest(e.payload.as_bytes())) {
        return None;
    }
    let m: Model = serde_json::from_str(&e.payload).ok()?;
    (m.version == 2
        && m.schema == SCHEMA
        && m.dimensions == DIMS
        && m.actions == ["left", "neutral", "right"]
        && m.profile == profile
        && m.calibration == calibration
        && m.normalization == NORMALIZATION
        && m.net.valid()
        && probes().iter().zip(m.reference_q).all(|(x, q)| {
            let actual = m.net.q(x);
            argmax(actual) == argmax(q)
                && actual
                    .iter()
                    .zip(q)
                    .all(|(a, b)| (*a - b).abs() <= 1e-4 * (1. + b.abs()))
        }))
    .then_some(m.net)
}
#[test]
fn parity() {
    let n = Net::new(&mut Seed(7));
    let artifact = export(&n, "test").unwrap();
    let loaded = import(&artifact, "test").unwrap();
    assert_eq!(n.q(&[0.25; 46]), loaded.q(&[0.25; 46]));
    assert!(import(&artifact, "other").is_none());
    assert!(import(&artifact.replace("neutral", "rest"), "test").is_none())
}

#[cfg(test)]
mod learner_tests {
    use super::*;
    fn step(i: usize, reward: f32, terminal: bool, truncated: bool) -> Transition {
        let mut x = vec![0.; 46];
        x[0] = i as f32 / 100.;
        let mut next = x.clone();
        next[0] += 0.01;
        Transition {
            x,
            next,
            action: Action::Neutral,
            reward,
            terminal,
            truncated,
            expert: None,
        }
    }
    #[test]
    fn n_step_chains_but_never_crosses_boundaries() {
        let mut l = Learner::new(&mut Seed(1));
        l.nstep = 4;
        l.gamma = 0.5;
        // Slots 0..=2 are one episode that fails at slot 2; slot 3 starts another.
        let replay: Vec<_> = (0..6).map(|i| step(i, 1., i == 2, i == 4)).collect();
        let (ret, last, discount, terminal) = l.n_step(&replay, 0, 0);
        assert_eq!((last, terminal), (2, true));
        assert!((ret - (1. + 0.5 + 0.25)).abs() < 1e-6 && discount == 0.125);
        // Truncation stops the chain but still bootstraps from that transition.
        let (ret, last, discount, terminal) = l.n_step(&replay, 3, 0);
        assert_eq!((last, terminal), (4, false));
        assert!((ret - 1.5).abs() < 1e-6 && discount == 0.25);
        // The newest transition has no successor yet: slot 5 with head at 0.
        let (_, last, discount, terminal) = l.n_step(&replay, 5, 0);
        assert_eq!((last, terminal, discount), (5, false, 0.5));
        // A wrapped ring: head 4 means slot 3 is the newest and slot 4 the oldest.
        let (_, last, _, _) = l.n_step(&replay, 2, 4);
        assert_eq!(last, 2);
    }
    #[test]
    fn adam_fits_a_fixed_reward_and_margin_loss_orders_actions() {
        let mut seed = Seed(5);
        let mut l = Learner::new(&mut seed);
        l.adam = Some(Adam::default());
        l.tau = 0.01;
        l.expert_weight = 1.;
        l.rate = 0.002;
        let replay: Vec<_> = (0..64)
            .map(|i| {
                let mut t = step(i, 0.5, true, false);
                t.expert = Some(Action::Right);
                t
            })
            .collect();
        let mut scratch = Batch::default();
        let first = l.optimize_batch(&replay, 32, &mut seed, &mut scratch);
        for _ in 0..400 {
            l.optimize_batch(&replay, 32, &mut seed, &mut scratch);
        }
        let last = l.optimize_batch(&replay, 32, &mut seed, &mut scratch);
        assert!(last < first * 0.1, "loss {first} -> {last}");
        assert_eq!(l.adam.as_ref().unwrap().steps(), 402);
        let q = l.online.q(&[0.; 46].map(|_: f32| 0.));
        assert_eq!(argmax(q), Action::Right as usize, "{q:?}");
        assert!(l.online.valid() && l.target.valid());
    }
    #[test]
    fn legacy_learner_json_loads_with_the_original_defaults() {
        let l = Learner::new(&mut Seed(3));
        let mut v = serde_json::to_value(&l).unwrap();
        for key in ["tau", "expert_weight", "nstep", "adam"] {
            v.as_object_mut().unwrap().remove(key);
        }
        let loaded: Learner = serde_json::from_value(v).unwrap();
        assert!(!loaded.extended());
        assert_eq!((loaded.rate, loaded.gamma), (0.001, 0.99));
    }
}
