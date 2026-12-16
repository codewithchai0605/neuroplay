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
}
#[derive(Serialize, Deserialize)]
pub struct Learner {
    pub online: Net,
    pub target: Net,
    pub updates: u64,
    pub rate: f32,
    pub gamma: f32,
}
struct Sample {
    index: usize,
    a: [f32; 128],
    b: [f32; 64],
    error: f32,
}
impl Default for Sample {
    fn default() -> Self {
        Self {
            index: 0,
            a: [0.; 128],
            b: [0.; 64],
            error: 0.,
        }
    }
}
/// Transient CPU workspace. It contains no optimizer history.
#[derive(Default)]
pub struct Batch {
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
        }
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
        let forward = |sample: &mut Sample| {
            let t = &replay[sample.index];
            let next: &[f32; 46] = t.next.as_slice().try_into().expect("schema");
            let y = t.reward
                + if t.terminal {
                    0.
                } else {
                    self.gamma * self.target.q(next)[argmax(self.online.q(next))]
                };
            sample.error =
                self.online.forward(&t.x, &mut sample.a, &mut sample.b)[t.action as usize] - y;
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
            self.online.backward(&t.x, &sample.a, &sample.b, dq, grad);
        }
        self.online.apply_gradient(grad, batch, self.rate);
        self.updates += 1;
        if self.updates.is_multiple_of(100) {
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
