use neuro_core::{Action, Profile, Seed, FEATURES};
use serde::{Deserialize, Serialize};
mod landing;
pub use landing::{guided_action, guided_with_tiles};

fn is_zero(v: &u32) -> bool {
    *v == 0
}
fn is_false(v: &bool) -> bool {
    !*v
}
/// Optional practice course. Tile hints go to the planner, never the 46-input model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tile {
    #[default]
    Plain,
    Moving,
    Fragile,
    Gold,
    Spring,
    Coin,
    Jetpack,
}
impl Tile {
    fn plain(&self) -> bool {
        *self == Self::Plain
    }
}
#[derive(Clone, Copy, Default)]
pub struct TileHint {
    pub tile: Tile,
    pub velocity: f32, // widths per second
}
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Course {
    #[serde(default, skip_serializing_if = "is_zero")]
    pub flight_ticks: u32,
    pub coins: u32,
    pub gold: u32,
    pub springs: u32,
    pub jetpacks: u32,
    pub broken: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Body {
    #[serde(default, skip_serializing_if = "Tile::plain")]
    pub tile: Tile,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub vx: f32,
    pub vy: f32,
}
impl Body {
    pub fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self {
            tile: Tile::Plain,
            x,
            y,
            w,
            h,
            vx: 0.,
            vy: 0.,
        }
    }
}
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct RewardWeights {
    pub progress: f32,
    pub landing: f32,
    pub stomp: f32,
    pub fatal_enemy: f32,
    pub fall: f32,
}
impl Default for RewardWeights {
    fn default() -> Self {
        Self {
            progress: 1.,
            landing: 0.2,
            stomp: 0.3,
            fatal_enemy: -1.5,
            fall: -1.,
        }
    }
}
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Physics {
    #[serde(default)]
    pub reward: RewardWeights,
    #[serde(default)]
    pub measurement_noise_px: f32,
    pub gravity: f32,
    pub bounce: f32,
    pub enemy_bounce_velocity: f32,
    pub speed: f32,
    pub hz: u32,
    pub ticks: u32,
    pub latency_ticks: usize,
    pub side_fatal: bool,
    pub stomp_points: u32,
    pub enemy_frequency: u32,
}
impl Physics {
    pub fn valid(&self) -> bool {
        (0.0..=100.).contains(&self.measurement_noise_px)
            && (1.0..=100000.).contains(&self.gravity)
            && (-20000.0..=-1.).contains(&self.bounce)
            && self.bounce.powi(2) / (2. * self.gravity) >= 8.
            && (-20000.0..0.).contains(&self.enemy_bounce_velocity)
            && (0.0..=20000.).contains(&self.speed)
            && (20..=1000).contains(&self.hz)
            && (1..=1000).contains(&self.ticks)
            && self.latency_ticks <= 2000
    }
}
impl Default for Physics {
    fn default() -> Self {
        Self {
            reward: Default::default(),
            measurement_noise_px: 0.,
            gravity: 1800.,
            bounce: -950.,
            enemy_bounce_velocity: -580.,
            speed: 480.,
            hz: 120,
            ticks: 6,
            latency_ticks: 1,
            side_fatal: false,
            stomp_points: 1,
            enemy_frequency: 6,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Face {
    Top,
    Bottom,
    Side,
}
fn axis(a: f32, b: f32, c: f32, d: f32, delta: f32) -> Option<(f32, f32)> {
    if delta > 0. {
        Some(((c - b) / delta, (d - a) / delta))
    } else if delta < 0. {
        Some(((d - a) / delta, (c - b) / delta))
    } else if a < d && b > c {
        Some((f32::NEG_INFINITY, f32::INFINITY))
    } else {
        None
    }
}
fn sweep(p: Body, b: Body, dt: f32) -> Option<(f32, Face)> {
    let dx = (p.vx - b.vx) * dt;
    let dy = (p.vy - b.vy) * dt;
    let (xl, xr) = axis(p.x, p.x + p.w, b.x, b.x + b.w, dx)?;
    let (yt, yb) = axis(p.y, p.y + p.h, b.y, b.y + b.h, dy)?;
    let entry = xl.max(yt);
    if !(0.0..=1.).contains(&entry) || entry >= xr.min(yb) {
        return None;
    }
    Some((
        entry,
        if yt <= xl {
            Face::Side
        } else if dy > 0. {
            Face::Top
        } else {
            Face::Bottom
        },
    ))
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Env {
    #[serde(default, skip_serializing_if = "is_false")]
    challenge: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub course: Option<Course>,
    pub width: f32,
    pub height: f32,
    pub player: Body,
    pub platforms: Vec<Body>,
    pub enemies: Vec<Body>,
    pub camera: f32,
    pub physics: Physics,
    pub score: u32,
    pub done: bool,
    pub last: Action,
    pub elapsed: u64,
    peak: f32,
    landing: f32,
    rng: Seed,
    delay: std::collections::VecDeque<Action>,
}
#[derive(Default, Debug, Serialize)]
pub struct Reward {
    pub progress: f32,
    pub landing: f32,
    pub stomp: f32,
    pub bonus: f32,
    pub failure: f32,
    pub termination: Option<Termination>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Termination {
    Fall,
    Enemy,
}
impl Reward {
    pub fn total(&self) -> f32 {
        self.progress + self.landing + self.stomp + self.failure + self.bonus
    }
}
impl Env {
    pub fn new(profile: &Profile, physics: Physics, seed: u64) -> Self {
        Self::with_course(profile, physics, seed, false)
    }
    pub fn with_course(profile: &Profile, physics: Physics, seed: u64, varied: bool) -> Self {
        Self::with_challenge(profile, physics, seed, varied, false)
    }
    pub fn with_challenge(
        profile: &Profile,
        physics: Physics,
        seed: u64,
        varied: bool,
        challenge: bool,
    ) -> Self {
        let [_, _, w, h] = profile.viewport;
        let (w, h) = (w as f32, h as f32);
        let floor = Body::new(w * 0.35, h * 0.85, w * 0.3, 18.);
        let mut p = Body::new(w * 0.48, floor.y - 54., 48., 54.);
        p.vy = physics.bounce;
        let mut e = Self {
            challenge,
            course: varied.then(Course::default),
            width: w,
            height: h,
            player: p,
            platforms: vec![floor],
            enemies: vec![],
            camera: 0.,
            score: 0,
            done: false,
            last: Action::Neutral,
            elapsed: 0,
            peak: p.y,
            landing: floor.y,
            rng: Seed(seed),
            delay: std::iter::repeat_n(Action::Neutral, physics.latency_ticks).collect(),
            physics,
        };
        e.populate();
        e
    }
    pub fn challenge(&self) -> bool {
        self.challenge
    }
    fn populate(&mut self) {
        while self.platforms.last().unwrap().y > self.camera - self.height * 0.2 {
            let b = *self.platforms.last().unwrap();
            let max_height = self.physics.bounce.powi(2) / (2. * self.physics.gravity);
            let gap = max_height * (0.36 + 0.25 * self.rng.unit());
            let time = (-self.physics.bounce
                + (self.physics.bounce.powi(2) - 2. * self.physics.gravity * gap).sqrt())
                / self.physics.gravity;
            let w = (self.width * 0.20).max(1.);
            let draw = self.rng.unit() * 2. - 1.;
            let mut fraction = draw * 0.55;
            if self.challenge && draw.abs() > 0.45 {
                // Use up to 88% of the available flight time for the sideways jump.
                // Reverse a long offset toward the board if the intended side has less room.
                fraction = draw.signum() * (0.63 + 0.25 * draw.abs());
                let offset = fraction * self.physics.speed * time;
                let limit = self.width - w;
                if !(0. ..=limit).contains(&(b.x + offset))
                    && ((b.x + offset).clamp(0., limit) - b.x).abs()
                        < ((b.x - offset).clamp(0., limit) - b.x).abs()
                {
                    fraction = -fraction;
                }
            }
            let x = (b.x + fraction * self.physics.speed * time).clamp(0., self.width - w);
            let mut platform = Body::new(x, b.y - gap, w, 20.);
            if self.course.is_some() {
                // Approximate frequencies for domain variation, not game drop rates.
                platform.tile = match self.rng.draw() % 100 {
                    0..=17 => Tile::Moving,
                    18..=23 => Tile::Fragile,
                    24..=29 => Tile::Gold,
                    30..=35 => Tile::Spring,
                    36..=40 => Tile::Coin,
                    41 => Tile::Jetpack,
                    _ => Tile::Plain,
                };
                if platform.tile == Tile::Moving {
                    platform.vx = self.width
                        * (0.10 + 0.12 * self.rng.unit())
                        * if self.rng.unit() < 0.5 { -1. } else { 1. };
                }
            }
            self.platforms.push(platform);
            let frequency = self.physics.enemy_frequency;
            let frequency = if self.challenge && frequency > 0 {
                frequency.div_ceil(2)
            } else {
                frequency
            };
            if frequency > 0 && self.rng.draw().is_multiple_of(u64::from(frequency)) {
                let enemy_x = if self.challenge {
                    // Put the enemy over the approach side, leaving the other
                    // end of the platform clear for the next bounce.
                    if x > b.x {
                        x - 26.
                    } else {
                        x + w - 26.
                    }
                } else {
                    x + w + 60.
                };
                self.enemies.push(Body::new(
                    enemy_x.clamp(0., (self.width - 52.).max(0.)),
                    platform.y - 60.,
                    52.,
                    38.,
                ))
            }
        }
    }
    fn tick(&mut self, action: Action, r: &mut Reward) {
        let dt = 1. / self.physics.hz as f32;
        self.delay.push_back(action);
        self.last = self.delay.pop_front().unwrap();
        let mut p = self.player;
        p.vx = self.last.axis() * self.physics.speed;
        if let Some(course) = &mut self.course {
            for b in &mut self.platforms {
                if !matches!(b.tile, Tile::Coin | Tile::Jetpack) {
                    continue;
                }
                let radius = self.width * 0.025;
                let cx = b.x + b.w / 2.;
                let cy = b.y - radius * 1.5;
                if p.x < cx + radius
                    && p.x + p.w > cx - radius
                    && p.y < cy + radius
                    && p.y + p.h > cy - radius
                {
                    if b.tile == Tile::Coin {
                        course.coins += 1;
                        r.bonus += 0.08;
                    } else {
                        course.jetpacks += 1;
                        // Manual run 11-09-13: lift at ~6.5 s, deceleration at ~10.5 s.
                        course.flight_ticks = self.physics.hz * 4;
                    }
                    b.tile = Tile::Plain;
                }
            }
        }
        if let Some(course) = self.course.as_mut().filter(|c| c.flight_ticks > 0) {
            course.flight_ticks -= 1;
            // ~108 px per 1/12 s for a 1,363 px viewport.
            p.vy = -self.height * 0.95;
        } else {
            p.vy += self.physics.gravity * dt;
        }
        let mut first = None;
        let mut time = 1.01;
        for (enemy, items) in [(true, &self.enemies), (false, &self.platforms)] {
            for (i, &b) in items.iter().enumerate() {
                if let Some((t, face)) = sweep(p, b, dt) {
                    if t < time
                        && (face == Face::Top
                            || enemy && (face == Face::Bottom || self.physics.side_fatal))
                    {
                        time = t;
                        first = Some((enemy, i, face))
                    }
                }
            }
        }
        p.x = (p.x + p.vx * dt).clamp(0., (self.width - p.w).max(0.));
        if let Some((enemy, i, face)) = first {
            p.y += p.vy * dt * time;
            if enemy && face != Face::Top {
                self.done = true;
                r.termination = Some(Termination::Enemy);
                r.failure = self.physics.reward.fatal_enemy
            } else {
                p.vy = if enemy {
                    self.enemies.remove(i);
                    self.score = self.score.saturating_add(self.physics.stomp_points);
                    r.stomp += self.physics.reward.stomp;
                    self.physics.enemy_bounce_velocity
                } else {
                    let surface = self.platforms[i];
                    let y = surface.y;
                    if y < self.landing {
                        self.landing = y;
                        r.landing += self.physics.reward.landing
                    }
                    let mut bounce = self.physics.bounce;
                    if let Some(course) = &mut self.course {
                        match surface.tile {
                            Tile::Gold => {
                                course.gold += 1;
                                r.bonus += 0.12;
                                self.platforms[i].tile = Tile::Plain;
                            }
                            Tile::Fragile if self.platforms.len() > 1 => {
                                self.platforms.remove(i);
                                course.broken += 1;
                            }
                            Tile::Spring
                                if p.x < surface.x + surface.w * 0.6
                                    && p.x + p.w > surface.x + surface.w * 0.4 =>
                            {
                                course.springs += 1;
                                bounce *= 2.5;
                            }
                            _ => {}
                        }
                    }
                    bounce
                };
                p.y += p.vy * dt * (1. - time)
            }
        } else {
            p.y += p.vy * dt
        }
        for b in self.enemies.iter_mut().chain(&mut self.platforms) {
            b.x += b.vx * dt;
            b.y += b.vy * dt;
            if b.tile == Tile::Moving && (b.x < 0. || b.x + b.w > self.width) {
                b.x = b.x.clamp(0., self.width - b.w);
                b.vx = -b.vx;
            }
        }
        if p.y < self.peak {
            r.progress += self.physics.reward.progress * (self.peak - p.y) / self.height;
            self.peak = p.y
        }
        self.camera = self.camera.min(p.y - self.height * 0.43);
        self.player = p;
        if p.y > self.camera + self.height && !self.done {
            self.done = true;
            r.termination = Some(Termination::Fall);
            r.failure = self.physics.reward.fall
        }
        self.platforms
            .retain(|b| b.y < self.camera + self.height + 100.);
        self.enemies
            .retain(|b| b.y < self.camera + self.height + 100.);
        self.populate();
        self.elapsed += 1;
    }
    pub fn step(&mut self, a: Action) -> Reward {
        let mut r = Reward::default();
        for _ in 0..self.physics.ticks {
            if self.done {
                break;
            }
            self.tick(a, &mut r)
        }
        r
    }
    pub fn observation(&self) -> [f32; FEATURES] {
        self.observe(false)
    }
    pub fn observe(&self, visible_only: bool) -> [f32; FEATURES] {
        let mut p = self.player;
        if self.physics.measurement_noise_px > 0. {
            let mut seed = Seed(self.rng.0 ^ self.elapsed);
            p.x += (seed.unit() * 2. - 1.) * self.physics.measurement_noise_px;
            p.y += (seed.unit() * 2. - 1.) * self.physics.measurement_noise_px;
        }
        let w = self.width;
        let h = self.height;
        let mut f = [0.; FEATURES];
        f[..8].copy_from_slice(&[
            p.x / w,
            (p.y - self.camera) / h,
            p.vx / w,
            p.vy / h,
            p.w / w,
            p.h / h,
            self.last.axis(),
            self.physics.latency_ticks as f32 / self.physics.hz as f32,
        ]);
        for (start, count, stride, items) in [(8, 6, 4, &self.platforms), (32, 2, 7, &self.enemies)]
        {
            let mut sorted = items
                .iter()
                .filter(|b| {
                    !visible_only
                        || (b.x + b.w > 0.
                            && b.x < w
                            && b.y + b.h > self.camera
                            && b.y < self.camera + h)
                })
                .collect::<Vec<_>>();
            sorted.sort_by(|a, b| {
                let cost = |o: &Body| (o.y - p.y).abs() / h + (o.x - p.x).abs() / w * 0.4;
                cost(a).total_cmp(&cost(b))
            });
            for (i, b) in sorted.into_iter().take(count).enumerate() {
                let k = start + i * stride;
                f[k] = (b.x - p.x) / w;
                f[k + 1] = (b.y - p.y) / h;
                if stride == 4 {
                    f[k + 2] = b.w / w
                } else {
                    f[k + 2] = (b.vx - p.vx) / w;
                    f[k + 3] = (b.vy - p.vy) / h;
                    f[k + 4] = b.w / w;
                    f[k + 5] = b.h / h
                }
                f[k + stride - 1] = 1.
            }
        }
        f.map(|x| x.clamp(-2., 2.))
    }
    pub fn guide(&self, obs: &[f32; FEATURES], proposal: Action) -> Action {
        if self.course.is_none() {
            return guided_action(obs, proposal, &self.physics, self.width, self.height);
        }
        let mut hints = [TileHint::default(); 6];
        for (hint, slot) in hints.iter_mut().zip(obs[8..32].as_chunks::<4>().0.iter()) {
            if slot[3] == 0. {
                continue;
            }
            if let Some(b) = self
                .platforms
                .iter()
                .find(|b| ((b.y - self.player.y) / self.height - slot[1]).abs() < 0.0001)
            {
                *hint = TileHint {
                    tile: b.tile,
                    velocity: b.vx / self.width,
                };
            }
        }
        guided_with_tiles(
            obs,
            proposal,
            &self.physics,
            self.width,
            self.height,
            &hints,
        )
    }
    pub fn baseline(&self) -> Action {
        let p = self.player;
        let mut best = (f32::NEG_INFINITY, Action::Neutral);
        for a in [Action::Neutral, Action::Left, Action::Right] {
            let mut e = self.clone();
            let mut value = 0.;
            for _ in 0..12 {
                let r = e.step(a);
                value += r.total();
                if e.done {
                    value -= 8.;
                    break;
                }
            }
            let q = e.player;
            let dist = e
                .platforms
                .iter()
                .filter(|b| b.y >= q.y + q.h && b.y <= p.y + self.height)
                .map(|b| {
                    (q.x + q.w * 0.5 - (b.x + b.w * 0.5)).abs() / e.width + (b.y - q.y) / e.height
                })
                .fold(2., f32::min);
            value -= dist;
            if value > best.0 {
                best = (value, a)
            }
        }
        best.1
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn challenge_extends_horizontal_gaps_without_changing_tile_heights() {
        let profile = Profile::recording();
        let physics = Physics {
            enemy_frequency: 0,
            ..Physics::default()
        };
        let mut widest = [0.0f32; 2];
        for seed in 0..32 {
            let standard = Env::new(&profile, physics.clone(), seed);
            let challenge = Env::with_challenge(&profile, physics.clone(), seed, false, true);
            assert_eq!(standard.platforms.len(), challenge.platforms.len());
            for (a, b) in standard.platforms.iter().zip(&challenge.platforms) {
                assert_eq!(a.y, b.y);
                assert!(b.x >= 0. && b.x + b.w <= challenge.width);
            }
            for (env, edge) in [standard, challenge].iter().zip(&mut widest) {
                for pair in env.platforms.windows(2) {
                    *edge = edge.max((pair[1].x - pair[0].x).abs());
                }
            }
        }
        assert!(widest[1] > widest[0] * 1.4, "{widest:?}");
    }
    use super::*;
    fn fixture() -> Env {
        let mut e = Env::new(
            &Profile::recording(),
            Physics {
                ticks: 1,
                enemy_frequency: 0,
                ..Physics::default()
            },
            1,
        );
        e.player = Body::new(20., 300., 20., 20.);
        e.enemies = vec![Body::new(20., 360., 30., 20.)];
        e
    }
    fn special(tile: Tile) -> Env {
        let mut env = fixture();
        env.enemies.clear();
        env.course = Some(Course::default());
        env.player = Body::new(60., 310., 20., 20.);
        env.player.vy = 1500.;
        let mut surface = Body::new(20., 340., 100., 20.);
        surface.tile = tile;
        env.platforms = vec![surface, Body::new(300., -400., 100., 20.)];
        env
    }

    #[test]
    fn one_use_pickups_and_launches() {
        for tile in [
            Tile::Gold,
            Tile::Fragile,
            Tile::Coin,
            Tile::Jetpack,
            Tile::Spring,
        ] {
            let mut env = special(tile);
            let result = env.step(Action::Neutral);
            let course = env.course.as_ref().unwrap();
            match tile {
                Tile::Gold => {
                    assert_eq!(course.gold, 1);
                    assert!(result.bonus > 0.);
                    assert_eq!(env.platforms[0].tile, Tile::Plain);
                }
                Tile::Fragile => {
                    assert_eq!(course.broken, 1);
                    assert!(env.platforms.iter().all(|b| b.y != 340.));
                    assert_eq!(env.player.vy, env.physics.bounce);
                }
                Tile::Coin => {
                    assert_eq!(course.coins, 1);
                    assert!(result.bonus > 0.);
                    assert_eq!(env.step(Action::Neutral).bonus, 0.);
                }
                Tile::Jetpack => {
                    assert_eq!(course.jetpacks, 1);
                    assert_eq!(course.flight_ticks, 4 * env.physics.hz - 1);
                    assert!(env.player.vy < -1200.);
                    assert_eq!(env.platforms[0].tile, Tile::Plain);
                }
                Tile::Spring => {
                    assert_eq!(course.springs, 1);
                    assert!(env.player.vy < env.physics.bounce * 2.);
                }
                _ => unreachable!(),
            }
            assert_eq!(env.score, 0);
        }
    }

    #[test]
    fn moving_tile_turns_at_the_viewport_edge() {
        let mut env = special(Tile::Moving);
        env.platforms[0].vx = 125.;
        env.platforms[0].x = env.width - env.platforms[0].w;
        env.step(Action::Neutral);
        assert!(env.platforms[0].vx < 0.);
        assert!(env.platforms[0].x + env.platforms[0].w <= env.width);
    }

    #[test]
    fn visible_slots_exclude_hidden_objects_and_keep_partial_boxes() {
        let mut env = fixture();
        env.camera = 0.;
        env.platforms = vec![
            Body::new(100., -22., 70., 20.),
            Body::new(100., -10., 70., 20.),
        ];
        env.enemies = vec![Body::new(env.width, 240., 35., 35.)];
        let x = env.observe(true);
        assert_eq!(x[11], 1.);
        assert_eq!(x[15], 0.);
        assert_eq!(x[38], 0.);
        let full = env.observation();
        assert_eq!(full[15], 1.);
        assert_eq!(full[38], 1.);
    }
    #[test]
    fn fast_stomp_once() {
        let mut e = fixture();
        e.player.vy = 15000.;
        e.platforms.insert(0, Body::new(10., 360., 80., 10.));
        let r = e.step(Action::Neutral);
        assert!(r.stomp > 0. && e.enemies.is_empty() && e.player.y < 340.);
        assert_eq!(e.player.vy, e.physics.enemy_bounce_velocity);
        e.step(Action::Neutral);
        assert_eq!(e.score, 1)
    }
    #[test]
    fn head_and_edge() {
        let mut e = fixture();
        e.player.y = 450.;
        e.player.vy = -20000.;
        e.step(Action::Neutral);
        assert!(e.done);
        let mut e = fixture();
        e.player.x = 0.;
        e.player.vy = 15000.;
        e.step(Action::Neutral);
        assert_eq!(e.score, 0)
    }
    #[test]
    fn platform_first() {
        let mut e = fixture();
        e.platforms.insert(0, Body::new(20., 338., 60., 10.));
        e.player.vy = 15000.;
        e.step(Action::Neutral);
        assert_eq!(e.score, 0);
        assert_eq!(e.player.vy, e.physics.bounce)
    }
    #[test]
    fn replay() {
        let mut a = fixture();
        let mut b = a.clone();
        for i in 0..500 {
            let act = Action::ALL[i % 3];
            a.step(act);
            b.step(act);
            assert_eq!(a.observation(), b.observation())
        }
    }
}
