use crate::{Physics, Tile, TileHint};
use neuro_core::{Action, FEATURES};

// Six platforms, two enemy tops, and two enemy undersides per flight.
#[derive(Clone, Copy, Default)]
struct Surface {
    tile: Tile,
    x: f32,
    y: f32,
    vx: f32,
    vy: f32,
    width: f32,
    height: f32,
    enemy: bool,
}

#[derive(Clone, Copy, Default)]
struct Crossing {
    time: f32,
    left: f32,
    top: f32,
    index: usize,
    underside: bool,
}

struct Scene {
    surfaces: [Surface; 8],
    count: usize,
    width: f32,
    height: f32,
    gravity: f32,
    speed: f32,
    tick: f32,
    decision: f32,
    normal_bounce: f32,
    stomp_bounce: f32,
    bottom: f32,
}

#[derive(Clone, Copy, Default)]
struct Flight {
    x: f32,
    y: f32,
    vy: f32,
    start: f32,
    vx: f32,
    delay: f32,
    removed: Option<usize>,
}

struct Crossings {
    items: [Crossing; 10],
    len: usize,
}

impl Scene {
    // Solve the descending foot crossing and the ascending head crossing against
    // moving surfaces. The half-tick correction matches semi-implicit gravity.
    fn crossings(&self, f: Flight) -> Crossings {
        let mut events = Crossings {
            items: [Crossing::default(); 10],
            len: 0,
        };
        for (index, surface) in self.surfaces[..self.count].iter().enumerate() {
            if Some(index) == f.removed {
                continue;
            }
            let y = surface.y + surface.vy * f.start;
            let v = f.vy - surface.vy + self.gravity * self.tick * 0.5;
            for underside in [false, true] {
                if underside && !surface.enemy {
                    continue;
                }
                let distance = if underside {
                    y + surface.height - f.y
                } else {
                    y - f.y - self.height
                };
                let disc = v * v + 2. * self.gravity * distance;
                if disc <= 0. {
                    continue;
                }
                let root = disc.sqrt();
                let time = (if underside { -root } else { root } - v) / self.gravity;
                if time <= 0.00001 {
                    continue;
                }
                let top = y + surface.vy * time;
                if top - self.height > self.bottom {
                    continue;
                }
                let mut left = surface.x + surface.vx * (f.start + time);
                if surface.tile == Tile::Moving {
                    let span = (1. - surface.width).max(0.001);
                    left = span - (left.rem_euclid(2. * span) - span).abs();
                }
                events.items[events.len] = Crossing {
                    time,
                    left,
                    top,
                    index,
                    underside,
                };
                events.len += 1;
            }
        }
        events.items[..events.len].sort_unstable_by(|a, b| {
            a.time.total_cmp(&b.time).then_with(|| {
                self.surfaces[b.index]
                    .enemy
                    .cmp(&self.surfaces[a.index].enemy)
            })
        });
        events
    }

    fn coast(&self, f: Flight, time: f32) -> f32 {
        (f.x + f.vx * time.min(f.delay)).clamp(0., (1. - self.width).max(0.))
    }

    fn first_contact(
        &self,
        f: Flight,
        events: &[Crossing],
        goal: f32,
    ) -> Option<(Crossing, f32, f32)> {
        for &event in events {
            let coast = self.coast(f, event.time);
            let range = self.speed * (event.time - f.delay).max(0.);
            let x = coast + (goal - coast).clamp(-range, range);
            let overlap = (x + self.width).min(event.left + self.surfaces[event.index].width)
                - x.max(event.left);
            let clearance = if event.underside {
                self.speed * self.decision * 0.35
            } else {
                0.
            };
            if overlap > -clearance {
                return Some((event, x, overlap));
            }
        }
        None
    }

    fn plan(&self, f: Flight, proposal: Action, following_bounce: bool) -> (f32, Action) {
        let crossings = self.crossings(f);
        let events = &crossings.items[..crossings.len];
        let origin = self.coast(f, f.delay);
        let stride = self.speed * self.decision;
        // Prefer a launch lane that stays clear even when the phone has to
        // finish the current press before it can steer after touchdown.
        let launch_risk = if following_bounce {
            0.
        } else {
            events
                .iter()
                .filter(|e| e.underside && e.time < 5. * self.decision)
                .map(|e| {
                    let gap = (e.left - f.x - self.width)
                        .max(f.x - e.left - self.surfaces[e.index].width);
                    let buffer = stride.max(0.0001);
                    ((buffer - gap) / buffer).clamp(0., 2.) * (1. - e.time / (5. * self.decision))
                })
                .fold(0., f32::max)
        };
        let mut best = (f32::NEG_INFINITY, proposal);
        let mut try_goal = |goal: f32| {
            let goal = goal.clamp(0., (1. - self.width).max(0.));
            let delta = goal - origin;
            let action = if delta.abs() < stride * 0.45 {
                Action::Neutral
            } else if delta < 0. {
                Action::Left
            } else {
                Action::Right
            };
            // One decision is indivisible on the phone. Account for overshooting a
            // nearby aim point before the controller can correct direction.
            let snapped = if action == Action::Neutral {
                origin
            } else {
                origin + delta.signum() * delta.abs().max(stride)
            }
            .clamp(0., (1. - self.width).max(0.));
            let value = match self.first_contact(f, events, snapped) {
                None => -3.,
                Some((e, _, _)) if e.underside => -8. + e.time.min(1.),
                Some((e, x, overlap)) => {
                    let s = self.surfaces[e.index];
                    let y = e.top - self.height;
                    let clearance = (overlap / (self.width * 0.45).max(0.0001)).min(1.);
                    let mut score = f.y - y + 0.10 * f32::from(s.enemy) - (1. - clearance) * 0.3;
                    let centered =
                        x < e.left + s.width * 0.6 && x + self.width > e.left + s.width * 0.4;
                    let spring = s.tile == Tile::Spring && centered;
                    if following_bounce && clearance >= 0.9 {
                        score += match s.tile {
                            Tile::Gold => 0.06,
                            Tile::Coin if centered => 0.04,
                            Tile::Jetpack | Tile::Spring if centered => 0.10,
                            _ => 0.,
                        };
                    }
                    if following_bounce {
                        let next = Flight {
                            x,
                            y,
                            vy: if s.enemy {
                                self.stomp_bounce
                            } else if spring {
                                self.normal_bounce * 2.5
                            } else {
                                self.normal_bounce
                            },
                            start: f.start + e.time,
                            removed: if s.enemy || s.tile == Tile::Fragile {
                                Some(e.index)
                            } else {
                                f.removed
                            },
                            // At impact the previous stroke may still be carrying the player.
                            vx: if (x - snapped).abs() > 0.0001 {
                                delta.signum() * self.speed
                            } else {
                                0.
                            },
                            delay: f.delay + self.decision,
                        };
                        score += 0.8 * self.plan(next, Action::Neutral, false).0;
                    }
                    score
                }
            };
            if value > best.0 + 0.00001 || ((value - best.0).abs() <= 0.00001 && action == proposal)
            {
                best = (value, action);
            }
        };
        try_goal(origin + proposal.axis() * stride);
        try_goal(origin);
        // Staying, escaping to either side, and aiming at either edge or the
        // middle of each prospective landing span are all bounded candidates.
        try_goal(0.);
        try_goal(1. - self.width);
        for e in events.iter().filter(|e| !e.underside) {
            let w = self.surfaces[e.index].width;
            for fraction in [0.1, 0.5, 0.9] {
                try_goal(e.left + w * fraction - self.width * 0.5);
            }
        }
        (best.0 - launch_risk, best.1)
    }
}

pub fn guided_action(
    obs: &[f32; FEATURES],
    proposal: Action,
    physics: &Physics,
    width: f32,
    height: f32,
) -> Action {
    guided_with_tiles(
        obs,
        proposal,
        physics,
        width,
        height,
        &[TileHint::default(); 6],
    )
}
pub fn guided_with_tiles(
    obs: &[f32; FEATURES],
    proposal: Action,
    physics: &Physics,
    width: f32,
    height: f32,
    hints: &[TileHint; 6],
) -> Action {
    let mut scene = Scene {
        surfaces: [Surface::default(); 8],
        count: 0,
        width: obs[4],
        height: obs[5],
        gravity: physics.gravity / height,
        speed: physics.speed / width,
        tick: 1. / physics.hz as f32,
        decision: physics.ticks as f32 / physics.hz as f32,
        normal_bounce: physics.bounce / height,
        stomp_bounce: physics.enemy_bounce_velocity / height,
        bottom: 1. - obs[1],
    };
    if scene.width <= 0. || scene.height <= 0. {
        return proposal;
    }
    for (b, hint) in obs[8..32].as_chunks::<4>().0.iter().zip(hints) {
        if b[3] != 1. {
            continue;
        }
        scene.surfaces[scene.count] = Surface {
            tile: hint.tile,
            vx: hint.velocity,
            x: obs[0] + b[0],
            y: b[1],
            width: b[2],
            ..Surface::default()
        };
        scene.count += 1;
    }
    for b in obs[32..].as_chunks::<7>().0.iter().filter(|b| b[6] == 1.) {
        scene.surfaces[scene.count] = Surface {
            x: obs[0] + b[0],
            y: b[1],
            vx: obs[2] + b[2],
            vy: obs[3] + b[3],
            width: b[4],
            height: b[5],
            tile: Tile::Plain,
            enemy: true,
        };
        scene.count += 1;
    }
    scene
        .plan(
            Flight {
                x: obs[0],
                vy: obs[3],
                vx: obs[2],
                delay: obs[7].max(0.),
                ..Flight::default()
            },
            proposal,
            true,
        )
        .1
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn moves_before_landing_beneath_an_enemy() {
        let mut x = [0.; FEATURES];
        x[..8].copy_from_slice(&[0.4, 0.5, 0., 0.22, 0.067, 0.04, 0., 1. / 120.]);
        x[8..12].copy_from_slice(&[-0.13, 0.11, 0.38, 1.]);
        x[32..39].copy_from_slice(&[-0.01, -0.055, 0., -0.22, 0.08, 0.03, 1.]);
        assert_ne!(
            guided_action(&x, Action::Neutral, &Physics::default(), 720., 1363.),
            Action::Neutral
        );
    }
    #[test]
    fn steers_toward_landing_and_preserves_safe_proposals() {
        let mut x = [0.; FEATURES];
        x[..8].copy_from_slice(&[0.4, 0.5, 0., 0.2, 0.06, 0.04, 0., 0.]);
        x[8..12].copy_from_slice(&[0.17, 0.15, 0.2, 1.]);
        let choose = |x: &[f32; FEATURES], a| guided_action(x, a, &Physics::default(), 720., 1363.);
        assert_eq!(choose(&x, Action::Left), Action::Right);
        x[8] = -0.03;
        assert_eq!(choose(&x, Action::Right), Action::Right);
        x[11] = 0.;
        assert_eq!(choose(&x, Action::Left), Action::Left);
    }
    #[test]
    fn avoids_underneath_contact_on_ascent() {
        let mut x = [0.; FEATURES];
        x[..8].copy_from_slice(&[0.4, 0.5, 0., -0.6, 0.06, 0.04, 0., 0.]);
        x[32..].as_chunks_mut::<7>().0[0] = [0.069, -0.06, 0., 0.6, 0.08, 0.03, 1.];
        assert_ne!(
            guided_action(&x, Action::Right, &Physics::default(), 720., 1363.),
            Action::Right
        );
    }
}
