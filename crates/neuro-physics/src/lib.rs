//! Fit acceleration to independent, camera-corrected ballistic arcs.
use serde::{Deserialize, Serialize};
#[derive(Clone, Deserialize, Serialize)]
pub struct Point {
    pub seconds: f64,
    pub world_y: f64,
}
#[derive(Serialize)]
pub struct Fit {
    pub version: u32,
    pub profile: String,
    pub units: &'static str,
    pub gravity: f64,
    pub interquartile_range: [f64; 2],
    pub training_arcs: usize,
    pub held_out_arcs: usize,
    pub median_held_out_rmse_px: f64,
}
fn coefficients(points: &[Point]) -> Option<[f64; 3]> {
    if points.len() < 5 {
        return None;
    }
    let mut m = [[0.; 4]; 3];
    let mut prev = f64::NEG_INFINITY;
    for p in points {
        if !p.seconds.is_finite() || p.seconds <= prev || !p.world_y.is_finite() {
            return None;
        }
        prev = p.seconds;
        let t = p.seconds - points[0].seconds;
        let x = [1., t, t * t * 0.5];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += x[i] * x[j]
            }
            m[i][3] += x[i] * p.world_y
        }
    }
    for i in 0..3 {
        let j = (i..3).max_by(|a, b| m[*a][i].abs().total_cmp(&m[*b][i].abs()))?;
        m.swap(i, j);
        let d = m[i][i];
        if d.abs() < 1e-12 {
            return None;
        }
        for v in &mut m[i] {
            *v /= d
        }
        let row = m[i];
        for (j, r) in m.iter_mut().enumerate() {
            if i != j {
                let d = r[i];
                for k in 0..4 {
                    r[k] -= row[k] * d
                }
            }
        }
    }
    Some([m[0][3], m[1][3], m[2][3]])
}
pub fn fit(arcs: &[Vec<Point>], profile: String) -> Option<Fit> {
    let mut g = vec![];
    let mut hold = vec![];
    for (i, arc) in arcs.iter().enumerate() {
        let c = coefficients(arc)?;
        if i % 4 == 3 {
            hold.push(arc)
        } else {
            g.push(c[2])
        }
    }
    if g.len() < 3 || hold.is_empty() {
        return None;
    }
    g.sort_by(f64::total_cmp);
    let gravity = g[g.len() / 2];
    let mut errors = vec![];
    for a in &hold {
        let t = a[1].seconds - a[0].seconds;
        let v = (a[1].world_y - a[0].world_y) / t - 0.5 * gravity * t;
        let mse = a[2..]
            .iter()
            .map(|p| {
                let t = p.seconds - a[0].seconds;
                (p.world_y - a[0].world_y - v * t - 0.5 * gravity * t * t).powi(2)
            })
            .sum::<f64>()
            / (a.len() - 2) as f64;
        errors.push(mse.sqrt())
    }
    errors.sort_by(f64::total_cmp);
    Some(Fit {
        version: 1,
        profile,
        units: "px/s^2",
        gravity,
        interquartile_range: [g[g.len() / 4], g[g.len() * 3 / 4]],
        training_arcs: g.len(),
        held_out_arcs: hold.len(),
        median_held_out_rmse_px: errors[errors.len() / 2],
    })
}
#[test]
fn known_arcs() {
    let arcs = (0..8)
        .map(|_| {
            (0..20)
                .map(|i| {
                    let seconds = i as f64 / 60.;
                    Point {
                        seconds,
                        world_y: 80. - 200. * seconds + 700. * seconds * seconds,
                    }
                })
                .collect()
        })
        .collect::<Vec<_>>();
    let f = fit(&arcs, "test".into()).unwrap();
    assert!((f.gravity - 1400.).abs() < 1e-6 && f.median_held_out_rmse_px < 1e-6)
}
