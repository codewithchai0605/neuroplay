//! Select horizontal response models on independent synchronized calibration trials.
use super::*;
#[derive(Clone, Copy, Default)]
struct Sample {
    t: f64,
    x: f64,
    v: f64,
    width: f64,
}
#[derive(Default)]
struct Trial {
    start: f64,
    end: f64,
    axis: f64,
    requested: f64,
}
#[derive(Serialize, Clone, Copy)]
struct Model {
    kind: &'static str,
    speed_px_s: f64,
    accel_px_s2: f64,
    drag_per_s: f64,
    latency_s: f64,
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
fn residual(m: Model, points: &[Sample], t: &Trial, drift: f64) -> f64 {
    let mut x = points[0].x;
    let mut v = points[0].v;
    let mut err = vec![];
    for pair in points.windows(2) {
        let mut time = pair[0].t;
        let end = pair[1].t;
        while time < end {
            let dt = (end - time).min(1. / 240.);
            let active = time >= t.start + m.latency_s && time < t.end + m.latency_s;
            if m.kind == "constant" {
                v = if active {
                    drift + t.axis * m.speed_px_s
                } else {
                    drift
                }
            } else {
                v += dt
                    * (if active { t.axis * m.accel_px_s2 } else { 0. }
                        - m.drag_per_s * (v - drift));
                if m.kind == "speed_cap" {
                    v = v.clamp(-m.speed_px_s, m.speed_px_s)
                }
            }
            x += dt * v;
            time += dt
        }
        err.push((pair[1].x - x).abs())
    }
    median(err)
}
pub fn fit(file: PathBuf, profile: String) -> Result<()> {
    let mut samples = vec![];
    let mut trials = std::collections::BTreeMap::<u32, Trial>::new();
    for line in fs::read_to_string(file)?.lines().skip(1) {
        let c = line.split(',').collect::<Vec<_>>();
        if !matches!(c.len(), 10 | 11) {
            return Err("invalid calibration CSV".into());
        }
        let t = c[1].parse::<f64>()? / 1e9;
        let frame = c[2].parse::<f64>()? / 1e9;
        let id = c[3].parse()?;
        match c[0] {
            "frame" => {
                if (t - frame).abs() > 0.2 {
                    return Err("frame and gesture clocks are unsynchronized".into());
                }
                samples.push(Sample {
                    t: frame,
                    x: c[6].parse()?,
                    v: c[8].parse()?,
                    width: c.get(10).map_or(Ok(720.), |v| v.parse())?,
                })
            }
            "dispatch" => {
                let trial = trials.entry(id).or_default();
                trial.start = t;
                trial.axis = c[4].parse::<f64>()? - 1.;
                trial.requested = c[5].parse::<f64>()? / 1000.
            }
            "complete" => trials.entry(id).or_default().end = t,
            _ => return Err("invalid event".into()),
        }
    }
    let mut windows = vec![];
    let mut neutral = vec![];
    let mut durations = vec![];
    for t in trials.values() {
        if t.start <= 0. || t.end <= t.start {
            continue;
        }
        let p = samples
            .iter()
            .filter(|s| s.t >= t.start - 0.15 && s.t <= t.end + 0.30)
            .copied()
            .collect::<Vec<_>>();
        if p.len() < 5
            || p[0].t > t.start
            || p.last().unwrap().t < t.end
            || p.iter().any(|s| {
                !(64. ..=8192.).contains(&s.width)
                    || s.x < s.width / 18.
                    || s.x > s.width * (620. / 720.)
            })
            || p.windows(2)
                .any(|w| w[1].t - w[0].t > 0.15 || w[1].t <= w[0].t)
        {
            continue;
        }
        neutral.push(p[0].v);
        durations.push(t.end - t.start - t.requested);
        windows.push((t, p))
    }
    if windows.len() < 8 {
        return Err("need eight complete, synchronized, away-from-edge trials".into());
    }
    let drift = median(neutral);
    let mut results = vec![];
    for kind in ["constant", "acceleration", "drag", "speed_cap"] {
        let mut best = None;
        let mut score = f64::INFINITY;
        let speeds: &[f64] = if matches!(kind, "constant" | "speed_cap") {
            &[120., 240., 480., 720., 960., 1440., 2160.]
        } else {
            &[0.]
        };
        let accels: &[f64] = if kind == "constant" {
            &[0.]
        } else {
            &[250., 500., 1000., 2000., 4000., 8000., 16000.]
        };
        let drags: &[f64] = if matches!(kind, "drag" | "speed_cap") {
            &[1., 3., 6., 12., 24.]
        } else {
            &[0.]
        };
        for &speed_px_s in speeds {
            for &accel_px_s2 in accels {
                for &drag_per_s in drags {
                    for latency_s in [0., 0.025, 0.05, 0.075, 0.1, 0.15] {
                        let m = Model {
                            kind,
                            speed_px_s,
                            accel_px_s2,
                            drag_per_s,
                            latency_s,
                        };
                        let e = median(
                            windows
                                .iter()
                                .enumerate()
                                .filter(|(i, _)| i % 4 != 3)
                                .map(|(_, (t, p))| residual(m, p, t, drift))
                                .collect(),
                        );
                        if e < score {
                            score = e;
                            best = Some(m)
                        }
                    }
                }
            }
        }
        let m = best.unwrap();
        let mut held = windows
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 4 == 3)
            .map(|(_, (t, p))| residual(m, p, t, drift))
            .collect::<Vec<_>>();
        held.sort_by(f64::total_cmp);
        results.push(serde_json::json!({"model":m,"train_median_abs_px":score,"held_out_median_abs_px":median(held.clone()),"held_out_error_iqr_px":[held[held.len()/4],held[held.len()*3/4]]}));
    }
    results.sort_by(|a, b| {
        a["held_out_median_abs_px"]
            .as_f64()
            .unwrap()
            .total_cmp(&b["held_out_median_abs_px"].as_f64().unwrap())
    });
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"version":1,"profile":profile,"unix_time_s":std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs(),"trials":windows.len(),"held_out":windows.len()/4,"neutral_drift_px_s":drift,"median_elapsed_minus_requested_s":median(durations),"models_by_validation_error":results})
        )?
    );
    Ok(())
}
