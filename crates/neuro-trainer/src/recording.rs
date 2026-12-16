use super::*;
use neuro_physics::Point;
use std::collections::{BTreeMap, HashMap};
#[derive(Clone, Copy)]
struct BoxSample {
    id: u64,
    y: f64,
    player: bool,
}
pub fn calibrate(tracks: PathBuf, profile: String) -> Result<()> {
    let mut frames = BTreeMap::<u64, Vec<BoxSample>>::new();
    for l in std::fs::read_to_string(tracks)?.lines().skip(1) {
        let cols = l.split(',').collect::<Vec<_>>();
        if cols.len() != 10 {
            return Err("invalid tracks CSV".into());
        }
        let class = cols[2];
        if class != "Player" && !class.ends_with("Platform") {
            continue;
        }
        let t = (cols[0].parse::<f64>()? * 1e6).round() as u64;
        let y = cols[4].parse::<f64>()?;
        let h = cols[6].parse::<f64>()?;
        if (class.ends_with("Platform") && (h < 12. || y < 8.)) || (class == "Player" && h < 20.) {
            continue;
        }
        frames.entry(t).or_default().push(BoxSample {
            id: cols[1].parse()?,
            y: if class == "Player" { y + h * 0.5 } else { y },
            player: class == "Player",
        });
    }
    let mut previous = HashMap::new();
    let mut last = 0.;
    let mut offset = 0.;
    let mut run: Vec<Point> = vec![];
    let mut arcs = vec![];
    let mut previous_id = None;
    let flush = |run: &mut Vec<Point>, arcs: &mut Vec<Vec<Point>>| {
        if run.len() >= 7 {
            arcs.push(std::mem::take(run))
        } else {
            run.clear()
        }
    };
    for (t, boxes) in frames {
        let time = t as f64 / 1e6;
        let platforms = boxes
            .iter()
            .filter(|b| !b.player)
            .map(|b| (b.id, b.y))
            .collect::<HashMap<_, _>>();
        let mut shifts: Vec<f64> = platforms
            .iter()
            .filter_map(|(id, y)| previous.get(id).map(|prev: &f64| y - prev))
            .collect();
        previous = platforms;
        shifts.sort_by(f64::total_cmp);
        let players = boxes.iter().filter(|b| b.player).collect::<Vec<_>>();
        let scroll = shifts.get(shifts.len() / 2).copied().unwrap_or(0.);
        let valid = players.len() == 1
            && shifts.iter().filter(|d| (**d - scroll).abs() <= 6.).count() >= 2
            && time - last < 0.12;
        last = time;
        if !valid {
            flush(&mut run, &mut arcs);
            previous_id = None;
            offset = 0.;
            continue;
        }
        if previous_id != Some(players[0].id) {
            flush(&mut run, &mut arcs)
        }
        previous_id = Some(players[0].id);
        offset += scroll;
        let y = players[0].y - offset;
        if run.len() >= 2 {
            let n = run.len();
            let dy = run[n - 1].world_y - run[n - 2].world_y;
            if dy > 5. && y - run[n - 1].world_y < -5. {
                // Exclude the point nearest the unresolved contact.
                run.pop();
                flush(&mut run, &mut arcs);
            }
        }
        run.push(Point {
            seconds: time,
            world_y: y,
        });
    }
    flush(&mut run, &mut arcs);
    let fit = neuro_physics::fit(&arcs, profile).ok_or("insufficient camera-corrected arcs")?;
    println!("{}", serde_json::to_string_pretty(&fit)?);
    Ok(())
}
