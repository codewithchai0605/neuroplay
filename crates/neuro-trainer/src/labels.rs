use super::*;
use neuro_vision::*;
#[derive(Deserialize)]
struct Labels {
    recording: usize,
    seconds: f64,
    boxes: Vec<(String, [usize; 4])>,
}
fn iou(a: [usize; 4], b: [usize; 4]) -> f64 {
    let area = (0..2)
        .map(|i| {
            (a[i] + a[i + 2])
                .min(b[i] + b[i + 2])
                .saturating_sub(a[i].max(b[i]))
        })
        .product::<usize>();
    area as f64 / (a[2] * a[3] + b[2] * b[3] - area).max(1) as f64
}
pub fn score(video: PathBuf, recording: usize) -> Result<()> {
    let sets: Vec<Labels> =
        serde_json::from_str(include_str!("../../../configs/annotations.json"))?;
    let s = sets
        .iter()
        .find(|s| s.recording == recording)
        .ok_or("missing annotation set")?;
    let size = std::process::Command::new("ffprobe")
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
    if String::from_utf8(size.stdout)?.trim() != "720,1576" {
        return Err("wrong recording dimensions".into());
    }
    let frame = std::process::Command::new("ffmpeg")
        .args([
            "-loglevel",
            "error",
            "-ss",
            &s.seconds.to_string(),
            "-threads",
            "1",
            "-i",
        ])
        .arg(video)
        .args([
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .output()?;
    if !frame.status.success() {
        return Err("decode failed".into());
    }
    let mut v = Segmenter::default();
    let found = v
        .process(Frame {
            bytes: &frame.stdout,
            width: 720,
            height: 1576,
            row: 2160,
            pixel: 3,
            crop: [0, 180, 720, 1363],
        })
        .ok_or("incomplete frame")?;
    for class in ["Player", "Platform", "Enemy"] {
        let mut pred = found
            .iter()
            .filter(|b| {
                format!("{:?}", b.kind) == class || (class == "Platform" && b.kind.is_platform())
            })
            .collect::<Vec<_>>();
        let labels = s
            .boxes
            .iter()
            .filter(|(kind, _)| kind == class)
            .collect::<Vec<_>>();
        let total = pred.len();
        let mut hits = 0;
        let mut offsets = vec![];
        for (_, r) in &labels {
            let nearest = pred
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| iou(a.rect, *r).total_cmp(&iou(b.rect, *r)));
            if let Some((i, b)) = nearest {
                if iou(b.rect, *r) >= 0.5 {
                    let dx =
                        b.rect[0] as f64 + b.rect[2] as f64 / 2. - r[0] as f64 - r[2] as f64 / 2.;
                    let dy =
                        b.rect[1] as f64 + b.rect[3] as f64 / 2. - r[1] as f64 - r[3] as f64 / 2.;
                    offsets.push(dx.hypot(dy));
                    pred.remove(i);
                    hits += 1
                }
            }
        }
        println!(
            "{}",
            serde_json::json!({"class":class,"predicted":total,"labeled":labels.len(),"true_positives":hits,"center_errors_px":offsets})
        );
    }
    Ok(())
}
