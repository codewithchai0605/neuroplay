//! Downsampled four-connected segmentation. Pixel coordinates are relative to the crop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Player,
    Platform,
    Enemy,
    MovingPlatform,
    FragilePlatform,
    GoldPlatform,
    SpringPlatform,
    Coin,
    Jetpack,
}
impl Kind {
    pub fn is_platform(self) -> bool {
        matches!(
            self,
            Self::Platform
                | Self::MovingPlatform
                | Self::FragilePlatform
                | Self::GoldPlatform
                | Self::SpringPlatform
        )
    }
    // The original three JNI tags remain stable.
    pub fn tag(self) -> i32 {
        match self {
            Self::Player => 1,
            Self::Platform => 2,
            Self::Enemy => 3,
            Self::MovingPlatform => 4,
            Self::FragilePlatform => 5,
            Self::GoldPlatform => 6,
            Self::SpringPlatform => 7,
            Self::Coin => 8,
            Self::Jetpack => 9,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Detection {
    pub kind: Kind,
    pub rect: [usize; 4],
    pub area: usize,
}
pub struct Frame<'a> {
    pub bytes: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub row: usize,
    pub pixel: usize,
    pub crop: [usize; 4],
}
#[derive(Clone, Copy)]
pub struct Range {
    pub lo: [u8; 3],
    pub hi: [u8; 3],
}
impl Range {
    fn matches(&self, p: &[u8]) -> bool {
        (0..3).all(|i| p[i] >= self.lo[i] && p[i] <= self.hi[i])
    }
}
/// Include the dark outline and feet surrounding a connected player-colour region.
/// Each extension stops at the first background column or row.
fn player_outline(frame: &Frame<'_>, rect: [usize; 4], color: &Range) -> [usize; 4] {
    let [ox, oy, w, h] = frame.crop;
    let [x, y, bw, bh] = rect;
    let ink = |px: usize, py: usize| {
        let i = (oy + py) * frame.row + (ox + px) * frame.pixel;
        let p = &frame.bytes[i..i + 3];
        (p[0] <= 90 && p[1] <= 90 && p[2] <= 90) || (p[1] >= p[0] && color.matches(p))
    };
    let border = (bw / 6).max(2);
    let column = |px| (y + bh / 4..y + bh - bh / 4).any(|py| ink(px, py));
    let left = x
        - (x.saturating_sub(border)..x)
            .rev()
            .take_while(|&px| column(px))
            .count();
    let right = x
        + bw
        + (x + bw..(x + bw + border).min(w))
            .take_while(|&px| column(px))
            .count();
    let row = |py| (x + bw / 5..x + bw - bw / 5).any(|px| ink(px, py));
    let top = y
        - (y.saturating_sub(border)..y)
            .rev()
            .take_while(|&py| row(py))
            .count();
    let bottom = y
        + bh
        + (y + bh..(y + bh + bh / 2).min(h))
            .take_while(|&py| row(py))
            .count();
    [left, top, right - left, bottom - top]
}
// Inspect only a tile's interior and the small patch directly over its centre.
// The blue fill has a vertical gradient. Compare each row with its own edges.
fn blue_tile(f: &Frame, [x, y, w, h]: [usize; 4]) -> Kind {
    let [ox, oy, width, _] = f.crop;
    let rgb = |u, v| {
        let k = (oy + v) * f.row + (ox + u) * f.pixel;
        &f.bytes[k..k + 3]
    };
    if w < 16 || h < 8 {
        return Kind::Platform;
    }
    let cx = x + w / 2;
    let radius = (width / 42).min(w / 3);
    let mut rows = 0;
    let mut dark = 0;
    let mut amber = 0;
    for v in (y.saturating_sub(width / 22)..y.saturating_sub(width / 90)).step_by(2) {
        let mut ink = 0;
        for u in (cx - radius..cx + radius).step_by(2) {
            let p = rgb(u, v);
            ink += usize::from(p[0].max(p[1]).max(p[2]) < 105);
            amber += usize::from(p[0] > 175 && p[1] > 100 && p[2] < 90);
        }
        dark += ink;
        rows += usize::from(ink >= (radius / 6).max(1));
    }
    if rows >= (width / 120).max(3) && dark >= radius * 2 && dark < radius * width / 75 && amber < 5
    {
        return Kind::SpringPlatform;
    }
    let (mut light, mut crack) = (0, 0);
    for v in y + h / 4..y + 3 * h / 4 {
        let reference = rgb(x + w / 6, v)[1].max(rgb(x + 5 * w / 6, v)[1]);
        for u in (x + w / 4..x + 3 * w / 4).step_by(2) {
            let p = rgb(u, v);
            light += usize::from(p[0] > 52 && p[1] > 166 && p[2] > 190);
            crack += usize::from(p[1] > 65 && p[1].saturating_add(33) < reference && p[2] > p[1]);
        }
    }
    if light > w * h / 170 {
        Kind::MovingPlatform
    } else if crack > w * h / 210 {
        Kind::FragilePlatform
    } else {
        Kind::Platform
    }
}

// The in-world rocket is a tiny orange ring around a white window. Its shell
// breaks into several components at 4x sampling. Inspect just above each tile.
fn rocket(f: &Frame, [x, y, w, _]: [usize; 4]) -> Option<Detection> {
    let [ox, oy, width, height] = f.crop;
    if y < width / 14 || w < width / 9 {
        return None;
    }
    let step = (width / 360).max(1);
    let (mut left, mut right, mut top, mut bottom, mut area) = (width, 0, y, 0, 0);
    for v in (y - width / 12..y - width / 55).step_by(step) {
        for u in (x..x + w).step_by(step) {
            if (v < height / 3 && u > width * 4 / 5) || (v < height / 8 && u < width / 3) {
                continue;
            }
            let k = (oy + v) * f.row + (ox + u) * f.pixel;
            let p = &f.bytes[k..k + 3];
            if p[0] > 195 && (98..=151).contains(&p[1]) && p[2] < 55 {
                left = left.min(u);
                right = right.max(u);
                top = top.min(v);
                bottom = bottom.max(v);
                area += 1;
            }
        }
    }
    if area < 14
        || !(width / 55..=width / 23).contains(&(right - left))
        || !(width / 43..=width / 17).contains(&(bottom - top))
    {
        return None;
    }
    let mut white = 0;
    let mut outline = 0;
    for v in top..bottom {
        for u in left..right {
            let k = (oy + v) * f.row + (ox + u) * f.pixel;
            let p = &f.bytes[k..k + 3];
            outline += usize::from(p[0] < 94 && p[1] < 94 && p[2] < 94);
            if u.abs_diff((left + right) / 2) < width / 130
                && v.abs_diff((top + bottom) / 2) < width / 100
                && p[0] > 165
                && p[1] > 165
                && p[2] > 165
            {
                white += 1;
            }
        }
    }
    (outline > area / 2 && white >= 3).then_some(Detection {
        kind: Kind::Jetpack,
        rect: [left, top, right - left, bottom - top],
        area,
    })
}
pub struct Segmenter {
    pub colors: [Range; 4],
    labels: Vec<u8>,
    stack: Vec<usize>,
    pub objects: Vec<Detection>,
}
impl Default for Segmenter {
    fn default() -> Self {
        Self {
            colors: [
                Range {
                    lo: [144, 145, 0],
                    hi: [248, 247, 100],
                },
                Range {
                    lo: [0, 90, 120],
                    hi: [85, 215, 245],
                },
                Range {
                    lo: [215, 124, 0],
                    hi: [255, 246, 80],
                },
                Range {
                    lo: [0; 3],
                    hi: [79; 3],
                },
            ],
            labels: vec![],
            stack: vec![],
            objects: vec![],
        }
    }
}
impl Segmenter {
    pub fn process(&mut self, f: Frame) -> Option<&[Detection]> {
        let [x, y, w, h] = f.crop;
        self.objects.clear();
        if f.pixel < 3
            || w == 0
            || h == 0
            || w > 8192
            || h > 8192
            || x.checked_add(w)? > f.width
            || y.checked_add(h)? > f.height
            || f.row < (f.width - 1).checked_mul(f.pixel)?.checked_add(3)?
            || (f.height - 1)
                .checked_mul(f.row)?
                .checked_add((f.width - 1).checked_mul(f.pixel)?)?
                .checked_add(3)?
                > f.bytes.len()
        {
            return None;
        }
        let nx = w.div_ceil(4);
        let ny = h.div_ceil(4);
        self.labels.resize(nx * ny, 0);
        for (i, label) in self.labels.iter_mut().enumerate() {
            let px = (i % nx) * 4;
            let py = (i / nx) * 4;
            let k = (y + py) * f.row + (x + px) * f.pixel;
            let p = &f.bytes[k..k + 3];
            // The HUD masks filter obstacles. A visible yellow-green player can
            // overlap those regions, especially at the right-hand wall.
            *label = if p[1] >= p[0] && self.colors[0].matches(p) {
                1
            } else if (py < h / 8 && px < w / 3) || (py < h / 3 && px > w * 4 / 5) {
                0
            } else if self.colors[1].matches(p) {
                2
            } else if self.colors[2].matches(p) {
                3
            // Keep a red eye/stripe connected to the enemy silhouette.
            } else if self.colors[3].matches(p) || (p[0] > 80 && p[1] < 85 && p[2] < 100) {
                4
            } else {
                0
            }
        }
        for i in 0..self.labels.len() {
            let color = self.labels[i];
            if color == 0 {
                continue;
            }
            self.stack.push(i);
            self.labels[i] = 0;
            let (mut left, mut right, mut top, mut bottom, mut area) = (nx, 0, ny, 0, 0);
            while let Some(j) = self.stack.pop() {
                let (u, v) = (j % nx, j / nx);
                left = left.min(u);
                right = right.max(u);
                top = top.min(v);
                bottom = bottom.max(v);
                area += 1;
                for k in [
                    (u > 0).then(|| j - 1),
                    (u + 1 < nx).then_some(j + 1),
                    (v > 0).then(|| j - nx),
                    (v + 1 < ny).then_some(j + nx),
                ]
                .into_iter()
                .flatten()
                {
                    if self.labels[k] == color {
                        self.stack.push(k);
                        self.labels[k] = 0
                    }
                }
            }
            let (bw, bh) = ((right - left + 1) * 4, (bottom - top + 1) * 4);
            if area < 5 {
                continue;
            }
            let rect = [left * 4, top * 4, bw.min(w - left * 4), bh.min(h - top * 4)];
            let tile = bw >= w / 18 && bw < w / 2 && bw >= bh * 2 && bh <= w / 17;
            let at_wall = left == 0 || right + 1 == nx;
            let clipped_player = at_wall && bw >= w / 45 && bh >= w / 22 && area * 32 >= bw * bh;
            let kind = match color {
                1 if (bw >= w / 24 || clipped_player)
                    && bw < w / 6
                    && bh >= w / 32
                    && bh < w / 6 =>
                {
                    Kind::Player
                }
                2 if tile => blue_tile(&f, rect),
                // Orange status banners are taller than gold tiles.
                3 if tile && bw >= w / 10 => Kind::GoldPlatform,
                3 if bw >= w / 27
                    && bw <= w / 14
                    && bh >= w / 25
                    && bh <= w / 13
                    && bw.abs_diff(bh) <= w / 75
                    && area * 32 >= bw * bh =>
                {
                    Kind::Coin
                }
                4 if bw >= w / 22
                    && bw < w / 6
                    && bh >= w / 36
                    && bh < w / 9
                    && bw * 4 >= bh * 3
                    && area * 32 >= bw * bh =>
                {
                    // Reject springs, player outlines and notification text. Both
                    // observed enemy families have red markings inside a dark body.
                    let mut red = 0;
                    for v in (rect[1]..rect[1] + rect[3]).step_by(2) {
                        for u in (rect[0]..rect[0] + rect[2]).step_by(2) {
                            let k = (y + v) * f.row + (x + u) * f.pixel;
                            let p = &f.bytes[k..k + 3];
                            red += usize::from(
                                p[0] > 87 && p[0] > p[1].saturating_add(32) && p[1] < 95,
                            );
                        }
                    }
                    if red < 2 {
                        continue;
                    }
                    Kind::Enemy
                }
                _ => continue,
            };
            if kind.is_platform() {
                if let Some(item) = rocket(&f, rect) {
                    self.objects.push(item);
                }
            }
            self.objects.push(Detection {
                kind,
                rect: if kind == Kind::Player {
                    player_outline(&f, rect, &self.colors[0])
                } else {
                    rect
                },
                area,
            })
        }
        Some(&self.objects)
    }
}
#[test]
fn separate_tiles_pickups_and_enemy_from_notifications() {
    let (w, h) = (720, 1363);
    let mut rgb = vec![245; w * h * 3];
    let mut paint = |x, y, width, height, p: [u8; 3]| {
        for j in y..y + height {
            for i in x..x + width {
                let k = (j * w + i) * 3;
                rgb[k..k + 3].copy_from_slice(&p);
            }
        }
    };
    paint(208, 296, 308, 56, [254, 145, 0]);
    paint(324, 460, 128, 24, [252, 182, 5]);
    paint(124, 552, 40, 40, [252, 205, 5]);
    paint(104, 196, 68, 44, [65, 63, 63]);
    paint(132, 196, 12, 44, [155, 51, 58]);
    paint(120, 808, 132, 24, [15, 156, 199]);
    paint(172, 780, 28, 6, [53, 53, 53]);
    paint(172, 788, 28, 6, [53, 53, 53]);
    paint(172, 796, 28, 6, [53, 53, 53]);
    paint(300, 1000, 144, 24, [15, 156, 199]);
    paint(360, 1008, 20, 8, [74, 189, 228]);
    paint(300, 1200, 144, 24, [15, 156, 199]);
    paint(360, 1208, 20, 8, [9, 110, 151]);
    let mut segmenter = Segmenter::default();
    let boxes = segmenter
        .process(Frame {
            bytes: &rgb,
            width: w,
            height: h,
            row: w * 3,
            pixel: 3,
            crop: [0, 0, w, h],
        })
        .unwrap();
    for kind in [
        Kind::Enemy,
        Kind::Coin,
        Kind::SpringPlatform,
        Kind::GoldPlatform,
        Kind::MovingPlatform,
        Kind::FragilePlatform,
    ] {
        assert_eq!(
            boxes.iter().filter(|b| b.kind == kind).count(),
            1,
            "{kind:?}: {boxes:?}"
        );
    }
    assert!(!boxes.iter().any(|b| b.rect[1] == 296));
}
#[test]
fn detached_foot_and_coin_do_not_become_players() {
    let (w, h) = (720, 400);
    let mut rgb = vec![245; w * h * 3];
    let mut paint = |x, y, width, height, color: [u8; 3]| {
        for row in y..y + height {
            for col in x..x + width {
                let i = (row * w + col) * 3;
                rgb[i..i + 3].copy_from_slice(&color);
            }
        }
    };
    paint(96, 156, 64, 56, [20; 3]);
    paint(100, 160, 56, 48, [204, 215, 26]);
    paint(112, 212, 16, 12, [204, 215, 26]);
    paint(300, 172, 40, 40, [236, 192, 8]);
    let mut segmenter = Segmenter::default();
    let boxes = segmenter
        .process(Frame {
            bytes: &rgb,
            width: w,
            height: h,
            row: w * 3,
            pixel: 3,
            crop: [0, 0, w, h],
        })
        .unwrap();
    let players: Vec<_> = boxes
        .iter()
        .filter(|b| b.kind == Kind::Player)
        .map(|b| b.rect)
        .collect();
    assert_eq!(players, [[96, 156, 64, 68]]);
}

#[test]
fn sees_players_in_hud_regions_and_narrow_players_at_both_walls() {
    let (w, h) = (720, 1363);
    let mut rgb = vec![245; w * h * 3];
    for [x, y, bw, bh] in [
        [0, 90, 24, 48],
        [696, 320, 24, 48],
        [645, 390, 52, 48],
        [90, 500, 24, 48],
    ] {
        for row in y..y + bh {
            for col in x..x + bw {
                let i = (row * w + col) * 3;
                rgb[i..i + 3].copy_from_slice(&[204, 215, 26]);
            }
        }
    }
    let mut segmenter = Segmenter::default();
    let boxes = segmenter
        .process(Frame {
            bytes: &rgb,
            width: w,
            height: h,
            row: w * 3,
            pixel: 3,
            crop: [0, 0, w, h],
        })
        .unwrap();
    let players: Vec<_> = boxes
        .iter()
        .filter(|b| b.kind == Kind::Player)
        .map(|b| b.rect[0])
        .collect();
    assert_eq!(players, [0, 696, 645]);
}

#[derive(Clone, Debug)]
pub struct Track {
    pub id: u64,
    pub kind: Kind,
    pub rect: [usize; 4],
    pub velocity: [f64; 2],
    pub last: f64,
    pub seen: usize,
}
#[derive(Default)]
pub struct Tracker {
    pub tracks: Vec<Track>,
    id: u64,
}
impl Tracker {
    pub fn update(&mut self, objects: &[Detection], time: f64, scale: f64) {
        self.tracks
            .retain(|t| time >= t.last && time - t.last <= 0.22);
        for o in objects {
            let distance = |t: &Track| {
                let dt = time - t.last;
                let mut d = 0.;
                for i in 0..2 {
                    let est = t.rect[i] as f64 + t.velocity[i] * dt;
                    d += (o.rect[i] as f64 - est).powi(2)
                }
                d.sqrt()
            };
            let near = self
                .tracks
                .iter_mut()
                .filter(|t| {
                    t.kind == o.kind
                        && time > t.last
                        && distance(t) < scale * (0.045 + 2. * (time - t.last))
                })
                .min_by(|a, b| distance(a).total_cmp(&distance(b)));
            if let Some(t) = near {
                for i in 0..2 {
                    t.velocity[i] = 0.6 * t.velocity[i]
                        + 0.4 * (o.rect[i] as f64 - t.rect[i] as f64) / (time - t.last)
                }
                t.rect = o.rect;
                t.last = time;
                t.seen += 1
            } else {
                self.id += 1;
                self.tracks.push(Track {
                    id: self.id,
                    kind: o.kind,
                    rect: o.rect,
                    last: time,
                    velocity: [0.; 2],
                    seen: 1,
                })
            }
        }
    }
}
#[test]
fn short_buffer() {
    assert!(Segmenter::default()
        .process(Frame {
            bytes: &[0; 8],
            width: 5,
            height: 1,
            pixel: 4,
            row: 20,
            crop: [0, 0, 5, 1]
        })
        .is_none())
}
