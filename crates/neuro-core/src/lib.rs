use serde::{Deserialize, Serialize};

pub const SCHEMA: u32 = 1;
pub const FEATURES: usize = 46;
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Action {
    Left,
    #[default]
    Neutral,
    Right,
}
impl Action {
    pub const ALL: [Self; 3] = [Self::Left, Self::Neutral, Self::Right];
    pub fn axis(self) -> f32 {
        self as u8 as f32 - 1.
    }
}
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Seed(pub u64);
impl Seed {
    pub fn draw(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f32 {
        (self.draw() >> 40) as f32 / 16777216.
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Profile {
    pub version: u32,
    pub id: String,
    pub capture: [u32; 2],
    pub viewport: [u32; 4],
    pub physical_display: Option<[u32; 2]>,
    pub override_display: Option<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logical_display: Option<[u32; 2]>,
    pub density_dpi: Option<u32>,
    pub rotation: u16,
    pub orientation: String,
    pub provisional: bool,
}
impl Profile {
    pub fn recording() -> Self {
        serde_json::from_str(include_str!("../../../configs/recording.json")).unwrap()
    }
    pub fn valid(&self) -> bool {
        let [x, y, w, h] = self.viewport;
        self.version == 1
            && w > 0
            && h > 0
            && x.checked_add(w).is_some_and(|r| r <= self.capture[0])
            && y.checked_add(h).is_some_and(|r| r <= self.capture[1])
            && matches!(self.rotation, 0 | 90 | 180 | 270)
    }
    pub fn screen(&self, local: [f32; 2]) -> Option<[f32; 2]> {
        if !self.valid()
            || !(0..2).all(|i| local[i] >= 0. && local[i] < self.viewport[i + 2] as f32)
        {
            return None;
        }
        let [w, h] = self
            .logical_display
            .or(self.override_display)
            .or(self.physical_display)?;
        if w == 0 || h == 0 {
            return None;
        }
        let x = (self.viewport[0] as f32 + local[0] + 0.5) / self.capture[0] as f32;
        let y = (self.viewport[1] as f32 + local[1] + 0.5) / self.capture[1] as f32;
        let (u, v) = match self.rotation {
            0 => (x, y),
            90 => (1. - y, x),
            180 => (1. - x, 1. - y),
            _ => (y, 1. - x),
        };
        Some([(u * w as f32).floor(), (v * h as f32).floor()])
    }
}
#[test]
fn coordinate_mapping() {
    let mut p = Profile::recording();
    assert!(p.screen([0., 0.]).is_none());
    p.override_display = Some(p.capture);
    assert_eq!(p.screen([0., 0.]), Some([0., 180.]));
    p.rotation = 90;
    p.override_display = Some([1576, 720]);
    assert_eq!(p.screen([0., 0.]), Some([1395., 0.]));
    assert!(p.screen([720., 0.]).is_none())
}
