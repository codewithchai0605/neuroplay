use clap::Parser;
use neuro_core::{Action, Profile};
use neuro_simulator::{Env, Physics};
#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "configs/recording.json")]
    profile: String,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    model: Option<String>,
    /// Apply the landing check to the neural policy, as in the bundled practice app.
    #[arg(long, requires = "model")]
    assist: bool,
    #[arg(long)]
    physics: Option<String>,
    #[arg(long)]
    calibration: Option<String>,
    #[arg(long)]
    resolution: Option<String>,
    #[arg(long)]
    headless_steps: Option<usize>,
}
fn playback(env: &Env, model: Option<&neuro_ml::Net>, assisted: bool) -> Action {
    let Some(model) = model else {
        return env.baseline();
    };
    let x = env.observation();
    let action = model.action(&x);
    if assisted {
        neuro_simulator::guided_action(&x, action, &env.physics, env.width, env.height)
    } else {
        action
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let mut profile: Profile = serde_json::from_slice(&std::fs::read(&args.profile)?)?;
    if let Some(s) = args.resolution {
        let (w, h) = s.split_once('x').ok_or("expected WIDTHxHEIGHT")?;
        profile.capture = [w.parse()?, h.parse()?];
        profile.viewport = [0, 0, profile.capture[0], profile.capture[1]];
        profile.provisional = true;
        profile.id = format!("override-{s}")
    }
    if !profile.valid() || profile.viewport[2] < 64 || profile.viewport[3] < 128 {
        return Err("invalid simulation profile".into());
    }
    let mut physics = match args.physics {
        Some(p) => serde_json::from_slice(&std::fs::read(p)?)?,
        None => Physics::default(),
    };
    if let Some(p) = args.calibration {
        let fit: serde_json::Value = serde_json::from_slice(&std::fs::read(p)?)?;
        if fit["version"] != 1 || fit["units"] != "px/s^2" || fit["profile"] != profile.id {
            return Err("calibration mismatch".into());
        }
        physics.gravity = fit["gravity"].as_f64().ok_or("invalid gravity")? as f32;
    }
    if !physics.valid() {
        return Err("invalid physics".into());
    }
    let mut env = Env::new(&profile, physics, args.seed);
    let model = args
        .model
        .map(|s| -> Result<_, Box<dyn std::error::Error>> {
            Ok(
                neuro_ml::import_calibrated(&std::fs::read_to_string(s)?, &profile.id, &{
                    let json = serde_json::to_string(&env.physics)?;
                    if json == serde_json::to_string(&Physics::default())? {
                        "provisional-v1".into()
                    } else {
                        json
                    }
                })
                .ok_or("incompatible model")?,
            )
        })
        .transpose()?;
    if let Some(steps) = args.headless_steps {
        for _ in 0..steps {
            let a = playback(&env, model.as_ref(), args.assist);
            env.step(a);
            if env.done {
                break;
            }
        }
        println!(
            "ticks={} score={} terminal={}",
            env.elapsed, env.score, env.done
        );
        return Ok(());
    }
    #[cfg(windows)]
    return window::run(env, profile, args.seed, model, args.assist);
    #[cfg(not(windows))]
    Err("interactive renderer requires Windows; use --headless-steps".into())
}
#[cfg(windows)]
mod window {
    use super::*;
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::{
        Foundation::*,
        Graphics::Gdi::*,
        System::LibraryLoader::*,
        UI::{Input::KeyboardAndMouse::*, WindowsAndMessaging::*},
    };
    unsafe extern "system" fn proc(h: HWND, m: u32, w: WPARAM, l: LPARAM) -> LRESULT {
        if m == WM_DESTROY {
            PostQuitMessage(0);
            0
        } else {
            DefWindowProcW(h, m, w, l)
        }
    }
    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }
    unsafe fn fill(dc: HDC, r: RECT, c: u32) {
        let b = CreateSolidBrush(c);
        FillRect(dc, &r, b);
        DeleteObject(b);
    }
    pub fn run(
        mut env: Env,
        profile: Profile,
        seed: u64,
        model: Option<neuro_ml::Net>,
        assisted: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        unsafe {
            let name = wide("NeuroPlay");
            let instance = GetModuleHandleW(null());
            let cls = WNDCLASSW {
                lpfnWndProc: Some(proc),
                hInstance: instance,
                lpszClassName: name.as_ptr(),
                hCursor: LoadCursorW(null_mut(), IDC_ARROW),
                ..Default::default()
            };
            RegisterClassW(&cls);
            let mw = GetSystemMetrics(SM_CXSCREEN);
            let mh = GetSystemMetrics(SM_CYSCREEN);
            let s = 1f32
                .min((mw - 80) as f32 / env.width)
                .min((mh - 110) as f32 / env.height);
            let h = CreateWindowExW(
                0,
                name.as_ptr(),
                name.as_ptr(),
                WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                (env.width * s) as i32 + 16,
                (env.height * s) as i32 + 39,
                null_mut(),
                null_mut(),
                instance,
                null(),
            );
            if h.is_null() {
                return Err(std::io::Error::last_os_error().into());
            }
            let mut paused = false;
            let mut auto = false;
            let mut speed = 1.;
            let mut prior = [false; 6];
            loop {
                let mut msg = MSG::default();
                while PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) != 0 {
                    if msg.message == WM_QUIT {
                        return Ok(());
                    }
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                let key = |k: i32| GetForegroundWindow() == h && GetAsyncKeyState(k) < 0;
                let mut step = false;
                for (i, k) in [32, 78, 82, 80, 187, 189].into_iter().enumerate() {
                    let down = key(k);
                    if down && !prior[i] {
                        match i {
                            0 => paused = !paused,
                            1 => step = true,
                            2 => env = Env::new(&profile, env.physics.clone(), seed),
                            3 => auto = !auto,
                            4 => speed = (speed * 2f32).min(4.),
                            _ => speed = (speed / 2f32).max(0.25),
                        }
                    }
                    prior[i] = down
                }
                if !paused || step {
                    let a = if auto {
                        playback(&env, model.as_ref(), assisted)
                    } else if key(37) {
                        Action::Left
                    } else if key(39) {
                        Action::Right
                    } else {
                        Action::Neutral
                    };
                    env.step(a);
                }
                let title = format!(
                    "NeuroPlay | {} | tick {} | score {} | {} | {}x",
                    profile.id,
                    env.elapsed,
                    env.score,
                    if env.done {
                        "Game over (R)"
                    } else if paused {
                        "Paused"
                    } else if auto {
                        "Policy"
                    } else {
                        "Keyboard"
                    },
                    speed
                );
                SetWindowTextW(h, wide(&title).as_ptr());
                let mut r = RECT::default();
                GetClientRect(h, &mut r);
                let dc = GetDC(h);
                let scale = 1f32
                    .min(r.right as f32 / env.width)
                    .min(r.bottom as f32 / env.height);
                let ox = (r.right as f32 - env.width * scale) * 0.5;
                let oy = (r.bottom as f32 - env.height * scale) * 0.5;
                let rect = |x: f32, y: f32, w: f32, h: f32| RECT {
                    left: (ox + x * scale) as i32,
                    top: (oy + y * scale) as i32,
                    right: (ox + (x + w) * scale) as i32,
                    bottom: (oy + (y + h) * scale) as i32,
                };
                fill(dc, r, 0x222222);
                let view = rect(0., 0., env.width, env.height);
                IntersectClipRect(dc, view.left, view.top, view.right, view.bottom);
                fill(dc, view, 0xdcebf2);
                for (b, c) in env
                    .platforms
                    .iter()
                    .map(|b| (b, 0xb89023))
                    .chain(env.enemies.iter().map(|b| (b, 0x222222)))
                    .chain(Some((&env.player, 0x25c0a6)))
                {
                    fill(dc, rect(b.x, b.y - env.camera, b.w, b.h), c)
                }
                ReleaseDC(h, dc);
                std::thread::sleep(std::time::Duration::from_secs_f32(0.05 / speed));
            }
        }
    }
}
